"""按市场运行量价因子研究，保存模型、回测和审计结果。"""
from __future__ import annotations
import argparse
import json
import logging
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import backtest, performance
from src.ashare import DEFAULT_A_TICKERS
from src.data_loader import DEFAULT_TICKERS, load_data
from src.evaluator import ic_statistics, quintile_returns, rank_ic
from src.factors import compute_factors, forward_returns
from src.model import walk_forward
from src.preprocess import make_controls, preprocess_factors

ROOT = Path(__file__).resolve().parent
MARKET_OUTPUTS = {'us': 'real', 'cn': 'a_share'}
MARKET_PROVIDERS = {'us': {'auto', 'yahoo', 'nasdaq'}, 'cn': {'tencent'}}


def arguments() -> argparse.Namespace:
    """读取命令行参数，返回已校验的市场、数据、模型和交易配置。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default='2021-01-01')
    parser.add_argument('--end', default='2025-12-31', help='Inclusive date')
    parser.add_argument('--tickers', nargs='+')
    parser.add_argument('--demo', action='store_true', help='Explicit synthetic software demonstration')
    parser.add_argument('--market', choices=MARKET_OUTPUTS, help='Research market (default: us)')
    parser.add_argument('--provider', choices=['auto', 'yahoo', 'nasdaq', 'tencent'],
                        help='US: auto, Yahoo or Nasdaq. CN: Tencent')
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--train-days', type=int, default=252)
    parser.add_argument('--refit-days', type=int, default=21)
    parser.add_argument('--ridge-alpha', type=float, default=10.0)
    parser.add_argument('--fee-bps', type=float, default=5.0)
    parser.add_argument('--slippage-bps', type=float, default=5.0)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()

    # 兼容旧的 --provider tencent 命令，显式市场优先。
    args.market = args.market or ('cn' if args.provider == 'tencent' else 'us')
    args.provider = args.provider or ('tencent' if args.market == 'cn' else 'auto')
    if args.provider not in MARKET_PROVIDERS[args.market]:
        parser.error(f'--provider {args.provider} does not support --market {args.market}')
    if args.demo and args.market == 'cn':
        parser.error('--demo only supports --market us')
    if args.tickers is None:
        args.tickers = DEFAULT_A_TICKERS if args.market == 'cn' else DEFAULT_TICKERS
    elif args.market == 'us' and any(
        re.fullmatch(r'(?:sh|sz)?\d{6}(?:\.(?:ss|sh|sz))?', ticker, re.IGNORECASE)
        for ticker in args.tickers
    ):
        parser.error('A-share symbols require --market cn')
    folder = 'demo' if args.demo else MARKET_OUTPUTS[args.market]
    output_root = (ROOT / 'outputs').resolve()
    args.output = args.output or output_root / folder
    for reserved in sorted({'demo', *MARKET_OUTPUTS.values()} - {folder}):
        if args.output.resolve().is_relative_to(output_root / reserved):
            parser.error(f'--output cannot use the directory reserved for {reserved}')
    metadata_path = args.output / 'run_metadata.json'
    if metadata_path.is_file():
        previous = json.loads(metadata_path.read_text(encoding='utf-8'))
        previous_folder = (
            'demo' if previous['source'] == 'SYNTHETIC'
            else MARKET_OUTPUTS['cn' if previous['exchange_calendar'] == 'SSE' else 'us']
        )
        if previous_folder != folder:
            parser.error('--output already contains results from a different market or demo mode')
    return args


def save_plot(path: Path, title: str, frame: pd.DataFrame, ylabel: str) -> None:
    """将指定数据表绘制成带轴标和图例的 PNG，写入目标路径。"""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    frame.plot(ax=ax, linewidth=1.2)
    ax.set(title=title, xlabel='Date', ylabel=ylabel)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """从命令行读取配置，运行研究流程并保存图表、指标和审计记录。"""
    args = arguments()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(output / 'pipeline.log', mode='w', encoding='utf-8')], force=True)
    data, metadata = load_data(args.start, args.end, args.tickers, ROOT / 'data',
                               args.demo, args.refresh, args.provider)
    factors = preprocess_factors(compute_factors(data), make_controls(data))
    labels = forward_returns(data['adj_open'])
    ic = pd.DataFrame({name: rank_ic(frame, labels) for name, frame in factors.items()})
    stats = pd.DataFrame({name: ic_statistics(ic[name]) for name in factors}).T
    ic.to_csv(output / 'factor_daily_ic.csv', index_label='signal_date')
    stats.to_csv(output / 'factor_ic_summary.csv', index_label='factor')
    save_plot(output / 'factor_cumulative_ic.png', 'Factor cumulative RankIC (descriptive)', ic.cumsum(), 'Sum of daily IC')
    for name, frame in factors.items():
        groups = quintile_returns(frame, labels)
        groups.to_csv(output / f'{name}_quintile_returns.csv', index_label='signal_date')

        # 缺失收益在分组净值图上留白，保留数据缺口。
        nav = (1 + groups).cumprod()
        save_plot(output / f'{name}_quintiles.png', f'{name}: gross quintile NAV / 0.5(Q5-Q1)', nav, 'NAV')
    predictions, audit = walk_forward(factors, labels, args.train_days, args.refit_days, args.ridge_alpha)
    if audit.empty:
        raise ValueError('No fitted windows; increase history/universe or reduce --train-days.')
    audit.to_csv(output / 'walk_forward_audit.csv', index=False)
    predictions.to_parquet(output / 'predictions.parquet')
    pd.concat(factors, axis=1).to_parquet(output / 'processed_factors.parquet')

    # 分别滚动费前和费后账本，费用改变净值后也会影响下一次调仓金额。
    net, weights = backtest(predictions, data['adj_open'], args.fee_bps, args.slippage_bps)
    gross, _ = backtest(predictions, data['adj_open'], 0, 0)
    net['gross_nav'] = gross['net_nav']
    net['gross_return'] = gross['net_return']
    net['drawdown'] = net['net_nav'] / net['net_nav'].cummax().clip(lower=1) - 1
    net.to_csv(output / 'backtest_daily.csv', index_label='execution_open_date')
    weights.to_parquet(output / 'realized_weights.parquet')
    model_ic = rank_ic(predictions, labels)
    model_ic.to_csv(output / 'model_daily_ic.csv', index_label='signal_date')
    metrics = {'gross': performance(gross['net_return'], gross['turnover']),
               'net': performance(net['net_return'], net['turnover']), 'model_ic': ic_statistics(model_ic)}
    save_plot(output / 'portfolio_nav.png', f"{'SYNTHETIC | ' if args.demo else ''}Walk-forward Ridge: gross vs net",
              net[['gross_nav', 'net_nav']], 'NAV (initial capital = 1)')
    save_plot(output / 'portfolio_drawdown.png', 'Net portfolio drawdown', net[['drawdown']], 'Drawdown')
    save_plot(output / 'portfolio_turnover.png', 'Actual traded notional / pre-trade NAV', net[['turnover']], 'Turnover')
    metadata.update({'market': args.market, 'run_at_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
        'versions': {p: version(p) for p in ['numpy', 'pandas', 'yfinance', 'scikit-learn', 'pyarrow', 'matplotlib']},
        'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'timing': 'close t -> open t+1 -> open t+2; last training label ends no later than fit-date open',
        'last_frozen_assets': int(net['frozen_assets'].iloc[-1]),
        'fixed_universe_survivorship_bias': True})
    def json_safe(value: object) -> object:
        """递归将指标中的非有限浮点数转换为 JSON 的 null。"""
        if isinstance(value, dict):
            return {k: json_safe(v) for k, v in value.items()}
        return None if isinstance(value, float) and not np.isfinite(value) else value
    (output / 'metrics.json').write_text(json.dumps(json_safe(metrics), indent=2, allow_nan=False), encoding='utf-8')
    (output / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    logging.info('Performance:\n%s', pd.DataFrame({k: metrics[k] for k in ['gross', 'net']}).to_string())
    logging.info('Outputs: %s', output.resolve())


if __name__ == '__main__':
    main()
