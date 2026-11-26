"""One-command research run; output directories separate synthetic and Yahoo data."""
from __future__ import annotations
import argparse
import json
import logging
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import backtest, performance
from src.data_loader import DEFAULT_TICKERS, load_data
from src.evaluator import ic_statistics, quintile_returns, rank_ic
from src.factors import compute_factors, forward_returns
from src.model import walk_forward
from src.preprocess import make_controls, preprocess_factors

ROOT = Path(__file__).resolve().parent


def arguments() -> argparse.Namespace:
    """Parse reproducible data/model/transaction assumptions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default='2021-01-01')
    parser.add_argument('--end', default='2025-12-31', help='Inclusive date')
    parser.add_argument('--tickers', nargs='+', default=DEFAULT_TICKERS)
    parser.add_argument('--demo', action='store_true', help='Explicit synthetic software demonstration')
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--train-days', type=int, default=252)
    parser.add_argument('--refit-days', type=int, default=21)
    parser.add_argument('--ridge-alpha', type=float, default=10.0)
    parser.add_argument('--fee-bps', type=float, default=5.0)
    parser.add_argument('--slippage-bps', type=float, default=5.0)
    parser.add_argument('--output', type=Path, default=None)
    return parser.parse_args()


def save_plot(path: Path, title: str, frame: pd.DataFrame, ylabel: str) -> None:
    """Save a labeled research chart with baseline and readable legend."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    frame.plot(ax=ax, linewidth=1.2)
    ax.set(title=title, xlabel='Date', ylabel=ylabel)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Fetch, factor, preprocess, evaluate, fit and backtest; save all evidence."""
    args = arguments()
    output = args.output or ROOT / 'outputs' / ('demo' if args.demo else 'yahoo')
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(output / 'pipeline.log', mode='w', encoding='utf-8')], force=True)
    data, metadata = load_data(args.start, args.end, args.tickers, ROOT / 'data', args.demo, args.refresh)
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
        # NaN days remain visible as gaps; no invented return from future fills.
        nav = (1 + groups).cumprod()
        save_plot(output / f'{name}_quintiles.png', f'{name}: gross quintile NAV / 0.5(Q5-Q1)', nav, 'NAV')
    predictions, audit = walk_forward(factors, labels, args.train_days, args.refit_days, args.ridge_alpha)
    if audit.empty:
        raise ValueError('No fitted windows; increase history/universe or reduce --train-days.')
    audit.to_csv(output / 'walk_forward_audit.csv', index=False)
    predictions.to_parquet(output / 'predictions.parquet')
    pd.concat(factors, axis=1).to_parquet(output / 'processed_factors.parquet')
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
    metadata.update({'run_at_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
        'versions': {p: version(p) for p in ['numpy', 'pandas', 'yfinance', 'scikit-learn', 'pyarrow', 'matplotlib']},
        'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'timing': 'close t -> open t+1 -> open t+2; last training label ends no later than fit-date open',
        'last_frozen_assets': int(net['frozen_assets'].iloc[-1]),
        'fixed_universe_survivorship_bias': True})
    def json_safe(value: object) -> object:
        """Convert metric NaN to standards-compliant JSON null recursively."""
        if isinstance(value, dict):
            return {k: json_safe(v) for k, v in value.items()}
        return None if isinstance(value, float) and not np.isfinite(value) else value
    (output / 'metrics.json').write_text(json.dumps(json_safe(metrics), indent=2, allow_nan=False), encoding='utf-8')
    (output / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    logging.info('Performance:\n%s', pd.DataFrame({k: metrics[k] for k in ['gross', 'net']}).to_string())
    logging.info('Outputs: %s', output.resolve())


if __name__ == '__main__':
    main()
