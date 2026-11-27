"""检验数据时序、持仓账本、中性化与缺失行情处理。"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from src.backtest import backtest, performance, target_weights
from src.data_loader import clean_data, parse_nasdaq_history, synthetic_data
from src.data_loader import load_data
from src.evaluator import quintile_returns, rank_ic
from src.factors import compute_factors, forward_returns
from src.model import walk_forward
from src.preprocess import make_controls, preprocess_factors, neutralize


@pytest.mark.parametrize(
    'cli, market, provider, folder, first_ticker',
    [
        ([], 'us', 'auto', 'real', 'AAPL'),
        (['--market', 'us', '--provider', 'nasdaq'], 'us', 'nasdaq', 'real', 'AAPL'),
        (['--market', 'cn'], 'cn', 'tencent', 'a_share', 'sh600519'),
        (['--provider', 'tencent'], 'cn', 'tencent', 'a_share', 'sh600519'),
        (['--demo'], 'us', 'auto', 'demo', 'AAPL'),
    ],
)
def test_market_arguments(monkeypatch, cli, market, provider, folder, first_ticker) -> None:
    """验证市场、行情源、默认股票池和输出目录一起切换。"""
    from run_pipeline import arguments

    monkeypatch.setattr('sys.argv', ['run_pipeline.py', *cli])
    args = arguments()
    assert (args.market, args.provider, args.output.name, args.tickers[0]) == (
        market, provider, folder, first_ticker)


@pytest.mark.parametrize('cli', [
    ['--market', 'us', '--provider', 'tencent'],
    ['--market', 'cn', '--provider', 'yahoo'],
    ['--market', 'cn', '--demo'],
    ['--market', 'us', '--tickers', 'AAPL', '600519.SS'],
    ['--market', 'cn', '--output', 'outputs/real/subdir'],
])
def test_market_argument_conflicts(monkeypatch, cli) -> None:
    """验证跨市场参数在联网和写文件前被拒绝。"""
    from run_pipeline import arguments

    monkeypatch.setattr('sys.argv', ['run_pipeline.py', *cli])
    with pytest.raises(SystemExit) as exc:
        arguments()
    assert exc.value.code == 2


def test_market_preserves_custom_output(monkeypatch, tmp_path) -> None:
    """验证自定义目录中的美股结果受到同样的覆盖保护。"""
    from run_pipeline import arguments

    (tmp_path / 'run_metadata.json').write_text(
        '{"source": "Nasdaq", "exchange_calendar": "NYSE"}', encoding='utf-8')
    monkeypatch.setattr('sys.argv', ['run_pipeline.py', '--market', 'cn', '--output', str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        arguments()
    assert exc.value.code == 2


@pytest.fixture
def sample() -> tuple[pd.DataFrame, list[str], pd.DatetimeIndex]:
    """生成用于测试的固定种子行情、股票列表和交易日。"""
    dates = pd.bdate_range('2021-01-01', periods=160)
    tickers = [f'S{i:02}' for i in range(20)]
    return synthetic_data(tickers, dates), tickers, dates


def test_feature_prefix_invariance(sample: tuple) -> None:
    """验证截断未来行情后历史特征保持一致。"""
    raw, tickers, dates = sample
    full = clean_data(raw, tickers, dates)
    prefix = clean_data(raw.iloc[:100], tickers, dates[:100])
    a = preprocess_factors(compute_factors(full), make_controls(full))
    b = preprocess_factors(compute_factors(prefix), make_controls(prefix))
    for name in a:
        assert_frame_equal(a[name].iloc[:100], b[name])


def test_label_clock() -> None:
    """验证标签收益从信号日次日开盘开始。"""
    opening = pd.DataFrame({'A': [100., 110., 121., 133.1]})
    label = forward_returns(opening)
    assert_allclose(label['A'].iloc[:2], [0.1, 0.1])
    assert label.iloc[-2:].isna().all().all()


def test_neutrality() -> None:
    """验证含缺失值的截面回归残差与截距及控制变量正交。"""
    rng = np.random.default_rng(9)
    x = pd.DataFrame(rng.normal(size=(15, 20)))
    y = 2 * x + pd.DataFrame(rng.normal(size=x.shape))
    y.iloc[0, 0] = np.nan
    residual = neutralize(y, {'exposure': x})
    assert_allclose(residual.sum(axis=1), 0, atol=1e-10)
    assert_allclose((residual * x).sum(axis=1), 0, atol=1e-10)


def test_walk_forward_no_future_labels(sample: tuple) -> None:
    """验证尚未兑现的标签无法影响当前预测块。"""
    raw, tickers, dates = sample
    data = clean_data(raw, tickers, dates)
    factors = preprocess_factors(compute_factors(data), make_controls(data))
    labels = forward_returns(data['adj_open'])
    pred, audit = walk_forward(factors, labels, train_days=40, refit_days=21, min_samples=100)
    poisoned = labels.copy()

    # 首次拟合在第 41 日进行，最近可用标签对应第 39 日信号。
    poisoned.iloc[40:] = 1e6
    other, _ = walk_forward(factors, poisoned, 40, 21, min_samples=100)
    assert_frame_equal(pred.iloc[41:62], other.iloc[41:62])
    assert (audit['train_last_label_end'] <= audit['fit_date']).all()
    assert (audit['train_last_signal'] < audit['predict_start']).all()


def test_execution_costs_and_drift() -> None:
    """验证建仓和平仓费用，以及持仓漂移产生的再平衡。"""
    dates = pd.bdate_range('2024-01-01', periods=5)
    signal = pd.DataFrame(np.tile(np.arange(10), (5, 1)), index=dates)
    prices = signal * 0 + 100.
    daily, weights = backtest(signal, prices)

    # 建仓和平仓各交易一倍净值，平价下中途换手主要来自费用。
    assert_allclose(daily['net_nav'].iloc[-1], 0.998000000001, atol=1e-12)
    assert_allclose(daily['turnover'].iloc[[0, -1]], 1)
    assert_allclose(weights.iloc[-1], 0)
    moved = prices.copy()
    moved.iloc[2:, -2:] = 110
    zero, _ = backtest(signal, moved, 0, 0)
    assert_allclose(zero['gross_return'].iloc[1], 0.05)
    assert zero['turnover'].iloc[1] > 0


def test_suspension_is_frozen_not_future_filtered() -> None:
    """验证停牌期间冻结股份，复牌时计入价格跳变。"""
    signal = pd.DataFrame(np.tile(np.arange(10), (5, 1)), index=pd.bdate_range('2024-01-01', periods=5))
    prices = signal * 0 + 100.
    prices.iloc[2, -1] = np.nan
    prices.iloc[3:, -1] = 120
    signal.iloc[1:, -1] = np.nan
    daily, weights = backtest(signal, prices, 0, 0)
    assert daily['frozen_assets'].iloc[1] == 1
    assert weights.iloc[1, -1] > 0
    assert daily['gross_return'].iloc[2] > 0.04


def test_rank_ic_and_groups() -> None:
    """验证完全同序时 IC 为 1，缺失标签时分组成员保持原样。"""
    signal = pd.DataFrame([np.arange(10.)])
    labels = signal / 100
    assert_allclose(rank_ic(signal, labels), 1)
    missing = labels.copy()
    missing.iloc[0, -1] = np.nan
    groups = quintile_returns(signal, missing)
    assert np.isnan(groups['Q5'].iloc[0])
    assert_allclose(groups['Q1'].iloc[0], 0.005)
    weights = target_weights(signal)
    assert_allclose(weights.sum(axis=1), 0)
    assert_allclose(weights.abs().sum(axis=1), 1)


def test_missing_data_never_backfilled(sample: tuple) -> None:
    """验证滚动收益和因子计算保留停牌导致的缺失。"""
    raw, tickers, dates = sample
    raw.loc[dates[50], ('close', tickers[0])] = np.nan
    data = clean_data(raw, tickers, dates)
    factors = compute_factors(data)
    assert all(np.isnan(f.loc[dates[50], tickers[0]]) for f in factors.values())
    assert np.isnan(factors['low_vol_20'].loc[dates[51], tickers[0]])


def test_drawdown_includes_initial_capital() -> None:
    """验证初始净值 1 参与最大回撤计算。"""
    stats = performance(pd.Series([-0.1, 0.0]))
    assert_allclose(stats['max_drawdown'], -0.1)


def test_parquet_cache_round_trip(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证命中缓存后可以直接复用模拟行情。"""
    from pathlib import Path
    cache = Path(str(tmp_path))
    tickers = [f'S{i:02}' for i in range(10)]
    first, _ = load_data('2024-01-01', '2024-03-01', tickers, cache, demo=True)
    def must_not_generate(*args: object, **kwargs: object) -> None:
        """在重新生成行情时主动让缓存复用测试失败。"""
        raise AssertionError('Unexpected regeneration of cached data')
    monkeypatch.setattr('src.data_loader.synthetic_data', must_not_generate)
    second, _ = load_data('2024-01-01', '2024-03-01', tickers, cache, demo=True)
    assert_frame_equal(first['adj_close'], second['adj_close'])


def test_nasdaq_history_parser() -> None:
    """验证 Nasdaq 价格与成交量文本正确转换为数值和日期索引。"""
    payload = {'data': {'totalRecords': 2, 'tradesTable': {'rows': [
        {'date': '01/05/2021', 'open': '$11.00', 'high': '$12.00', 'low': '$10.50',
         'close': '$11.50', 'volume': '1,234'},
        {'date': '01/04/2021', 'open': '$10.00', 'high': '$11.00', 'low': '$9.50',
         'close': '$10.50', 'volume': '2,345'},
    ]}}}
    result = parse_nasdaq_history(payload, 'TEST', '2021-01-04', '2021-01-05')
    assert result.index.tolist() == list(pd.to_datetime(['2021-01-04', '2021-01-05']))
    assert_allclose(result.loc['2021-01-04', ['open', 'high', 'low', 'close', 'adj_close', 'volume']],
                    [10, 11, 9.5, 10.5, 10.5, 2345])


def test_open_execution_does_not_use_same_day_volume(sample: tuple) -> None:
    """验证开盘成交判断与当日后续成交量无关。"""
    raw, tickers, dates = sample
    raw.loc[dates[50], ('volume', tickers[0])] = 0
    data = clean_data(raw, tickers, dates)
    assert not data['valid'].loc[dates[50], tickers[0]]
    assert np.isfinite(data['adj_open'].loc[dates[50], tickers[0]])
