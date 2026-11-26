"""Behavioral tests for causality, accounting, neutralization and missing quotes."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from src.backtest import backtest, performance, target_weights
from src.data_loader import clean_data, synthetic_data
from src.data_loader import load_data
from src.evaluator import quintile_returns, rank_ic
from src.factors import compute_factors, forward_returns
from src.model import walk_forward
from src.preprocess import make_controls, preprocess_factors, neutralize


@pytest.fixture
def sample() -> tuple[pd.DataFrame, list[str], pd.DatetimeIndex]:
    """Small deterministic market with enough cross-sectional observations."""
    dates = pd.bdate_range('2021-01-01', periods=160)
    tickers = [f'S{i:02}' for i in range(20)]
    return synthetic_data(tickers, dates), tickers, dates


def test_feature_prefix_invariance(sample: tuple) -> None:
    """Changing future bars must not change any historical transformed feature."""
    raw, tickers, dates = sample
    full = clean_data(raw, tickers, dates)
    prefix = clean_data(raw.iloc[:100], tickers, dates[:100])
    a = preprocess_factors(compute_factors(full), make_controls(full))
    b = preprocess_factors(compute_factors(prefix), make_controls(prefix))
    for name in a:
        assert_frame_equal(a[name].iloc[:100], b[name])


def test_label_clock() -> None:
    """The t signal's return excludes the t -> t+1 overnight move."""
    opening = pd.DataFrame({'A': [100., 110., 121., 133.1]})
    label = forward_returns(opening)
    assert_allclose(label['A'].iloc[:2], [0.1, 0.1])
    assert label.iloc[-2:].isna().all().all()


def test_neutrality() -> None:
    """OLS residuals are orthogonal to intercept and exposure, even with NaNs."""
    rng = np.random.default_rng(9)
    x = pd.DataFrame(rng.normal(size=(15, 20)))
    y = 2 * x + pd.DataFrame(rng.normal(size=x.shape))
    y.iloc[0, 0] = np.nan
    residual = neutralize(y, {'exposure': x})
    assert_allclose(residual.sum(axis=1), 0, atol=1e-10)
    assert_allclose((residual * x).sum(axis=1), 0, atol=1e-10)


def test_walk_forward_no_future_labels(sample: tuple) -> None:
    """Future label poisoning cannot alter a fit's predictions."""
    raw, tickers, dates = sample
    data = clean_data(raw, tickers, dates)
    factors = preprocess_factors(compute_factors(data), make_controls(data))
    labels = forward_returns(data['adj_open'])
    pred, audit = walk_forward(factors, labels, train_days=40, refit_days=21, min_samples=100)
    poisoned = labels.copy()
    # First fit t=41 may use labels through 39, not 40 or later.
    poisoned.iloc[40:] = 1e6
    other, _ = walk_forward(factors, poisoned, 40, 21, min_samples=100)
    assert_frame_equal(pred.iloc[41:62], other.iloc[41:62])
    assert (audit['train_last_label_end'] <= audit['fit_date']).all()
    assert (audit['train_last_signal'] < audit['predict_start']).all()


def test_execution_costs_and_drift() -> None:
    """Flat prices: entry+exit costs; drifting positions require real rebalancing."""
    dates = pd.bdate_range('2024-01-01', periods=5)
    signal = pd.DataFrame(np.tile(np.arange(10), (5, 1)), index=dates)
    prices = signal * 0 + 100.
    daily, weights = backtest(signal, prices)
    # 1 gross entry, zero intermediate turnover, 1 gross exit.
    # Small additional rebalances occur because entry fees reduce the NAV.
    assert_allclose(daily['net_nav'].iloc[-1], 0.998000000001, atol=1e-12)
    assert_allclose(daily['turnover'].iloc[[0, -1]], 1)
    assert_allclose(weights.iloc[-1], 0)
    moved = prices.copy()
    moved.iloc[2:, -2:] = 110
    zero, _ = backtest(signal, moved, 0, 0)
    assert_allclose(zero['gross_return'].iloc[1], 0.05)
    assert zero['turnover'].iloc[1] > 0


def test_suspension_is_frozen_not_future_filtered() -> None:
    """An unquoted held asset cannot be sold; its reappearance realizes the gap."""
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
    """Perfect ordering has IC=1; missing outcome must not change membership."""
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
    """No implicit pct_change padding or feature creation on suspended days."""
    raw, tickers, dates = sample
    raw.loc[dates[50], ('close', tickers[0])] = np.nan
    data = clean_data(raw, tickers, dates)
    factors = compute_factors(data)
    assert all(np.isnan(f.loc[dates[50], tickers[0]]) for f in factors.values())
    assert np.isnan(factors['low_vol_20'].loc[dates[51], tickers[0]])


def test_drawdown_includes_initial_capital() -> None:
    """A first-day loss is a drawdown from initial NAV, not a new starting point."""
    stats = performance(pd.Series([-0.1, 0.0]))
    assert_allclose(stats['max_drawdown'], -0.1)


def test_parquet_cache_round_trip(tmp_path: object, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached request needs neither a generator nor a working network."""
    from pathlib import Path
    cache = Path(str(tmp_path))
    tickers = [f'S{i:02}' for i in range(10)]
    first, _ = load_data('2024-01-01', '2024-03-01', tickers, cache, demo=True)
    def must_not_generate(*args: object, **kwargs: object) -> None:
        """Fail if an existing request cache is not reused."""
        raise AssertionError('Unexpected regeneration of cached data')
    monkeypatch.setattr('src.data_loader.synthetic_data', must_not_generate)
    second, _ = load_data('2024-01-01', '2024-03-01', tickers, cache, demo=True)
    assert_frame_equal(first['adj_close'], second['adj_close'])


def test_open_execution_does_not_use_same_day_volume(sample: tuple) -> None:
    """An observed opening is tradable even when the later daily volume is bad."""
    raw, tickers, dates = sample
    raw.loc[dates[50], ('volume', tickers[0])] = 0
    data = clean_data(raw, tickers, dates)
    assert not data['valid'].loc[dates[50], tickers[0]]
    assert np.isfinite(data['adj_open'].loc[dates[50], tickers[0]])
