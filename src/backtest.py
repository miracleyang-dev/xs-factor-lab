"""Vectorized asset operations with an exact, chronological self-financing ledger.

Only the stateful cash/share recurrence scans dates. Signals, ranking, portfolio
selection and all per-asset arithmetic use wide NumPy/Pandas arrays.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def target_weights(signal: pd.DataFrame, fraction: float = 0.2, min_assets: int = 10) -> pd.DataFrame:
    """Long/short each 50% NAV; tied constant signals are held in cash."""
    if not 0 < fraction <= 0.5:
        raise ValueError('fraction must be in (0, 0.5].')
    n = signal.notna().sum(axis=1)
    k = np.floor(n * fraction).clip(lower=1)
    rank = signal.rank(axis=1, method='first')
    usable = n.ge(min_assets) & signal.std(axis=1).gt(1e-14)
    long = rank.gt(n - k, axis=0)
    short = rank.le(k, axis=0)
    return (long.astype(float) - short.astype(float)).div(2 * k, axis=0).where(usable, 0, axis=0)


def backtest(signal: pd.DataFrame, adj_open: pd.DataFrame, fee_bps: float = 5,
             slippage_bps: float = 5, fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute yesterday's targets at today's observed adjusted open.

    A missing open prohibits trading that asset, and existing shares remain
    frozen at the last observed mark. Resume marks realize the full gap. This
    can break market neutrality during a suspension; report realized exposure.
    No future observation is used to decide tradability or redistribute weights.
    Dollar targets use pre-trade equity; fees/slippage are cash debits. At the
    final open, flatten tradable positions and charge exit costs. A still-frozen
    final holding is explicitly reported, never silently written off as zero.
    """
    if fee_bps < 0 or slippage_bps < 0:
        raise ValueError('Costs must be nonnegative.')
    if adj_open.empty or not adj_open.index.is_monotonic_increasing or not adj_open.index.is_unique:
        raise ValueError('Prices need a nonempty, unique, ascending date index.')
    signal = signal.reindex_like(adj_open)
    targets = target_weights(signal, fraction).shift(1).fillna(0).to_numpy(copy=True)
    targets[-1] = 0  # terminal liquidation, not a return-dependent selection
    prices = adj_open.to_numpy(dtype=float)
    shares = np.zeros(prices.shape[1])
    marks = np.zeros_like(shares)
    cash, equity = 1.0, 1.0
    rate = (fee_bps + slippage_bps) / 1e4
    records, realized = [], np.zeros_like(prices)
    # Exact cash/NAV feedback and suspended inventory require chronological state.
    # This loop has O(T) iterations; operations over all N assets are vectorized.
    for i in range(len(prices)):
        observed = np.isfinite(prices[i]) & (prices[i] > 0)
        marks = np.where(observed, prices[i], marks)
        before = cash + shares @ marks
        if before <= 0:
            raise RuntimeError('Portfolio equity exhausted.')
        desired = np.divide(targets[i] * before, marks, out=shares.copy(), where=observed)
        traded = np.where(observed, (desired - shares) * marks, 0)
        turnover = np.abs(traded).sum() / before  # full traded notional, not half
        cost = np.abs(traded).sum() * rate
        cash -= traded.sum() + cost
        shares = np.where(observed, desired, shares)
        after = before - cost
        if after <= 0:
            raise RuntimeError('Trading costs exhausted portfolio equity.')
        net_return = after / equity - 1
        gross_return = before / equity - 1
        realized[i] = shares * marks / after
        records.append((gross_return, net_return, turnover, cost / equity,
                        after, np.abs(realized[i]).sum(), realized[i].sum(),
                        int(((shares != 0) & ~observed).sum())))
        equity = after
    daily = pd.DataFrame(records, index=signal.index, columns=['gross_return', 'net_return',
        'turnover', 'cost_return', 'net_nav', 'gross_exposure', 'net_exposure', 'frozen_assets'])
    active = signal.notna().any(axis=1)
    if active.any():
        first = min(int(np.flatnonzero(active)[0]) + 1, len(daily) - 1)
        daily = daily.iloc[first:]
    else:
        raise ValueError('No out-of-sample predictions; need more data or a shorter training window.')
    # Diagnostic gross curve on the same charged ledger; pipeline also runs a
    # fully independent zero-cost ledger for the investable gross comparison.
    daily['gross_nav'] = (1 + daily['gross_return']).cumprod()
    weights = pd.DataFrame(realized, index=signal.index, columns=signal.columns)
    return daily, weights.loc[daily.index]


def performance(returns: pd.Series, turnover: pd.Series | None = None) -> dict[str, float]:
    """252-session CAGR, sample volatility, zero-rate Sharpe and peak drawdown."""
    r = returns.dropna()
    if r.empty or (r <= -1).any():
        raise ValueError('Need nonempty, solvent return observations.')
    nav = (1 + r).cumprod()
    peak = nav.cummax().clip(lower=1)  # includes initial NAV=1
    vol = r.std(ddof=1) * np.sqrt(252)
    return {'annualized_return': float(nav.iloc[-1] ** (252 / len(r)) - 1),
        'annualized_volatility': float(vol),
        'sharpe_ratio': float(r.mean() * 252 / vol) if vol > 0 else np.nan,
        'max_drawdown': float((nav / peak - 1).min()),
        'daily_turnover': float(turnover.reindex(r.index).mean()) if turnover is not None else 0.0,
        'total_return': float(nav.iloc[-1] - 1), 'trading_days': int(len(r))}
