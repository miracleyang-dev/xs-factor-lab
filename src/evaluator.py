"""Daily Spearman IC and descriptive equal-weight quintile returns."""
from __future__ import annotations
import numpy as np
import pandas as pd


def rank_ic(signal: pd.DataFrame, label: pd.DataFrame, min_assets: int = 10) -> pd.Series:
    """Spearman on pairwise complete cross sections, including average tie ranks."""
    valid = signal.notna() & label.notna()
    left, right = signal.where(valid), label.where(valid)
    return left.rank(axis=1).corrwith(right.rank(axis=1), axis=1).where(valid.sum(axis=1) >= min_assets)


def ic_statistics(ic: pd.Series) -> dict[str, float]:
    """Daily ICIR=mean/sample std; annualized ICIR multiplies sqrt(252)."""
    clean = ic.dropna()
    std = clean.std(ddof=1)
    ir = float(clean.mean() / std) if std > 0 else np.nan
    return {'ic_mean': float(clean.mean()), 'ic_std': float(std), 'icir_daily': ir,
            'icir_annualized': ir * np.sqrt(252), 'ic_win_rate': float((clean > 0).mean()),
            'ic_days': int(len(clean))}


def quintile_returns(signal: pd.DataFrame, label: pd.DataFrame) -> pd.DataFrame:
    """Form groups with signal information only; missing realized legs stay NaN.

    Stable column order breaks ties. No future-return-based re-ranking or
    reweighting: a missing held leg invalidates that group/date in this report.
    """
    count = signal.notna().sum(axis=1)
    ranks = signal.rank(axis=1, method='first')
    groups = np.ceil(ranks.mul(5).div(count, axis=0)).where(count.ge(10), axis=0)
    result = {}
    for group in range(1, 6):
        member = groups.eq(group)
        n = member.sum(axis=1)
        complete = (~member | label.notna()).all(axis=1)
        result[f'Q{group}'] = label.where(member, 0).sum(axis=1).div(n.replace(0, np.nan)).where(complete)
    out = pd.DataFrame(result)
    out['Q5_minus_Q1'] = 0.5 * (out['Q5'] - out['Q1'])
    return out
