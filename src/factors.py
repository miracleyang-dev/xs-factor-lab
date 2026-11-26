"""Pure wide-matrix factors: no per-row or per-stock Python loops."""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_factors(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compute six close-observable factors with complete rolling windows."""
    close, volume = data['adj_close'], data['factor_volume']
    ret = close.pct_change(fill_method=None)
    dollar = data['dollar_volume']
    high, low = data['adj_high'], data['adj_low']
    factors = {
        'reversal_5': -close.pct_change(5, fill_method=None),
        'momentum_20': close.pct_change(20, fill_method=None),
        'low_vol_20': -ret.rolling(20, min_periods=20).std(ddof=1),
        'price_volume_corr_20': close.rolling(20, min_periods=20).corr(volume),
        # Prior 20 days: the denominator excludes today's observation.
        'dollar_volume_anomaly': dollar / dollar.shift(1).rolling(20, min_periods=20).mean(),
        'intraday_reversion': ((high + low) / 2 - close) / (high - low).replace(0, np.nan),
    }
    return {name: value.where(data['valid']).replace([np.inf, -np.inf], np.nan)
            for name, value in factors.items()}


def forward_returns(adj_open: pd.DataFrame) -> pd.DataFrame:
    """Signal t -> execute t+1 open -> exit t+2 open; missing opens stay NaN."""
    return adj_open.shift(-2) / adj_open.shift(-1) - 1
