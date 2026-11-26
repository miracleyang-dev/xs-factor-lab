"""Same-day MAD clipping, z-scores and batched cross-sectional OLS."""
from __future__ import annotations
import numpy as np
import pandas as pd


def mad_clip(frame: pd.DataFrame, multiple: float = 3.0) -> pd.DataFrame:
    """Clip at median +/- 3 raw MAD; zero MAD implies clipping to median."""
    median = frame.median(axis=1)
    mad = frame.sub(median, axis=0).abs().median(axis=1)
    return frame.clip(lower=median - multiple * mad, upper=median + multiple * mad, axis=0)


def zscore(frame: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional population z-score; constant cross sections become zero."""
    std = frame.std(axis=1, ddof=0)
    return frame.sub(frame.mean(axis=1), axis=0).div(std.mask(std.eq(0), 1), axis=0)


def make_controls(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Use historical volatility and liquidity; do not mislabel liquidity as cap."""
    # A 60-day risk proxy avoids regressing the 20-day low-vol factor onto
    # itself, which would erase it and leave floating-point ranking noise.
    vol = data['adj_close'].pct_change(fill_method=None).rolling(60, min_periods=60).std()
    liquidity = np.log(data['dollar_volume'].rolling(20, min_periods=20).mean())
    return {'volatility': zscore(mad_clip(vol)), 'log_liquidity': zscore(mad_clip(liquidity))}


def neutralize(frame: pd.DataFrame, controls: dict[str, pd.DataFrame], min_assets: int = 10) -> pd.DataFrame:
    """Batched daily OLS residuals via pseudoinverse, including an intercept.

    Mask each regression's incomplete rows before forming X'X/X'y. No data
    from other dates enters a cross-sectional transform.
    """
    y = frame.to_numpy(dtype=float)
    x = np.stack([np.ones_like(y)] + [v.reindex_like(frame).to_numpy(dtype=float)
                                       for v in controls.values()], axis=-1)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=-1)
    xm = np.where(valid[..., None], x, 0)
    ym = np.where(valid, y, 0)
    xtx = np.einsum('tnp,tnq->tpq', xm, xm)
    xty = np.einsum('tnp,tn->tp', xm, ym)
    beta = np.einsum('tpq,tq->tp', np.linalg.pinv(xtx, rcond=1e-10), xty)
    residual = y - np.einsum('tnp,tp->tn', x, beta)
    residual = np.where(np.abs(residual) < 1e-12, 0.0, residual)
    valid &= (valid.sum(axis=1) >= max(min_assets, x.shape[-1] + 2))[:, None]
    return pd.DataFrame(np.where(valid, residual, np.nan), index=frame.index, columns=frame.columns)


def preprocess_factors(factors: dict[str, pd.DataFrame], controls: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Apply MAD -> z-score -> OLS independently for each factor."""
    return {name: neutralize(zscore(mad_clip(frame)), controls) for name, frame in factors.items()}
