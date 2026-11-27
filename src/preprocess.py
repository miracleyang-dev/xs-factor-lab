"""对每日截面做 MAD 去极值、标准化及批量 OLS 中性化。"""
from __future__ import annotations
import numpy as np
import pandas as pd


def mad_clip(frame: pd.DataFrame, multiple: float = 3.0) -> pd.DataFrame:
    """逐日以中位数和给定倍数的原始 MAD 裁剪，MAD 为零时裁剪至中位数。"""
    median = frame.median(axis=1)
    mad = frame.sub(median, axis=0).abs().median(axis=1)
    return frame.clip(lower=median - multiple * mad, upper=median + multiple * mad, axis=0)


def zscore(frame: pd.DataFrame) -> pd.DataFrame:
    """逐日计算总体标准差口径的 Z 分数，常数截面归零。"""
    std = frame.std(axis=1, ddof=0)
    return frame.sub(frame.mean(axis=1), axis=0).div(std.mask(std.eq(0), 1), axis=0)


def make_controls(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """从行情宽表计算波动率和流动性控制变量，返回标准化后的宽表。"""

    # 以 60 日波动率作控制项，避免 20 日低波因子被自身解释。
    vol = data['adj_close'].pct_change(fill_method=None).rolling(60, min_periods=60).std()
    liquidity = np.log(data['dollar_volume'].rolling(20, min_periods=20).mean())
    return {'volatility': zscore(mad_clip(vol)), 'log_liquidity': zscore(mad_clip(liquidity))}


def neutralize(frame: pd.DataFrame, controls: dict[str, pd.DataFrame], min_assets: int = 10) -> pd.DataFrame:
    """用控制变量对因子逐日做含截距的最小二乘回归，返回残差宽表。

    构造正规方程前屏蔽缺失项，再用伪逆求解。
    """
    y = frame.to_numpy(dtype=float)
    x = np.stack([np.ones_like(y)] + [v.reindex_like(frame).to_numpy(dtype=float)
                                       for v in controls.values()], axis=-1)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=-1)
    xm = np.where(valid[..., None], x, 0)
    ym = np.where(valid, y, 0)

    # 只沿股票维度求和，每个交易日单独得到一组 OLS 系数。
    xtx = np.einsum('tnp,tnq->tpq', xm, xm)
    xty = np.einsum('tnp,tn->tp', xm, ym)
    beta = np.einsum('tpq,tq->tp', np.linalg.pinv(xtx, rcond=1e-10), xty)
    residual = y - np.einsum('tnp,tp->tn', x, beta)

    # 清除浮点误差留下的微小残差，避免后续排序把数值噪声当成信号。
    residual = np.where(np.abs(residual) < 1e-12, 0.0, residual)
    valid &= (valid.sum(axis=1) >= max(min_assets, x.shape[-1] + 2))[:, None]
    return pd.DataFrame(np.where(valid, residual, np.nan), index=frame.index, columns=frame.columns)


def preprocess_factors(factors: dict[str, pd.DataFrame], controls: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """逐因子做 MAD 去极值、标准化和中性化，返回处理后的宽表字典。"""
    return {name: neutralize(zscore(mad_clip(frame)), controls) for name, frame in factors.items()}
