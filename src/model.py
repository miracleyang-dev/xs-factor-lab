"""按时间滚动拟合 Ridge，标准化参数仅用训练窗口估计。"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)


def walk_forward(factors: dict[str, pd.DataFrame], labels: pd.DataFrame,
                 train_days: int = 252, refit_days: int = 21,
                 alpha: float = 10.0, min_samples: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """从因子宽表和收益标签生成滚动样本外预测及拟合审计。

    信号日 t 收盘时，最近已兑现的标签是 t−2，其收益结束于 t 日开盘。
    训练窗口包含截至 t−2 的 train_days 个信号日。模型在随后 refit_days 个交易日内保持固定。
    """
    if train_days < 2 or refit_days < 1 or alpha <= 0:
        raise ValueError('Invalid walk-forward parameters.')
    cube = np.stack([f.reindex_like(labels).to_numpy(dtype=float) for f in factors.values()], axis=-1)
    y = labels.to_numpy(dtype=float)
    predictions = np.full(y.shape, np.nan)
    audit = []
    for t in range(train_days + 1, len(labels) - 1, refit_days):
        lo, hi = t - train_days - 1, t - 1
        x_train, y_train = cube[lo:hi].reshape(-1, cube.shape[-1]), y[lo:hi].reshape(-1)
        valid = np.isfinite(x_train).all(axis=1) & np.isfinite(y_train)

        # 用清洗后的股票日样本数衡量窗口是否可拟合，跳过的预测块保留缺失。
        if valid.sum() < min_samples:
            continue

        # 每次重训都重新估计缩放参数，预处理与模型只接触这一窗口的训练样本。
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        estimator.fit(x_train[valid], y_train[valid])
        stop = min(t + refit_days, len(labels) - 1)
        x_test = cube[t:stop].reshape(-1, cube.shape[-1])
        usable = np.isfinite(x_test).all(axis=1)
        block = np.full(len(x_test), np.nan)
        if usable.any():
            block[usable] = estimator.predict(x_test[usable])
        predictions[t:stop] = block.reshape(stop - t, y.shape[1])
        audit.append({'fit_date': labels.index[t], 'train_start': labels.index[lo],
            'train_last_signal': labels.index[hi - 1],
            'train_last_label_end': labels.index[hi + 1],
            'predict_start': labels.index[t], 'predict_end': labels.index[stop - 1],
            'train_samples': int(valid.sum())})
        LOGGER.info('Fit %s: %d samples -> %s', labels.index[t].date(), valid.sum(), labels.index[stop-1].date())
    return pd.DataFrame(predictions, index=labels.index, columns=labels.columns), pd.DataFrame(audit)
