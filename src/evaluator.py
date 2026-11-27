"""计算每日 Spearman 秩相关及等权五分组收益。"""
from __future__ import annotations
import numpy as np
import pandas as pd


def rank_ic(signal: pd.DataFrame, label: pd.DataFrame, min_assets: int = 10) -> pd.Series:
    """由对齐的信号和标签计算每日 RankIC，并列名次取平均。"""
    valid = signal.notna() & label.notna()
    left, right = signal.where(valid), label.where(valid)
    return left.rank(axis=1).corrwith(right.rank(axis=1), axis=1).where(valid.sum(axis=1) >= min_assets)


def ic_statistics(ic: pd.Series) -> dict[str, float]:
    """汇总日度 IC，年化 ICIR 按日频 ICIR 乘以 252 的平方根计算。"""
    clean = ic.dropna()
    std = clean.std(ddof=1)
    ir = float(clean.mean() / std) if std > 0 else np.nan
    return {'ic_mean': float(clean.mean()), 'ic_std': float(std), 'icir_daily': ir,
            'icir_annualized': ir * np.sqrt(252), 'ic_win_rate': float((clean > 0).mean()),
            'ic_days': int(len(clean))}


def quintile_returns(signal: pd.DataFrame, label: pd.DataFrame) -> pd.DataFrame:
    """按信号将每日股票等分为五组，返回各组以及半权重多空收益。

    并列按原列顺序打破。任一组员未来收益缺失时，该组当日结果保留为空。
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

    # 各腿按半仓计，使五分组多空收益对应总敞口为 1。
    out['Q5_minus_Q1'] = 0.5 * (out['Q5'] - out['Q1'])
    return out
