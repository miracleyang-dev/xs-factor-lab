"""用向量化资产运算和按日期递推的自融资账本模拟调仓。"""
from __future__ import annotations
import numpy as np
import pandas as pd


def target_weights(signal: pd.DataFrame, fraction: float = 0.2, min_assets: int = 10) -> pd.DataFrame:
    """按信号分位生成两侧各占净值 50% 的目标权重。信号一致时持有现金。"""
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
    """按前一日信号和当日复权开盘价回测，返回逐日账本及实际权重。

    停牌持仓按最近可见价格估值，复牌时反映价格跳变。
    调仓金额以交易前净值为基准，费用从现金扣除。
    最后一日开盘平掉可成交持仓，仍冻结的持仓单独记录。
    """
    if fee_bps < 0 or slippage_bps < 0:
        raise ValueError('Costs must be nonnegative.')
    if adj_open.empty or not adj_open.index.is_monotonic_increasing or not adj_open.index.is_unique:
        raise ValueError('Prices need a nonempty, unique, ascending date index.')
    signal = signal.reindex_like(adj_open)
    targets = target_weights(signal, fraction).shift(1).fillna(0).to_numpy(copy=True)

    # 期末按预定时点平仓。
    targets[-1] = 0
    prices = adj_open.to_numpy(dtype=float)
    shares = np.zeros(prices.shape[1])
    marks = np.zeros_like(shares)
    cash, equity = 1.0, 1.0
    rate = (fee_bps + slippage_bps) / 1e4
    records, realized = [], np.zeros_like(prices)

    # 现金、净值和停牌股份依赖上一日状态，需要按日期递推。
    # 每个交易日内的资产运算使用向量化。
    for i in range(len(prices)):
        observed = np.isfinite(prices[i]) & (prices[i] > 0)
        marks = np.where(observed, prices[i], marks)
        before = cash + shares @ marks
        if before <= 0:
            raise RuntimeError('Portfolio equity exhausted.')
        desired = np.divide(targets[i] * before, marks, out=shares.copy(), where=observed)
        traded = np.where(observed, (desired - shares) * marks, 0)

        # 换手按完整成交额计算，买卖两侧均计入。
        turnover = np.abs(traded).sum() / before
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

    # 此费前曲线用于检查收费账本中的扣费前收益。
    # 正式费前对照由独立的零成本账本生成。
    daily['gross_nav'] = (1 + daily['gross_return']).cumprod()
    weights = pd.DataFrame(realized, index=signal.index, columns=signal.columns)
    return daily, weights.loc[daily.index]


def performance(returns: pd.Series, turnover: pd.Series | None = None) -> dict[str, float]:
    """根据日收益和可选换手率计算 252 日年化收益、波动、夏普及最大回撤。"""
    r = returns.dropna()
    if r.empty or (r <= -1).any():
        raise ValueError('Need nonempty, solvent return observations.')
    nav = (1 + r).cumprod()

    # 将初始净值 1 纳入回撤峰值。
    peak = nav.cummax().clip(lower=1)
    vol = r.std(ddof=1) * np.sqrt(252)
    return {'annualized_return': float(nav.iloc[-1] ** (252 / len(r)) - 1),
        'annualized_volatility': float(vol),
        'sharpe_ratio': float(r.mean() * 252 / vol) if vol > 0 else np.nan,
        'max_drawdown': float((nav / peak - 1).min()),
        'daily_turnover': float(turnover.reindex(r.index).mean()) if turnover is not None else 0.0,
        'total_return': float(nav.iloc[-1] - 1), 'trading_days': int(len(r))}
