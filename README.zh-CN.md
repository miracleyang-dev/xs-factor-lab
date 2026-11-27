# 截面多因子 Alpha 研究与向量化回测框架

[English](README.md) | **简体中文**

Python 3.10+；六个量价因子 → 每日截面预处理 → RankIC / 五分组 → Walk-Forward Ridge → 次日开盘多空组合 → 交易成本与绩效图表。默认区间 **2021-01-01 至 2025-12-31（含首尾）**。

## 快速开始

Windows PowerShell，在项目根目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://pypi.org/simple
# 离线验证全流程：模拟数据，不代表真实投资表现
.\.venv\Scripts\python.exe run_pipeline.py --demo
# 美股和 A 股分别运行，后续复用各自的 parquet 缓存
.\.venv\Scripts\python.exe run_pipeline.py --market us
.\.venv\Scripts\python.exe run_pipeline.py --market cn
.\.venv\Scripts\python.exe -m pytest -q
```

macOS/Linux 使用 `python3 -m venv .venv`，后续把 `.\.venv\Scripts\python.exe` 换为 `.venv/bin/python`。Ridge 为默认且唯一必需模型，无需 LightGBM / GPU。

```powershell
# 强制刷新；下载失败或刷新丢失旧日期时保留原缓存
.\.venv\Scripts\python.exe run_pipeline.py --refresh
# 自定义研究窗口（至少提供约 300 个交易日和 10 个标的）
.\.venv\Scripts\python.exe run_pipeline.py --start 2022-01-01 --end 2025-12-31 --train-days 252 --refit-days 21 --ridge-alpha 10 --fee-bps 5 --slippage-bps 5
```

`--provider auto` 默认先试 Yahoo，失败后使用 Nasdaq；也可用 `--provider yahoo` 或 `--provider nasdaq` 固定来源。真实行情下载失败会报错，不会切换成模拟数据。运行元数据记录实际来源和价格调整口径。数据使用须遵守供应商条款。

`--market us` 是默认入口，使用 NYSE 日历和美股股票池，产物保存到 `outputs/real/`。`--market cn` 单独使用上交所交易日历和腾讯后复权 OHLC，默认研究沪深两市 30 只固定样本股，产物保存到 `outputs/a_share/`。A 股多空收益用于信号评估。账本未建模 T+1 卖出约束、涨跌停成交、融券可用性和借券费、最低佣金、过户费及卖出印花税。

## 项目结构

```text
data/                 请求参数哈希命名的 parquet 缓存与来源 JSON
src/data_loader.py    NYSE 日历、Yahoo/Nasdaq 行情、校验、原始量与成交额代理
src/factors.py        宽表六因子、次日开盘标签
src/preprocess.py     MAD、Z-score、批量 OLS 残差
src/evaluator.py      Spearman RankIC、ICIR、五分组
src/model.py          252 日训练、21 日预测的 Ridge 时间滚动
src/backtest.py       资产维度向量运算、现金与持仓递推、冻结与复牌
run_pipeline.py       全流程、指标、图表和审计日志
tests/                防泄露、持仓账本、缺失数据等行为测试
outputs/demo/         明确标记 SYNTHETIC 的软件验证产物
outputs/real/         美股真实行情研究产物
outputs/a_share/      A 股真实行情研究产物
requirements.txt     核心运行依赖与测试依赖
```

## 股票池与数据口径

内置 50 只高流动性科技/大盘股**候选固定名单**，见 `DEFAULT_TICKERS`；不声称它们是全市场历史上每一天成交最活跃的前 50。严格历史“流动性前 50”需要可追溯的全市场上市/退市和时点成分库，再用当时可见的滞后成交额排序；Yahoo 固定名单无法满足这个额外数据要求。因此本项目存在幸存者偏差与事后选股偏差，不能用于宣称无偏的可投资策略业绩。`--tickers` 支持替换为自行审核的时点股票池；当前接口是固定名单，不提供动态成分管理。

Yahoo 来源下载 `auto_adjust=False`，保留 raw Open/High/Low/Close、Adj Close 和 Volume，并按 `Adj Close / Close` 计算 adjusted OHLC。Nasdaq 来源提供拆股调整后的 OHLCV，但接口没有股息复权收盘价，代码令 `Adj Close = Close`，因此 Nasdaq 口径的收益不含现金分红。实际来源和调整口径会写入运行元数据。日成交额代理为 `raw Close × Volume`，不是逐笔交易额，也不是真实换手率（缺少流通股数）。供应商成交量可能被修订，不能当作交易所未经修订的逐笔原始量。

使用 NYSE 交易日历重建完整日期轴，不填充 OHLCV，不 `bfill`。上市前、停牌、无量、异常 OHLC 或下载缺口保留缺失，因子滚动窗口默认要求完整观察。回测仅用已有持仓的历史最近开盘价估值；没有报价时不成交，恢复报价后一次计入跳变。永久退市/终止报价缺少清算或退市收益时，无法正确还原损失，末日冻结持仓数写入元数据，结果必须人工复核。价格缺失不能仅凭 Yahoo 分辨停牌还是下载错误。

## 数学定义

令 $C,O,H,L$ 为复权价格，$V$ 为供应商成交量，$D=C^{raw}V$，$r_t=C_t/C_{t-1}-1$。窗口均按交易日，矩阵行是日期、列是 ticker。

| 因子 | 定义 | 含义 |
|---|---|---|
| 短期反转 | $-(C_t/C_{t-5}-1)$ | 最近下跌的股票得分高 |
| 中期动量 | $C_t/C_{t-20}-1$ | 最近上涨的股票得分高 |
| 低波动 | $-\operatorname{std}_{20}(r_t)$ | 样本标准差，ddof=1 |
| 量价相关性 | $\operatorname{corr}_{20}(C_t,V_t)$ | 滚动 Pearson 相关 |
| 成交额异常 | $D_t / (\frac1{20}\sum_{k=1}^{20}D_{t-k})$ | 分母排除当日 |
| 日内均值回归 | $((H_t+L_t)/2-C_t)/(H_t-L_t)$ | 接近低点收盘得分高；零振幅缺失 |

不预先对量价相关、成交额异常强行设定多空方向；单因子均按高值买入、低值卖出展示，方向可由训练期研究决定，不能看完整样本 IC 后反向再宣称样本外收益。

### 截面预处理

对每个交易日、每个因子独立执行：

1. $m=\operatorname{median}(x)$，$MAD=\operatorname{median}(|x-m|)$，裁剪到 $[m-3MAD,m+3MAD]$。此处是原始 MAD，不乘 1.4826；MAD 为零时裁剪至中位数。
2. $z_i=(x_i-\bar x)/\sigma_x$，截面总体标准差 ddof=0；常数截面置零。
3. $z_i=a+b_1\sigma_{60,i}+b_2\log(\overline D_{20,i})+\epsilon_i$，保留残差。控制变量先做同日 MAD/Z-score；OLS 包含常数项，通过批量伪逆求解，少于 10 个有效标的则不输出。风险代理采用 60 日波动率，避免把 20 日低波因子直接对自身回归而完全消掉；小于 $10^{-12}$ 的残差归零，防止数值噪声被排序或后续缩放放大。

这是**波动率与流动性代理中性化**，没有使用当今市值回填历史，因此不能称为严格市值/行业中性。残差在有效样本上对截距和控制变量正交；选取极端股票后的组合不必仍保持这些暴露为零。

### 标签与时钟：防泄露的核心

$$y_{t,i}=O_{t+2,i}/O_{t+1,i}-1.$$

| 时刻 | 可用信息 / 行为 |
|---|---|
| t 日开盘 | 最后可兑现训练标签为 $y_{t-2}$ |
| t 日收盘后 | 用截至 t 的 OHLCV 做特征和截面处理，生成 t 信号 |
| t+1 日开盘 | 执行 t 信号；订单不依赖 t+1 日收盘量价 |
| t+2 日开盘 | 该持有期收益兑现；可以按新的信号再平衡 |

训练使用信号日期 $[t-253,t-2]$ 共 252 日；`t-1` 标签在当时尚未兑现，必须剔除。训练后的模型连续预测 21 个交易日，再滚动重训。21 日只是模型重训周期，**组合仍每日调仓**。StandardScaler 只在训练样本拟合，Ridge 超参数预先固定，不随机拆分。若调参，需要另加带同等清洗间隔的嵌套时间验证，不能根据本轮样本外结果反复挑参数。

审计表保存每次训练起止日、最后标签结束日、预测范围与训练样本数。测试通过“截断未来数据后历史特征保持一致”及“污染未来标签不影响当前预测块”检查时间因果关系。

同日横截面统计只使用当日可见股票，并非全时间序列拟合。分组先由信号确定，再匹配未来收益；不能先删除未来收益缺失股票再排名。任一持有腿收益缺失时该组收益记缺失，避免事后重分权。完整样本单因子评估是描述性分析，只有滚动预测组合才是模型样本外表现；仍受固定股票池偏差影响。

复权历史是供应商当前快照，后续公司行为可能整体改写历史复权价；收益率及本项目大部分比例因子对常数缩放不敏感，但它仍不是逐日归档的 point-in-time 数据库。

## 评估、组合与成本

每日 RankIC 是共同有效标的的 Spearman 相关（先取平均并列秩，再 Pearson 相关）。输出：均值、样本标准差、日频 $ICIR=\overline{IC}/s_{IC}$、年化参考值 $\sqrt{252}ICIR$、$P(IC>0)$ 和有效天数。年化参考值不做自相关修正，不是显著性检验。

五分组使用等人数近似分组，固定列顺序打破并列；各组等权。多空曲线采用 $0.5(R_{Q5}-R_{Q1})$，与组合 gross=1 口径一致，费前、不含借券费。缺失天数保留图表间断；`cumprod` 跳过缺失的可用期乘积不能当成连续可投资收益。

组合多头 Top 20%、空头 Bottom 20%，两侧各 0.5 倍 NAV，净美元暴露为 0、总杠杆 1；不是多头 100% + 空头 100%。不足 10 个有效信号或完全相同的预测值时持有现金。等分边界并列按 ticker 输入顺序确定，组合不使用未来标签作为过滤条件。“市场中性”在这里仅指目标美元中性，**不保证 beta 中性**；停牌冻结也可能导致实际净敞口偏离零。

开盘先根据价格变化重估已有股份，再计算以交易前 NAV 为基准的目标金额，成交后从现金扣成本。日换手口径为：

$$T_t=\frac{\sum_i|\Delta q_{t,i}|O_{t,i}}{NAV^{pre}_t},\qquad Cost_t=\sum_i|\Delta q_{t,i}|O_{t,i}(5+5)10^{-4}.$$

不除以 2，交易买入与卖出都计入；一个净资本为 1、gross=1 的空仓到满仓交易约付 10 bps，完整往返约 20 bps。持仓漂移与既往扣费均进入实际账本；费用扣款后实际 gross 可能略高于目标 1。最后观测开盘平仓并收费（无法成交的冻结持仓例外）。费前曲线独立运行零成本账本，费后曲线运行收费账本，不用简单从费前累计收益减固定费率。

因子、排序、分组、截面 OLS 和单日资产交易使用 NumPy/Pandas 向量化。精确自融资现金账本沿日期进行一次 O(T) 状态递推，**并非完全无 Python 日期循环**；这样才能准确处理费用引起的 NAV 反馈和停牌冻结。没有逐行 DataFrame apply/iterrows，也没有逐股票交易循环。训练仅循环重训窗口。

绩效以 252 日年化，$CAGR=(NAV_T/NAV_0)^{252/n}-1$，波动率 $\sqrt{252}s(r)$，零无风险利率夏普 $\sqrt{252}\bar r/s(r)$，最大回撤 $\min_t(NAV_t/\max_{s\le t}NAV_s-1)$（包括初始净值 1），日均换手是实际交易额比例的时间平均。收益日期是**当日开盘估值与再平衡后**，与标签使用的信号日期相差两日；调仓费在实际发生日扣除。指标包含首次建仓和终止平仓开盘。

没有模拟借券可得性、借券费、现金利息、保证金约束、税费、开盘排队/部分成交、真实冲击函数；5 bps 滑点只是固定比例假设。复权开盘构建的是总收益近似账本，并非逐笔股息现金账簿。不能直接据此实盘执行。

## 输出与结果展示模板

每次运行产出 `metrics.json`、来源/配置/包版本 `run_metadata.json`、`walk_forward_audit.csv`、逐日净值/费用/换手/实际敞口 `backtest_daily.csv`，以及预测、预处理因子、实际权重 parquet；单因子 IC 与分组收益 CSV；累计 IC、六组分层净值、组合费前费后净值、回撤、换手 PNG。图表日期为各自 CSV 对应的信号或开盘日期。

填写报告时务必区分：

| 项目 | 报告内容 |
|---|---|
| 数据 | Yahoo / SYNTHETIC、下载时间对应日志、区间、股票池、缺失数量 |
| 样本外 | 首次预测日期、滚动训练范围、重训次数 |
| 单因子 | IC 均值、日频 ICIR、胜率、有效天数 |
| 组合 | 费前/费后 CAGR、年化波动率、夏普、最大回撤 |
| 交易 | 单边手续费/滑点、平均换手、冻结持仓、gross/net 敞口 |
| 局限 | 固定股票池与复权快照、未计借券、缺失和退市处理 |

运行 `--demo` 后可查看 `outputs/demo/portfolio_nav.png`（模拟数据，非真实业绩）。

真实行情验证与换手率、Ridge 正则化对比见 [VALIDATION.md](VALIDATION.md)。

## 官方接口参考

- [yfinance.download 参数](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
- [scikit-learn 数据泄露与 Pipeline](https://scikit-learn.org/stable/common_pitfalls.html)
- [Pandas Market Calendars](https://pandas-market-calendars.readthedocs.io/)
