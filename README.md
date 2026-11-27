# Cross-Sectional Multi-Factor Alpha Research

**English** | [简体中文](README.zh-CN.md)

Python 3.10+ pipeline for six price/volume factors, daily cross-sectional preprocessing, RankIC and quintile evaluation, walk-forward Ridge predictions, and a transaction-cost-aware long/short backtest. Default period: 2021-01-01 through 2025-12-31, inclusive.

## Quick start

Windows PowerShell, from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://pypi.org/simple
.\.venv\Scripts\python.exe run_pipeline.py --demo
.\.venv\Scripts\python.exe run_pipeline.py --market us
.\.venv\Scripts\python.exe run_pipeline.py --market cn
.\.venv\Scripts\python.exe -m pytest -q
```

On macOS/Linux, use `python3 -m venv .venv` and replace the interpreter path with `.venv/bin/python`. No GPU or LightGBM is required.

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --refresh
.\.venv\Scripts\python.exe run_pipeline.py --start 2022-01-01 --end 2025-12-31 --train-days 252 --refit-days 21 --ridge-alpha 10 --fee-bps 5 --slippage-bps 5
```

Allow roughly 300 trading days and at least 10 instruments. `--tickers` accepts a custom fixed universe, and `--output` changes the output directory. The default `--market us` uses the NYSE calendar and Yahoo with a Nasdaq fallback. Use `--provider yahoo` or `--provider nasdaq` to select one US source. `--market cn` uses the Shanghai trading calendar and Tencent daily bars for Shanghai and Shenzhen A shares. Source, universe, calendar and default output path are selected independently for each market. Real-data failures raise errors. Refresh failures or loss of cached dates preserve the previous cache.

## Project layout

| Path | Purpose |
|---|---|
| `run_pipeline.py` | Pipeline, metrics, plots and audit logs |
| `src/data_loader.py` | Market calendars, Yahoo/Nasdaq data, validation and caching |
| `src/ashare.py` | Tencent A-share daily bars |
| `src/factors.py` | Six factors and forward opening-price labels |
| `src/preprocess.py` | MAD clipping, standardization and OLS residuals |
| `src/evaluator.py` | RankIC, ICIR and quintile returns |
| `src/model.py` | Walk-forward Ridge |
| `src/backtest.py` | Cash/share accounting, costs and frozen positions |
| `tests/` | Causality, accounting and missing-data tests |
| `data/` | Generated parquet caches and source metadata |
| `outputs/demo/` | Synthetic demonstration artifacts |
| `outputs/real/` | US real-market artifacts |
| `outputs/a_share/` | A-share research artifacts |
| `VALIDATION.md` | Historical validation record (Chinese) |

Generated data and outputs are excluded from Git.

## Factors and preprocessing

Prices below are adjusted; dollar volume is raw close times vendor volume. Windows use trading days.

| Factor | Definition |
|---|---|
| Short-term reversal | Negative 5-day close return |
| Medium-term momentum | 20-day close return |
| Low volatility | Negative 20-day return sample standard deviation |
| Price-volume correlation | 20-day Pearson correlation of close and volume |
| Abnormal dollar volume | Current dollar volume / previous 20-day mean, excluding today |
| Intraday mean reversion | ((high + low) / 2 - close) / (high - low); missing for zero range |

Each daily cross-section is clipped at median ± 3 raw MAD, standardized using population standard deviation, then residualized against an intercept, 60-day volatility and log 20-day mean dollar volume. Controls are also clipped and standardized; at least 10 valid instruments are required. Residuals below 1e-12 are zeroed. This is volatility/liquidity proxy neutralization, not industry or market-cap neutrality. Portfolio selection can reintroduce exposure.

Single-factor analysis buys high values and sells low values. Factor directions must not be selected using full-sample results and then presented as out-of-sample discoveries.

## Timing and leakage prevention

The label for signal date t is:

$$y_{t,i}=O_{t+2,i}/O_{t+1,i}-1.$$

Features use information through the close of t; trades execute at the open of t+1. Training uses 252 signal dates from t-253 through t-2, excluding the uncompleted t-1 label. A model predicts 21 days before refitting; the portfolio still rebalances daily. StandardScaler is fitted only on training data. Hyperparameters are fixed; tuning requires nested temporal validation with the same label boundary.

Audit tables record training dates, label completion, prediction blocks and sample counts. Tests verify that truncating future data preserves historical features and corrupting unavailable future labels preserves current predictions. Quintile membership is selected before matching future returns; missing future returns do not trigger retrospective reranking or reweighting. Full-sample factor analysis is descriptive.

## Evaluation and accounting

RankIC is daily Spearman correlation with average tied ranks. Reports include mean, sample standard deviation, daily ICIR, sqrt(252)-scaled ICIR, positive fraction and valid days. Annualized ICIR is not an autocorrelation-adjusted significance test.

Quintiles are approximately equal-sized, with ties resolved by input order. Gross-one long/short return is 0.5 × (Q5 - Q1), before costs. Missing periods remain missing and cannot establish continuous investability.

The portfolio targets the top/bottom 20% of predictions at +0.5/-0.5 times NAV: gross exposure 1, net dollar exposure 0. Fewer than 10 valid signals or constant predictions produce a cash target. Dollar neutrality does not guarantee beta neutrality; frozen positions can cause exposure drift.

At each open, existing shares are revalued, targets use pre-trade NAV, and costs are deducted from cash. Turnover equals total absolute traded notional / pre-trade NAV, without dividing by two. Defaults are 5 bps fees plus 5 bps slippage per traded notional, roughly 10 bps for entry and 20 bps for a full gross-one round trip. Position drift and costs feed into subsequent trades. Tradable positions are liquidated at the final open with costs. Gross and net curves use separate accounting runs.

Asset calculations are vectorized; exact self-financing accounting uses a chronological state loop. Performance uses 252-day annualization, zero risk-free Sharpe and initial NAV 1 for drawdown. Return dates refer to opening valuation/rebalancing and include entry and liquidation costs.

## Data limitations

The default 50-stock technology/large-cap candidate list is fixed, not a historical top-50 liquidity universe. Survivorship and hindsight selection bias remain. Custom tickers do not implement dynamic historical membership.

Yahoo downloads retain raw OHLC, adjusted close and volume with `auto_adjust=False`. Nasdaq supplies split-adjusted OHLCV without a dividend-adjusted close, so Nasdaq runs set adjusted close equal to close and report price returns excluding cash dividends. The selected source and adjustment basis are recorded in run metadata. Dollar volume is a proxy, not transaction-level value or free-float turnover. Vendor volume and adjusted histories may be revised; this is not a point-in-time archive.

Each market uses its own exchange calendar. OHLCV is not forward/backfilled; rolling factors require complete observations. Unquoted holdings are frozen and valued at their last available open; resumed quotes realize price jumps. Permanent delistings without liquidation data cannot be reconstructed reliably. Review frozen holdings and data gaps in run metadata.

The A-share default is a fixed 30-stock sample. Its theoretical long/short returns are for signal evaluation. The ledger does not model T+1 sell eligibility, fills at daily price limits, short-borrow availability or fees, sell-side stamp duty, transfer fees, or minimum brokerage commissions.

Borrow availability/fees, cash interest, margin rules, taxes, partial fills and realistic market impact are omitted. Adjusted opening prices approximate total returns rather than explicit dividend cash accounting. Results do not establish executable investment performance.

## Outputs and validation

Runs generate metrics/configuration/source/package JSON, walk-forward audit and daily NAV/cost/turnover/exposure CSV, prediction/factor/weight parquet, factor IC/quintile CSV, and charts for cumulative IC, quintiles, portfolio NAV, drawdown and turnover. After a demo run, inspect `outputs/demo/portfolio_nav.png`.

Reports should identify source, price-adjustment basis, period, universe, missing data, prediction start, training windows, IC statistics, gross/net performance, costs, turnover, frozen holdings and limitations.

See the [validation record and real-data Ridge sensitivity table](VALIDATION.md) for tested market/date scopes, turnover and gross/net results. The [Chinese version](README.zh-CN.md) includes expanded formulas and accounting details.

## References

- [yfinance download API](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
- [scikit-learn: data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [Pandas Market Calendars](https://pandas-market-calendars.readthedocs.io/)
