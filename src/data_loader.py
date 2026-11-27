"""加载多市场日线、请求缓存和显式模拟行情。"""
from __future__ import annotations

import hashlib
import json
import logging
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from src.ashare import download_tencent

LOGGER = logging.getLogger(__name__)
DEFAULT_TICKERS = (
    'AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO ORCL CRM AMD ADBE CSCO IBM '
    'QCOM TXN AMAT MU INTC LRCX KLAC PANW NOW INTU ADI SNPS CDNS ANET '
    'NFLX UBER PLTR SHOP CRWD JPM BAC WFC GS MS V MA BRK-B UNH JNJ '
    'LLY ABBV XOM CVX WMT COST PG'
).split()
FIELDS = ['open', 'high', 'low', 'close', 'adj_close', 'volume']
NASDAQ_SYMBOLS = {'BRK-B': 'BRK.B'}


def sessions(start: str, end: str, calendar: str = 'NYSE') -> pd.DatetimeIndex:
    """按交易所日历返回起止日期之间的交易日，包含边界。"""
    return pd.DatetimeIndex(mcal.get_calendar(calendar).valid_days(start, end)).tz_localize(None)


def clean_data(raw: pd.DataFrame, tickers: list[str], dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """将所选股票的供应商行情对齐到交易日历，返回按字段组织的行情宽表。

    缺失行情保持为空，成交额以未复权收盘价乘供应商成交量估算。
    """
    raw = raw.copy()
    raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    raw = raw.loc[~raw.index.duplicated(keep='last')].sort_index()
    data = {f: raw[f].reindex(index=dates, columns=tickers).astype(float) for f in FIELDS}
    valid = (data['open'].gt(0) & data['high'].gt(0) & data['low'].gt(0)
             & data['close'].gt(0) & data['adj_close'].gt(0) & data['volume'].gt(0)
             & data['high'].ge(data['low']) & data['high'].ge(data['close'])
             & data['low'].le(data['close']) & data['high'].ge(data['open'])
             & data['low'].le(data['open']))

    # 保留原始行情供审计，因子使用通过校验的观测。
    ratio = data['adj_close'] / data['close']
    for f in ['open', 'high', 'low', 'close']:
        data['adj_' + f] = (data[f] * ratio).where(valid)

    # 开盘成交时尚未观测到当日成交量和最高、最低价。
    # 公司行为调整沿用供应商的历史快照。
    data['adj_open'] = (data['open'] * ratio).where(data['open'].gt(0) & ratio.gt(0))

    # 腾讯直接提供后复权 OHLC，沿用原字段，避免按收盘价比例重算开盘价。
    if 'adj_open' in raw.columns.get_level_values(0):
        for field in ('adj_open', 'adj_high', 'adj_low', 'adj_close'):
            adjusted = raw[field].reindex(index=dates, columns=tickers)
            data[field] = adjusted.where(adjusted.gt(0) if field == 'adj_open' else valid)
    data['factor_volume'] = data['volume'].where(valid)
    data['dollar_volume'] = (data['close'] * data['volume']).where(valid)
    data['valid'] = valid
    return data


def synthetic_data(tickers: list[str], dates: pd.DatetimeIndex, seed: int = 42) -> pd.DataFrame:
    """根据股票列表、交易日和随机种子生成可复现的模拟行情宽表。"""
    rng = np.random.default_rng(seed)
    shape = (len(dates), len(tickers))
    market = rng.normal(0.0003, 0.009, (len(dates), 1))
    returns = market + rng.normal(0, 0.015, shape)
    close = 100 * np.exp(np.cumsum(returns, axis=0))
    previous = np.vstack([np.full((1, len(tickers)), 100), close[:-1]])
    opening = previous * np.exp(rng.normal(0, 0.004, shape))
    spread = np.abs(rng.normal(0.008, 0.003, shape))
    arrays = {'open': opening, 'high': np.maximum(opening, close) * (1 + spread),
              'low': np.minimum(opening, close) / (1 + spread), 'close': close,
              'adj_close': close, 'volume': rng.lognormal(16, 0.5, shape)}
    return pd.concat({k: pd.DataFrame(v, index=dates, columns=tickers)
                      for k, v in arrays.items()}, axis=1)


def parse_nasdaq_history(payload: dict, ticker: str, start: str, end: str) -> pd.DataFrame:
    """将 Nasdaq 指定股票的日线响应转换为日期索引的数值表。"""
    try:
        result = payload['data']
        rows = result['tradesTable']['rows']
        total = int(result['totalRecords'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Nasdaq returned an invalid history response for {ticker}.') from exc
    if total != len(rows):
        raise ValueError(f'Nasdaq returned only {len(rows)} of {total} requested rows for {ticker}.')
    if not rows:
        raise ValueError(f'Nasdaq returned no historical rows for {ticker}.')

    frame = pd.DataFrame(rows)
    frame['date'] = pd.to_datetime(frame['date'], format='%m/%d/%Y', errors='raise')
    frame = frame.set_index('date').sort_index()
    frame = frame.loc[pd.Timestamp(start):pd.Timestamp(end)]
    if frame.empty:
        raise ValueError(f'Nasdaq returned no rows inside the requested dates for {ticker}.')
    for field in ['open', 'high', 'low', 'close', 'volume']:
        frame[field] = pd.to_numeric(
            frame[field].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')
    frame['adj_close'] = frame['close']
    return frame[FIELDS]


def download_nasdaq(start: str, end: str, tickers: list[str]) -> pd.DataFrame:
    """并行获取指定股票和日期范围的 Nasdaq 日线，返回行情宽表。

    该接口的价格已做拆股调整。收盘价同时用作复权收盘价，收益不含现金分红。
    """
    from curl_cffi import requests as curl_requests

    headers = {
        'Accept': 'application/json, text/plain, */*',
        'Origin': 'https://www.nasdaq.com',
        'Referer': 'https://www.nasdaq.com/',
        'User-Agent': 'Mozilla/5.0',
    }

    def fetch(ticker: str) -> tuple[str, pd.DataFrame]:
        provider_ticker = NASDAQ_SYMBOLS.get(ticker, ticker)
        url = f'https://api.nasdaq.com/api/quote/{provider_ticker}/historical'
        response = curl_requests.get(url, params={
            'assetclass': 'stocks', 'fromdate': start, 'todate': end, 'limit': 10000,
        }, headers=headers, timeout=30, impersonate='chrome')
        response.raise_for_status()
        return ticker, parse_nasdaq_history(response.json(), ticker, start, end)

    frames: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch, ticker): ticker for ticker in tickers}
        for completed, future in enumerate(as_completed(futures), start=1):
            ticker = futures[future]
            try:
                _, frames[ticker] = future.result()
            except Exception as exc:
                raise RuntimeError(f'Nasdaq history download failed for {ticker}: {exc}') from exc
            LOGGER.info('Nasdaq history received for %s (%d/%d)', ticker, completed, len(tickers))

    raw = pd.concat(frames, axis=1).swaplevel(0, 1, axis=1)
    return raw.reindex(columns=pd.MultiIndex.from_product([FIELDS, tickers]))


def download_yahoo(start: str, end: str, tickers: list[str], cache_dir: Path) -> pd.DataFrame:
    """下载指定日期与股票的 Yahoo 日线，确保每个请求标的都有行情。"""
    import yfinance as yf
    from curl_cffi import requests as curl_requests

    socket.getaddrinfo('query1.finance.yahoo.com', 443)
    probe = curl_requests.get(
        'https://query1.finance.yahoo.com/v8/finance/chart/' + tickers[0],
        params={'range': '5d', 'interval': '1d'}, timeout=10, impersonate='chrome')
    probe.raise_for_status()
    yf.set_tz_cache_location(str(cache_dir / 'yahoo_internal_cache'))
    raw = pd.DataFrame()
    for attempt in range(3):
        LOGGER.info('Yahoo download attempt %d: %d symbols', attempt + 1, len(tickers))
        try:
            downloaded = yf.download(tickers, start=start,
                end=(pd.Timestamp(end) + pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                auto_adjust=False, actions=False, group_by='column',
                progress=False, threads=False, timeout=20, multi_level_index=True)
        except Exception as exc:
            LOGGER.warning('Yahoo download raised %s: %s', type(exc).__name__, exc)
            downloaded = pd.DataFrame()
        if not downloaded.empty:
            downloaded = downloaded.rename(columns={'Open': 'open', 'High': 'high',
                'Low': 'low', 'Close': 'close', 'Adj Close': 'adj_close', 'Volume': 'volume'}, level=0)
            if all(field in downloaded.columns.get_level_values(0) for field in FIELDS):
                raw = downloaded.loc[:, downloaded.columns.get_level_values(0).isin(FIELDS)]
                missing = [t for t in tickers if t not in raw['close'] or raw['close'][t].dropna().empty]
                if not missing:
                    return raw
        if attempt < 2:
            time.sleep(2 ** attempt)
    raise RuntimeError('Yahoo did not return complete history for all requested symbols.')


def load_data(start: str, end: str, tickers: list[str], cache_dir: Path,
              demo: bool = False, refresh: bool = False,
              provider: str = 'auto') -> tuple[dict[str, pd.DataFrame], dict]:
    """按日期、股票和数据来源读取缓存或下载行情，返回行情宽表和来源元数据。

    行情缺口保留为空，完全无有效数据的股票会触发报错。
    自动模式先尝试 Yahoo，下载失败时回退至 Nasdaq。
    """
    calendar = 'SSE' if provider == 'tencent' else 'NYSE'
    dates = sessions(start, end, calendar)
    if len(dates) == 0 or not tickers or len(set(tickers)) != len(tickers):
        raise ValueError('Need a nonempty calendar and unique tickers.')
    sources = {'auto': 'Yahoo Finance', 'yahoo': 'Yahoo Finance',
               'nasdaq': 'Nasdaq', 'tencent': 'Tencent Finance'}
    if provider not in sources:
        raise ValueError(f'Unknown provider: {provider}')
    if demo and provider == 'tencent':
        raise ValueError('Tencent mode requires real A-share data.')
    cache_dir.mkdir(parents=True, exist_ok=True)
    default_source = 'SYNTHETIC' if demo else sources[provider]

    # 保留旧版模拟和显式 Yahoo 的缓存指纹，已有数据可以直接复用。
    legacy_key = {'schema': 1, 'start': start, 'end': end, 'tickers': tickers,
                  'source': default_source}
    key_request = legacy_key if demo or provider == 'yahoo' else {
        **legacy_key, 'schema': 2, 'provider_preference': provider,
    }
    request = {**key_request, 'requested_provider': provider}
    key = hashlib.sha256(json.dumps(key_request, sort_keys=True).encode()).hexdigest()[:16]
    cache_prefix = 'demo' if demo else ('yahoo' if provider == 'yahoo' else provider)
    path = cache_dir / f'{cache_prefix}_{key}.parquet'
    actual_source = default_source
    adjustment_method = ('synthetic prices' if demo else
                         'Yahoo Adj Close' if provider != 'nasdaq' else
                         'split-adjusted OHLCV, cash dividends excluded')
    if provider == 'tencent':
        adjustment_method = 'Tencent backward-adjusted OHLC; raw close and share volume for turnover proxy'
    if path.exists() and not refresh:
        sidecar = path.with_suffix('.json')

        # 自动模式可能用任一美股来源，缺少元数据时无法确定价格口径。
        if provider == 'auto' and not demo and not sidecar.exists():
            raise RuntimeError('Market data cache has no source metadata. Rerun with --refresh.')
        LOGGER.info('Reading cache %s', path)
        raw = pd.read_parquet(path)
        if sidecar.exists():
            cache_meta = json.loads(sidecar.read_text(encoding='utf-8'))
            actual_source = cache_meta.get('source', actual_source)
            adjustment_method = cache_meta.get('price_adjustment', adjustment_method)
    else:
        if demo:
            raw = synthetic_data(tickers, dates)
        else:
            if provider == 'tencent':
                raw = download_tencent(start, end, tickers)
            elif provider == 'nasdaq':
                raw = download_nasdaq(start, end, tickers)
            else:
                try:
                    raw = download_yahoo(start, end, tickers, cache_dir)
                except Exception as exc:
                    if provider == 'yahoo':
                        raise RuntimeError(f'Yahoo history download failed: {exc}') from exc
                    LOGGER.warning('Yahoo unavailable (%s). Falling back to Nasdaq.', exc)
                    raw = download_nasdaq(start, end, tickers)
                    actual_source = 'Nasdaq'
                    adjustment_method = 'split-adjusted OHLCV, cash dividends excluded'
        checked = clean_data(raw, tickers, dates)
        if checked['valid'].sum().eq(0).any():
            raise ValueError('One or more symbols have no valid observations.')

        # 刷新结果覆盖不到旧快照的日期时，保留旧缓存供复跑。
        if path.exists() and refresh:
            previous = pd.read_parquet(path)
            for ticker in tickers:
                old_dates = previous['close'][ticker].dropna().index
                if not old_dates.isin(raw['close'][ticker].dropna().index).all():
                    raise RuntimeError('Refresh is truncated; preserving original cache.')
        temporary = path.with_suffix('.tmp.parquet')
        raw.to_parquet(temporary)
        temporary.replace(path)
        cache_meta = {**request, 'source': actual_source, 'price_adjustment': adjustment_method,
                      'cached_at_utc': datetime.now(timezone.utc).isoformat()}
        path.with_suffix('.json').write_text(json.dumps(cache_meta, indent=2), encoding='utf-8')
    data = clean_data(raw, tickers, dates)
    request['source'] = actual_source
    request['price_adjustment'] = adjustment_method
    request['exchange_calendar'] = calendar
    request['cache'] = str(path.resolve())
    if path.with_suffix('.json').exists():
        request['cache_metadata'] = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    request['missing_sessions'] = {t: int(v) for t, v in (~data['valid']).sum().items()}
    return data, request
