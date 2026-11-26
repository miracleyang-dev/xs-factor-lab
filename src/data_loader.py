"""Yahoo OHLCV, immutable request caches and explicitly synthetic offline data."""
from __future__ import annotations

import hashlib
import json
import logging
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

LOGGER = logging.getLogger(__name__)
DEFAULT_TICKERS = (
    'AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO ORCL CRM AMD ADBE CSCO IBM '
    'QCOM TXN AMAT MU INTC LRCX KLAC PANW NOW INTU ADI SNPS CDNS ANET '
    'NFLX UBER PLTR SHOP CRWD JPM BAC WFC GS MS V MA BRK-B UNH JNJ '
    'LLY ABBV XOM CVX WMT COST PG'
).split()
FIELDS = ['open', 'high', 'low', 'close', 'adj_close', 'volume']


def sessions(start: str, end: str) -> pd.DatetimeIndex:
    """Return NYSE sessions; both requested dates are inclusive."""
    return pd.DatetimeIndex(mcal.get_calendar('NYSE').valid_days(start, end)).tz_localize(None)


def clean_data(raw: pd.DataFrame, tickers: list[str], dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Align to the exchange calendar without filling missing observations.

    Yahoo volume is retained as supplied; dollar volume is raw close * volume,
    a daily proxy rather than exchange-reported actual turnover dollars.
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
    # Keep raw fields for auditing; factors only consume valid observations.
    ratio = data['adj_close'] / data['close']
    for f in ['open', 'high', 'low', 'close']:
        data['adj_' + f] = (data[f] * ratio).where(valid)
    # Execution must not depend on today's closing volume/high/low validity.
    # Corporate-action adjustment comes from the historical vendor snapshot.
    data['adj_open'] = (data['open'] * ratio).where(data['open'].gt(0) & ratio.gt(0))
    data['factor_volume'] = data['volume'].where(valid)
    data['dollar_volume'] = (data['close'] * data['volume']).where(valid)
    data['valid'] = valid
    return data


def synthetic_data(tickers: list[str], dates: pd.DatetimeIndex, seed: int = 42) -> pd.DataFrame:
    """Generate reproducible OHLCV for software tests, never claimed as market data."""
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


def load_data(start: str, end: str, tickers: list[str], cache_dir: Path,
              demo: bool = False, refresh: bool = False) -> tuple[dict[str, pd.DataFrame], dict]:
    """Load a complete request cache or download explicit unadjusted Yahoo bars.

    A failed refresh never overwrites the previous cache. Completely absent
    tickers raise; IPOs and individual missing sessions remain NaN.
    """
    dates = sessions(start, end)
    if len(dates) == 0 or not tickers or len(set(tickers)) != len(tickers):
        raise ValueError('Need a nonempty calendar and unique tickers.')
    cache_dir.mkdir(parents=True, exist_ok=True)
    request = {'schema': 1, 'start': start, 'end': end, 'tickers': tickers,
               'source': 'SYNTHETIC' if demo else 'Yahoo Finance'}
    key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    path = cache_dir / f"{'demo' if demo else 'yahoo'}_{key}.parquet"
    if path.exists() and not refresh:
        LOGGER.info('Reading cache %s', path)
        raw = pd.read_parquet(path)
    else:
        if demo:
            raw = synthetic_data(tickers, dates)
        else:
            import yfinance as yf
            from curl_cffi import requests as curl_requests
            try:
                socket.getaddrinfo('query1.finance.yahoo.com', 443)
                # A single bounded request catches curl/proxy/cookie-host
                # connectivity problems before launching a 50-symbol batch.
                probe = curl_requests.get(
                    'https://query1.finance.yahoo.com/v8/finance/chart/' + tickers[0],
                    params={'range': '5d', 'interval': '1d'}, timeout=10,
                    impersonate='chrome')
                probe.raise_for_status()
            except OSError as exc:
                raise RuntimeError('Yahoo DNS unavailable; cached requests or explicit --demo are still usable.') from exc
            except Exception as exc:
                raise RuntimeError('Yahoo connectivity probe failed; retry later or explicitly use --demo.') from exc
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
                    if all(f in downloaded.columns.get_level_values(0) for f in FIELDS):
                        raw = downloaded.loc[:, downloaded.columns.get_level_values(0).isin(FIELDS)]
                        missing = [t for t in tickers if t not in raw['close'] or raw['close'][t].dropna().empty]
                        if not missing:
                            break
                if attempt < 2:
                    time.sleep(2 ** attempt)
            if raw.empty or any(t not in raw['close'] or raw['close'][t].dropna().empty for t in tickers):
                raise RuntimeError('Yahoo request incomplete. Retry later; use --demo explicitly for offline verification.')
        checked = clean_data(raw, tickers, dates)
        if checked['valid'].sum().eq(0).any():
            raise ValueError('One or more symbols have no valid observations.')
        if path.exists() and refresh:
            previous = pd.read_parquet(path)
            for ticker in tickers:
                old_dates = previous['close'][ticker].dropna().index
                if not old_dates.isin(raw['close'][ticker].dropna().index).all():
                    raise RuntimeError('Refresh is truncated; preserving original cache.')
        temporary = path.with_suffix('.tmp.parquet')
        raw.to_parquet(temporary)
        temporary.replace(path)
        cache_meta = {**request, 'cached_at_utc': datetime.now(timezone.utc).isoformat()}
        path.with_suffix('.json').write_text(json.dumps(cache_meta, indent=2), encoding='utf-8')
    data = clean_data(raw, tickers, dates)
    request['cache'] = str(path.resolve())
    if path.with_suffix('.json').exists():
        request['cache_metadata'] = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    request['missing_sessions'] = {t: int(v) for t, v in (~data['valid']).sum().items()}
    return data, request
