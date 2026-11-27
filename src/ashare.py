"""获取腾讯财经的沪深 A 股日线。"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import re
import time

import pandas as pd

DEFAULT_A_TICKERS = (
    'sh600519 sh600036 sh601318 sh600900 sh600276 sh600030 sh600887 '
    'sh601166 sh600309 sh601888 sh601012 sh601899 sh601088 sh601398 '
    'sh601288 sh600690 sh600031 sh600000 sz000858 sz000333 sz000651 '
    'sz000001 sz002415 sz002594 sz002475 sz300750 sz300059 sz300124 '
    'sz300760 sz000568'
).split()
ENDPOINT = 'https://web.ifzq.gtimg.cn/appstock/app/fqkline/get'
LOGGER = logging.getLogger(__name__)


def download_tencent(start: str, end: str, tickers: list[str]) -> pd.DataFrame:
    """按起止日期和股票列表分批下载，返回未复权与后复权行情宽表。"""
    from curl_cffi import requests

    if any(not re.fullmatch(r'(sh6|sz[03])\d{5}', ticker) for ticker in tickers):
        raise ValueError('Use A-share symbols such as sh600519 or sz000001.')

    # 接口限制单次返回条数，按不足两年的区间分批，避免长区间只拿到尾部。
    last = pd.Timestamp(end)
    windows = []
    left = pd.Timestamp(start)
    while left <= last:
        right = min(last, left + pd.Timedelta(days=729))
        windows.append((left.date().isoformat(), right.date().isoformat()))
        left = right + pd.Timedelta(days=1)

    def fetch(ticker: str) -> pd.DataFrame:
        """按股票代码拉取两种口径的日线，返回按日期索引的合并表。"""
        chunks = []
        with requests.Session() as session:
            for left, right in windows:
                frames = []
                for basis in ('', 'hfq'):
                    for attempt in range(3):
                        try:
                            response = session.get(ENDPOINT, params={
                                'param': f'{ticker},day,{left},{right},640,{basis}',
                            }, timeout=15)
                            response.raise_for_status()
                            payload = response.json()
                            if payload['code'] != 0:
                                raise ValueError(payload.get('msg'))
                            item = payload['data'][ticker]
                            rows = item.get('hfqday' if basis else 'day')

                            # 请求成功也可能拿到未复权日线，混用会把除权跳变带进收益。
                            if rows is None and basis and item.get('day'):
                                raise ValueError('Adjusted history unexpectedly returned raw bars.')
                            columns = ['date', 'open', 'close', 'high', 'low', 'volume']
                            frame = pd.DataFrame([row[:6] for row in (rows or [])], columns=columns)
                            frame['date'] = pd.to_datetime(frame['date'], format='%Y-%m-%d')
                            frame = frame.set_index('date').loc[left:right].astype(float)
                            if not frame.index.is_unique:
                                raise ValueError('Duplicate daily bars.')
                            frames.append(frame)
                            break
                        except (ValueError, KeyError, TypeError, requests.exceptions.RequestException):
                            if attempt == 2:
                                raise
                            time.sleep(attempt + 1)
                raw, adjusted = frames

                # 两种口径必须逐日对应，避免合并后把供应商漏数当作停牌。
                if not raw.index.equals(adjusted.index):
                    raise ValueError(f'{ticker}: raw and adjusted sessions differ for {left}–{right}.')

                # 腾讯成交量以手为单位，统一换算为股。
                raw['volume'] *= 100
                chunks.append(raw.join(adjusted.drop(columns='volume').add_prefix('adj_')))
        return pd.concat(chunks).sort_index()

    frames = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = {pool.submit(fetch, ticker): ticker for ticker in tickers}
        for completed, future in enumerate(as_completed(pending), 1):
            ticker = pending[future]
            frames[ticker] = future.result()
            LOGGER.info('Tencent history received for %s (%d/%d)', ticker, completed, len(tickers))
    return pd.concat({ticker: frames[ticker] for ticker in tickers}, axis=1).swaplevel(0, 1, axis=1)
