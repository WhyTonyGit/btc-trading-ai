import time
import requests
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from config import (BINANCE_BASE_URL, KLINES_ENDPOINT, MAX_LIMIT,
                    REQUEST_DELAY, RAW_DIR)


class BinanceLoader:
    """Загружает исторические kline-данные с Binance Public API."""

    COLUMNS = [
        'open_time', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades',
        'taker_buy_volume', 'taker_buy_quote', 'ignore'
    ]

    NUMERIC_COLS = [
        'open', 'high', 'low', 'close', 'volume',
        'quote_volume', 'trades', 'taker_buy_volume', 'taker_buy_quote'
    ]

    def __init__(self, symbol: str, interval: str):
        self.symbol = symbol
        self.interval = interval
        self.url = BINANCE_BASE_URL + KLINES_ENDPOINT

    def _fetch_batch(self, start_ts: int, end_ts: int) -> list:
        """Запрашивает один батч до 1000 свечей."""
        params = {
            'symbol': self.symbol,
            'interval': self.interval,
            'startTime': start_ts,
            'endTime': end_ts,
            'limit': MAX_LIMIT
        }
        try:
            response = requests.get(self.url, params=params, timeout=10)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f'[ERROR] Запрос упал: {e}')
            time.sleep(5)
            return []

    def load(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Загружает все свечи в указанном диапазоне."""
        start_ts = int(pd.Timestamp(start_date).timestamp() * 1000)
        end_ts = int(pd.Timestamp(end_date).timestamp() * 1000)

        # Оценка общего количества для прогресс-бара
        interval_ms = self._interval_to_ms(self.interval)
        total_estimated = (end_ts - start_ts) // interval_ms

        all_data = []
        current_start = start_ts

        with tqdm(total=total_estimated, desc=f'Загрузка {self.symbol}') as pbar:
            while current_start < end_ts:
                batch = self._fetch_batch(current_start, end_ts)
                if not batch:
                    break

                all_data.extend(batch)
                pbar.update(len(batch))

                # Следующий запрос начинается после последней свечи
                current_start = batch[-1][0] + 1

                # Если получили меньше, чем максимум — больше данных нет
                if len(batch) < MAX_LIMIT:
                    break

                time.sleep(REQUEST_DELAY)

        return self._to_dataframe(all_data)

    @staticmethod
    def _interval_to_ms(interval: str) -> int:
        """Переводит интервал в миллисекунды."""
        units = {'m': 60_000, 'h': 3_600_000, 'd': 86_400_000}
        return int(interval[:-1]) * units[interval[-1]]

    def _to_dataframe(self, raw_data: list) -> pd.DataFrame:
        """Преобразует сырые данные в DataFrame."""
        df = pd.DataFrame(raw_data, columns=self.COLUMNS)
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        df[self.NUMERIC_COLS] = df[self.NUMERIC_COLS].astype(float)
        df = df.set_index('open_time')
        df = df.drop(columns=['close_time', 'taker_buy_quote', 'ignore'])
        return df

    def save(self, df: pd.DataFrame, filename: str = None):
        """Сохраняет в parquet."""
        if filename is None:
            filename = f'{self.symbol}_{self.interval}_raw.parquet'
        path = RAW_DIR / filename
        df.to_parquet(path)
        print(f'[OK] Сохранено: {path} ({len(df):,} строк)')

def check_data_integrity(df: pd.DataFrame, interval: str) -> dict:
    """Проверяет целостность временного ряда."""
    expected_freq = {'1m': '1min', '5m': '5min', '15m': '15min', '1h': '1h'}[interval]
    expected_index = pd.date_range(df.index.min(), df.index.max(), freq=expected_freq)
    missing = expected_index.difference(df.index)

    report = {
        'total_rows': len(df),
        'expected_rows': len(expected_index),
        'missing_rows': len(missing),
        'missing_pct': len(missing) / len(expected_index) * 100,
        'nan_counts': df.isna().sum().to_dict(),
        'date_range': (df.index.min(), df.index.max())
    }
    return report