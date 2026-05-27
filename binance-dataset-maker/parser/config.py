"""Конфигурация проекта."""
from pathlib import Path

# === Пути ===
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / 'parser.data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'

for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# === Параметры данных ===
SYMBOL = 'BTCUSDT'
INTERVAL = '5m'                # таймфрейм: 1m, 5m, 15m, 1h
START_DATE = '2022-05-15'
END_DATE = '2026-05-15'

# === Параметры target (Triple-Barrier) ===
TAKE_PROFIT = 0.004            # +0.4%
STOP_LOSS = 0.004              # -0.4%
HORIZON = 12                   # 12 свечей = 1 час на 5m

# === Binance API ===
BINANCE_BASE_URL = 'https://api.binance.com'
KLINES_ENDPOINT = '/api/v3/klines'
MAX_LIMIT = 1000               # максимум свечей за запрос
REQUEST_DELAY = 0.1            # задержка между запросами (сек)

# === Train/Val/Test split ===
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# TEST = остаток