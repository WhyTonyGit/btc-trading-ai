"""Создание target через Triple-Barrier Method."""
import numpy as np
import pandas as pd
from tqdm import tqdm


def triple_barrier_label(
        df: pd.DataFrame,
        tp: float = 0.004,
        sl: float = 0.004,
        horizon: int = 12,
        use_atr: bool = False,
        atr_mult: float = 2.0
) -> pd.DataFrame:
    """
    Размечает данные методом Triple-Barrier (López de Prado).

    Args:
        df: DataFrame с колонками close, high, low (и atr_14 если use_atr=True)
        tp: take-profit (доля, 0.004 = 0.4%)
        sl: stop-loss (доля)
        horizon: максимальное число свечей удержания позиции
        use_atr: использовать ATR для динамических барьеров
        atr_mult: множитель ATR

    Returns:
        DataFrame с колонками target, target_return, hit_time
    """
    closes = df['close'].values
    highs = df['high'].values
    lows = df['low'].values

    if use_atr:
        if 'atr_14' not in df.columns:
            raise ValueError('Нужна колонка atr_14')
        atr = df['atr_14'].values

    n = len(df)
    labels = np.full(n, np.nan)
    returns = np.full(n, np.nan)
    hit_times = np.full(n, np.nan)

    for i in tqdm(range(n - horizon), desc='Triple-Barrier'):
        entry = closes[i]

        if use_atr:
            upper = entry + atr_mult * atr[i]
            lower = entry - atr_mult * atr[i]
        else:
            upper = entry * (1 + tp)
            lower = entry * (1 - sl)

        hit = False
        for j in range(1, horizon + 1):
            # Take-profit достигнут
            if highs[i + j] >= upper:
                labels[i] = 1
                returns[i] = (upper - entry) / entry
                hit_times[i] = j
                hit = True
                break
            # Stop-loss достигнут
            if lows[i + j] <= lower:
                labels[i] = 0
                returns[i] = (lower - entry) / entry
                hit_times[i] = j
                hit = True
                break

        # Time barrier — считаем по знаку движения
        if not hit:
            final_return = (closes[i + horizon] - entry) / entry
            labels[i] = 1 if final_return > 0 else 0
            returns[i] = final_return
            hit_times[i] = horizon

    result = df.copy()
    result['target'] = labels
    result['target_return'] = returns
    result['hit_time'] = hit_times
    return result


def classification_target(df: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    """Простой target: вырастет/упадёт цена через horizon свечей."""
    df = df.copy()
    future_return = df['close'].shift(-horizon) / df['close'] - 1
    df['target'] = (future_return > 0).astype(int)
    df['target_return'] = future_return
    return df


def regression_target(df: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    """Target для регрессии — будущая доходность."""
    df = df.copy()
    df['target'] = df['close'].shift(-horizon) / df['close'] - 1
    return df