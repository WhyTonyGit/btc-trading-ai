"""Финальная сборка датасета: очистка, разделение, сохранение."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

from config import (PROCESSED_DIR, TRAIN_RATIO, VAL_RATIO)


def clean_dataset(df: pd.DataFrame, drop_target_na: bool = True) -> pd.DataFrame:
    """Очищает датасет от NaN и бесконечных значений."""
    # Заменяем inf на NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # Удаляем строки где target NaN (последние horizon строк)
    if drop_target_na and 'target' in df.columns:
        df = df.dropna(subset=['target'])

    # Удаляем первые N строк, где много NaN из-за rolling/ema
    initial_nan_rows = df.isna().any(axis=1).cumsum()
    first_clean_row = (initial_nan_rows == initial_nan_rows.iloc[200]).idxmax()
    df = df.loc[first_clean_row:]

    # Оставшиеся NaN заполняем forward-fill, потом удаляем
    df = df.ffill().dropna()

    return df


def time_based_split(df: pd.DataFrame,
                     train_ratio: float = TRAIN_RATIO,
                     val_ratio: float = VAL_RATIO) -> tuple:
    """Хронологическое разделение на train/val/test."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    print(f'Train: {train.index.min()} → {train.index.max()} ({len(train):,} строк)')
    print(f'Val:   {val.index.min()} → {val.index.max()} ({len(val):,} строк)')
    print(f'Test:  {test.index.min()} → {test.index.max()} ({len(test):,} строк)')

    return train, val, test


def get_feature_columns(df: pd.DataFrame,
                        exclude: tuple = ('target', 'target_return', 'hit_time',
                                          'open', 'high', 'low', 'close')) -> list:
    """Возвращает список колонок-признаков."""
    return [c for c in df.columns if c not in exclude]


def scale_features(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                   feature_cols: list) -> tuple:
    """Нормализует признаки (fit только на train!)."""
    scaler = StandardScaler()

    train_scaled = train.copy()
    val_scaled = val.copy()
    test_scaled = test.copy()

    train_scaled[feature_cols] = scaler.fit_transform(train[feature_cols])
    val_scaled[feature_cols] = scaler.transform(val[feature_cols])
    test_scaled[feature_cols] = scaler.transform(test[feature_cols])

    return train_scaled, val_scaled, test_scaled, scaler


def save_dataset(train, val, test, scaler, feature_cols, prefix='btc'):
    """Сохраняет все артефакты."""
    train.to_parquet(PROCESSED_DIR / f'{prefix}_train.parquet')
    val.to_parquet(PROCESSED_DIR / f'{prefix}_val.parquet')
    test.to_parquet(PROCESSED_DIR / f'{prefix}_test.parquet')

    joblib.dump(scaler, PROCESSED_DIR / f'{prefix}_scaler.pkl')

    with open(PROCESSED_DIR / f'{prefix}_features.txt', 'w') as f:
        f.write('\n'.join(feature_cols))

    print(f'\n[OK] Все файлы сохранены в {PROCESSED_DIR}')


def print_dataset_stats(train, val, test):
    """Выводит статистику по датасету."""
    print('\n=== Статистика датасета ===')
    print(f'Всего признаков: {train.shape[1] - 3}')  # минус target, target_return, hit_time

    if 'target' in train.columns:
        print('\nБаланс классов:')
        for name, df in [('Train', train), ('Val', val), ('Test', test)]:
            vc = df['target'].value_counts(normalize=True).sort_index()
            print(f'  {name}: {dict(vc.round(3))}')