"""Главный скрипт сборки датасета."""
import pandas as pd

from config import (SYMBOL, INTERVAL, START_DATE, END_DATE,
                    TAKE_PROFIT, STOP_LOSS, HORIZON, RAW_DIR)
from data_loader import BinanceLoader, check_data_integrity
from feature_engineering import FeatureBuilder
from target_builder import triple_barrier_label
from dataset_builder import (clean_dataset, time_based_split,
                             get_feature_columns, scale_features,
                             save_dataset, print_dataset_stats)


def main():
    # === Шаг 1. Загрузка сырых данных ===
    print('=' * 60)
    print('ШАГ 1. Загрузка данных с Binance')
    print('=' * 60)

    raw_path = RAW_DIR / f'{SYMBOL}_{INTERVAL}_raw.parquet'

    if raw_path.exists():
        print(f'Найден кэш: {raw_path}')
        df_raw = pd.read_parquet(raw_path)
    else:
        loader = BinanceLoader(SYMBOL, INTERVAL)
        df_raw = loader.load(START_DATE, END_DATE)
        loader.save(df_raw)

    # === Шаг 2. Проверка целостности ===
    print('\n' + '=' * 60)
    print('ШАГ 2. Проверка целостности данных')
    print('=' * 60)

    report = check_data_integrity(df_raw, INTERVAL)
    for k, v in report.items():
        print(f'  {k}: {v}')

    # === Шаг 3. Feature Engineering ===
    print('\n' + '=' * 60)
    print('ШАГ 3. Генерация признаков')
    print('=' * 60)

    builder = FeatureBuilder(df_raw)
    df_feat = builder.build_all()
    print(f'Создано признаков: {df_feat.shape[1]}')
    print(f'Колонки: {list(df_feat.columns)}')

    # === Шаг 4. Целевая переменная ===
    print('\n' + '=' * 60)
    print('ШАГ 4. Triple-Barrier разметка')
    print('=' * 60)

    df_labeled = triple_barrier_label(
        df_feat, tp=TAKE_PROFIT, sl=STOP_LOSS, horizon=HORIZON
    )

    # === Шаг 5. Очистка ===
    print('\n' + '=' * 60)
    print('ШАГ 5. Очистка данных')
    print('=' * 60)

    df_clean = clean_dataset(df_labeled)
    print(f'После очистки: {df_clean.shape}')

    # === Шаг 6. Разделение train/val/test ===
    print('\n' + '=' * 60)
    print('ШАГ 6. Хронологическое разделение')
    print('=' * 60)

    train, val, test = time_based_split(df_clean)

    # === Шаг 7. Нормализация ===
    print('\n' + '=' * 60)
    print('ШАГ 7. Нормализация признаков')
    print('=' * 60)

    feature_cols = get_feature_columns(df_clean)
    train_s, val_s, test_s, scaler = scale_features(train, val, test, feature_cols)

    # === Шаг 8. Сохранение ===
    print('\n' + '=' * 60)
    print('ШАГ 8. Сохранение датасета')
    print('=' * 60)

    # Сохраняем как нормализованные, так и сырые версии
    save_dataset(train, val, test, scaler, feature_cols, prefix='btc_raw')
    save_dataset(train_s, val_s, test_s, scaler, feature_cols, prefix='btc_scaled')

    print_dataset_stats(train, val, test)

    print('\n✅ Датасет готов!')


if __name__ == '__main__':
    main()