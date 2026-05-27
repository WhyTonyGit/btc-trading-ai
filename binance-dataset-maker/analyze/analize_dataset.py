"""Описательный анализ датасета."""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

warnings.filterwarnings('ignore')

# === Настройки ===
DATA_DIR = Path(__file__).parent.parent / 'parser' / 'data' / 'processed'
REPORTS_DIR = Path(__file__).parent.parent / 'analyze' / 'reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Стиль графиков
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 10


def load_data():
    """Загружает обработанные данные."""
    train = pd.read_parquet(DATA_DIR / 'btc_raw_train.parquet')
    val = pd.read_parquet(DATA_DIR / 'btc_raw_val.parquet')
    test = pd.read_parquet(DATA_DIR / 'btc_raw_test.parquet')

    with open(DATA_DIR / 'btc_raw_features.txt') as f:
        features = f.read().splitlines()

    print(f'Train: {train.shape}')
    print(f'Val:   {val.shape}')
    print(f'Test:  {test.shape}')
    print(f'Признаков: {len(features)}')

    return train, val, test, features


def plot_price_history(df, save=True):
    """График цены BTC за весь период с разметкой train/val/test."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)

    axes[0].plot(df.index, df['close'], color='black', linewidth=0.5)
    axes[0].set_title('Цена BTC/USDT за весь период', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Цена, USDT')
    axes[0].grid(alpha=0.3)

    axes[1].plot(df.index, df['volume'], color='steelblue', linewidth=0.3)
    axes[1].set_title('Объём торгов')
    axes[1].set_ylabel('Volume (BTC)')
    axes[1].set_xlabel('Дата')
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if save:
        plt.savefig(REPORTS_DIR / '01_price_history.png', bbox_inches='tight')
    plt.show()


def plot_returns_distribution(df, save=True):
    """Распределение доходностей + проверка нормальности."""
    returns = df['return_1'].dropna()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Гистограмма
    axes[0].hist(returns, bins=200, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0].axvline(returns.mean(), color='red', linestyle='--', label=f'Mean: {returns.mean():.5f}')
    axes[0].axvline(returns.median(), color='green', linestyle='--', label=f'Median: {returns.median():.5f}')
    axes[0].set_title('Распределение лог-доходностей (5m)')
    axes[0].set_xlabel('Return')
    axes[0].set_ylabel('Частота')
    axes[0].legend()
    axes[0].set_xlim(returns.quantile(0.001), returns.quantile(0.999))

    # 2. QQ-plot — проверка нормальности
    stats.probplot(returns, dist='norm', plot=axes[1])
    axes[1].set_title('QQ-plot vs нормальное распределение')
    axes[1].grid(alpha=0.3)

    # 3. Boxplot
    axes[2].boxplot(returns, vert=True, showfliers=True)
    axes[2].set_title('Boxplot доходностей')
    axes[2].set_ylabel('Return')

    plt.tight_layout()
    if save:
        plt.savefig(REPORTS_DIR / '02_returns_distribution.png', bbox_inches='tight')
    plt.show()

    # Статистики
    print('\n=== Статистики доходностей ===')
    print(f'Mean:     {returns.mean():.6f}')
    print(f'Median:   {returns.median():.6f}')
    print(f'Std:      {returns.std():.6f}')
    print(f'Skewness: {returns.skew():.4f}  (>0 = правый хвост, <0 = левый хвост)')
    print(f'Kurtosis: {returns.kurtosis():.4f} (>0 = толстые хвосты)')

    # Тест Шапиро-Уилка (на сэмпле, иначе долго)
    sample = returns.sample(min(5000, len(returns)), random_state=42)
    stat, p = stats.shapiro(sample)
    print(f'\nShapiro-Wilk test: stat={stat:.4f}, p-value={p:.6f}')
    print(f'Гипотеза о нормальности: {"ОТВЕРГАЕТСЯ" if p < 0.05 else "не отвергается"}')


def plot_feature_distributions(df, features_to_plot, save=True):
    """Гистограммы для отдельных признаков."""
    n = len(features_to_plot)
    rows = (n + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(20, rows * 4))
    axes = axes.flatten()

    for i, feat in enumerate(features_to_plot):
        if feat not in df.columns:
            continue
        data = df[feat].dropna()
        axes[i].hist(data, bins=80, color='steelblue', edgecolor='black', alpha=0.7)
        axes[i].set_title(f'{feat}\n(mean={data.mean():.3f}, std={data.std():.3f})', fontsize=10)
        axes[i].grid(alpha=0.3)

    # Скрыть пустые
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    if save:
        plt.savefig(REPORTS_DIR / '03_feature_distributions.png', bbox_inches='tight')
    plt.show()


def plot_correlation_matrix(df, features, save=True):
    """Корреляционная матрица признаков."""
    corr = df[features].corr()

    fig, ax = plt.subplots(figsize=(20, 16))
    mask = np.triu(np.ones_like(corr, dtype=bool))

    sns.heatmap(
        corr, mask=mask, cmap='coolwarm', center=0,
        vmin=-1, vmax=1, square=True,
        cbar_kws={'shrink': 0.5}, ax=ax
    )
    ax.set_title('Корреляционная матрица признаков', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(REPORTS_DIR / '04_correlation_matrix.png', bbox_inches='tight')
    plt.show()

    # Найти сильно скоррелированные пары
    print('\n=== Сильно скоррелированные пары (|r| > 0.95) ===')
    high_corr = []
    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            if abs(corr.iloc[i, j]) > 0.95:
                high_corr.append((corr.columns[i], corr.columns[j], corr.iloc[i, j]))

    if high_corr:
        for f1, f2, c in sorted(high_corr, key=lambda x: -abs(x[2])):
            print(f'  {f1:30s} <-> {f2:30s} | r = {c:+.3f}')
    else:
        print('  Не найдено')

    return corr


def plot_target_correlations(df, features, save=True):
    """Корреляция признаков с target."""
    corr_with_target = df[features + ['target']].corr()['target'].drop('target')
    corr_with_target = corr_with_target.sort_values(key=abs, ascending=False)

    top_30 = corr_with_target.head(30)

    fig, ax = plt.subplots(figsize=(10, 12))
    colors = ['steelblue' if v > 0 else 'crimson' for v in top_30.values]
    ax.barh(range(len(top_30)), top_30.values, color=colors, alpha=0.8)
    ax.set_yticks(range(len(top_30)))
    ax.set_yticklabels(top_30.index)
    ax.invert_yaxis()
    ax.set_xlabel('Корреляция с target')
    ax.set_title('Топ-30 признаков по корреляции с целевой переменной', fontsize=13, fontweight='bold')
    ax.axvline(0, color='black', linewidth=0.5)
    ax.grid(alpha=0.3, axis='x')

    plt.tight_layout()
    if save:
        plt.savefig(REPORTS_DIR / '05_target_correlations.png', bbox_inches='tight')
    plt.show()

    print('\n=== Топ-15 признаков по |корреляции| с target ===')
    for feat, c in corr_with_target.head(15).items():
        print(f'  {feat:30s} | r = {c:+.4f}')


def plot_target_balance(train, val, test, save=True):
    """Баланс классов в train/val/test."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, df, name in zip(axes, [train, val, test], ['Train', 'Val', 'Test']):
        counts = df['target'].value_counts().sort_index()
        ax.bar(['Class 0 (down)', 'Class 1 (up)'], counts.values,
               color=['crimson', 'steelblue'], alpha=0.7, edgecolor='black')
        ax.set_title(f'{name}\n({len(df):,} строк)')
        ax.set_ylabel('Количество')
        for i, v in enumerate(counts.values):
            pct = v / counts.sum() * 100
            ax.text(i, v, f'{v:,}\n({pct:.1f}%)', ha='center', va='bottom', fontweight='bold')

    plt.suptitle('Баланс классов', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(REPORTS_DIR / '06_target_balance.png', bbox_inches='tight')
    plt.show()


def detect_anomalies(df, save=True):
    """Поиск аномалий по z-score."""
    returns = df['return_1'].dropna()
    z_scores = np.abs(stats.zscore(returns))

    anomalies = df.loc[returns.index[z_scores > 5]]

    print(f'\n=== Аномалии (|z-score| > 5) ===')
    print(f'Найдено: {len(anomalies)} ({len(anomalies) / len(df) * 100:.3f}%)')

    if len(anomalies) > 0:
        print('\nТоп-10 аномальных свечей:')
        top = anomalies.assign(z=z_scores[z_scores > 5]).sort_values('z', ascending=False).head(10)
        for ts, row in top.iterrows():
            ret = np.log(row['close'] / row['open'])
            print(f'  {ts} | return={ret:+.4f} | close={row["close"]:.2f}')

    # Визуализация
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(df.index, df['close'], color='black', linewidth=0.5, alpha=0.7)
    if len(anomalies) > 0:
        ax.scatter(anomalies.index, anomalies['close'],
                   color='red', s=50, marker='o', label=f'Аномалии ({len(anomalies)})', zorder=5)
    ax.set_title('Цена BTC и аномальные движения', fontsize=13, fontweight='bold')
    ax.set_ylabel('Цена USDT')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save:
        plt.savefig(REPORTS_DIR / '07_anomalies.png', bbox_inches='tight')
    plt.show()


def plot_time_patterns(df, save=True):
    """Анализ паттернов по времени."""
    df = df.copy()
    df['hour'] = df.index.hour
    df['dow'] = df.index.dayofweek

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. Средняя волатильность по часам
    vol_by_hour = df.groupby('hour')['volatility_20'].mean()
    axes[0, 0].bar(vol_by_hour.index, vol_by_hour.values, color='steelblue', edgecolor='black')
    axes[0, 0].set_title('Средняя волатильность по часам (UTC)')
    axes[0, 0].set_xlabel('Час')
    axes[0, 0].set_ylabel('Volatility')
    axes[0, 0].grid(alpha=0.3)

    # 2. Средний объём по часам
    vol_traded = df.groupby('hour')['volume'].mean()
    axes[0, 1].bar(vol_traded.index, vol_traded.values, color='darkorange', edgecolor='black')
    axes[0, 1].set_title('Средний объём по часам (UTC)')
    axes[0, 1].set_xlabel('Час')
    axes[0, 1].set_ylabel('Volume (BTC)')
    axes[0, 1].grid(alpha=0.3)

    # 3. P(target=1) по часам
    target_by_hour = df.groupby('hour')['target'].mean()
    axes[1, 0].bar(target_by_hour.index, target_by_hour.values, color='seagreen', edgecolor='black')
    axes[1, 0].axhline(0.5, color='red', linestyle='--', label='Baseline 50%')
    axes[1, 0].set_title('P(target=1) по часам')
    axes[1, 0].set_xlabel('Час')
    axes[1, 0].set_ylabel('Доля класса 1')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # 4. P(target=1) по дням недели
    target_by_dow = df.groupby('dow')['target'].mean()
    dow_names = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
    axes[1, 1].bar(dow_names, target_by_dow.values, color='mediumpurple', edgecolor='black')
    axes[1, 1].axhline(0.5, color='red', linestyle='--', label='Baseline 50%')
    axes[1, 1].set_title('P(target=1) по дням недели')
    axes[1, 1].set_ylabel('Доля класса 1')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    if save:
        plt.savefig(REPORTS_DIR / '08_time_patterns.png', bbox_inches='tight')
    plt.show()


def save_summary_report(train, val, test, features):
    """Текстовый отчёт со всей статистикой."""
    report_path = REPORTS_DIR / 'eda_summary.txt'

    with open(report_path, 'w') as f:
        f.write('=' * 70 + '\n')
        f.write('РЕЗЮМЕ EDA ОТЧЁТА — BTC/USDT 5m\n')
        f.write('=' * 70 + '\n\n')

        f.write('--- РАЗМЕРЫ ВЫБОРОК ---\n')
        f.write(f'Train: {len(train):,} строк ({train.index.min()} → {train.index.max()})\n')
        f.write(f'Val:   {len(val):,} строк ({val.index.min()} → {val.index.max()})\n')
        f.write(f'Test:  {len(test):,} строк ({test.index.min()} → {test.index.max()})\n')
        f.write(f'Признаков: {len(features)}\n\n')

        f.write('--- БАЛАНС КЛАССОВ ---\n')
        for name, df in [('Train', train), ('Val', val), ('Test', test)]:
            vc = df['target'].value_counts(normalize=True).sort_index()
            f.write(f'{name}: class 0 = {vc[0]:.3f}, class 1 = {vc[1]:.3f}\n')
        f.write('\n')

        f.write('--- СТАТИСТИКИ ДОХОДНОСТЕЙ (return_1) ---\n')
        returns = train['return_1'].dropna()
        f.write(f'Mean:     {returns.mean():.6f}\n')
        f.write(f'Std:      {returns.std():.6f}\n')
        f.write(f'Skewness: {returns.skew():.4f}\n')
        f.write(f'Kurtosis: {returns.kurtosis():.4f}\n')
        f.write(f'Min:      {returns.min():.6f}\n')
        f.write(f'Max:      {returns.max():.6f}\n\n')

        f.write('--- ТОП-15 ПРИЗНАКОВ ПО КОРРЕЛЯЦИИ С TARGET ---\n')
        corr_target = train[features + ['target']].corr()['target'].drop('target')
        corr_target = corr_target.sort_values(key=abs, ascending=False)
        for feat, c in corr_target.head(15).items():
            f.write(f'  {feat:30s} | r = {c:+.4f}\n')

    print(f'\n📄 Отчёт сохранён: {report_path}')


def main():
    print('=' * 70)
    print('ОПИСАТЕЛЬНЫЙ АНАЛИЗ ДАТАСЕТА')
    print('=' * 70 + '\n')

    train, val, test, features = load_data()

    # Объединим для общих графиков (только train+val чтобы не глянуть на test)
    df_all = pd.concat([train, val, test])

    print('\n[1/8] График цены и объёма...')
    plot_price_history(df_all)

    print('\n[2/8] Распределение доходностей...')
    plot_returns_distribution(train)

    print('\n[3/8] Распределения ключевых признаков...')
    key_features = ['rsi_14', 'macd', 'macd_hist', 'stoch_k', 'bb_position',
                    'bb_width', 'volatility_20', 'atr_pct', 'adx',
                    'volume_ratio', 'taker_buy_ratio', 'return_1']
    plot_feature_distributions(train, key_features)

    print('\n[4/8] Корреляционная матрица...')
    # Берём подмножество для читаемости
    corr_features = [f for f in features if not f.endswith('_lag_1')
                     and not f.endswith('_lag_2')
                     and not f.endswith('_lag_3')
                     and not f.endswith('_lag_5')]
    plot_correlation_matrix(train, corr_features[:40])

    print('\n[5/8] Корреляция с target...')
    plot_target_correlations(train, features)

    print('\n[6/8] Баланс классов...')
    plot_target_balance(train, val, test)

    print('\n[7/8] Поиск аномалий...')
    detect_anomalies(train)

    print('\n[8/8] Временные паттерны...')
    plot_time_patterns(train)

    print('\n=== Сохранение отчёта ===')
    save_summary_report(train, val, test, features)

    print('\n' + '=' * 70)
    print(f'✅ EDA завершён. Все графики в: {REPORTS_DIR}')
    print('=' * 70)


if __name__ == '__main__':
    main()