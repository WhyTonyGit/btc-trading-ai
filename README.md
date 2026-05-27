# BTC Trading AI

Исследовательский проект по предсказанию направления движения цены **BTC/USDT** на таймфрейме 5 минут с помощью методов машинного обучения.

---

## Содержание

- [Обзор](#обзор)
- [Архитектура пайплайна](#архитектура-пайплайна)
- [Структура репозитория](#структура-репозитория)
- [Данные](#данные)
- [Разведочный анализ (EDA)](#разведочный-анализ-eda)
- [Обучение моделей](#обучение-моделей)
- [Подбор гиперпараметров](#подбор-гиперпараметров)
- [Бэктест стратегии](#бэктест-стратегии)
- [Быстрый старт](#быстрый-старт)
- [Выводы](#выводы)

---

## Обзор

Проект проходит полный путь от сырых рыночных данных до бэктеста торговой стратегии:

1. **Сбор данных** — загрузка свечей BTC/USDT с Binance API (5m, 4 года)
2. **Feature Engineering** — 71 технический индикатор
3. **Разметка** — метод Triple-Barrier (TP/SL ±0.4%, горизонт 1 час)
4. **EDA** — визуальный анализ данных и корреляций
5. **Unsupervised ML** — кластеризация (K-Means), снижение размерности (PCA, UMAP), обнаружение аномалий (Isolation Forest)
6. **Supervised ML** — 7 классификаторов, отбор лучшего
7. **Tuning** — оптимизация гиперпараметров через Optuna (TPE)
8. **Backtest** — симуляция торговли с комиссиями Binance

---

## Архитектура пайплайна

```
Binance API
    │
    ▼
┌─────────────────────────────────────────────────────┐
│              binance-dataset-maker                  │
│                                                     │
│  data_loader.py  →  feature_engineering.py          │
│       │                    │                        │
│       │              71 признак:                    │
│       │              RSI, MACD, BB, ATR,            │
│       │              Stochastic, EMA, Volume...     │
│       ▼                    │                        │
│  BTCUSDT_5m_raw.parquet    ▼                        │
│                   target_builder.py                 │
│                   (Triple-Barrier Label)            │
│                            │                        │
│                   dataset_builder.py                │
│                   (split 70/15/15 + scale)          │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│             Machine learning/                       │
│                                                     │
│  05-unsupervised.ipynb  (K-Means, PCA, UMAP, IF)   │
│       │                                             │
│  06-supervised.ipynb    (7 классификаторов)         │
│       │                                             │
│  07-tuning.ipynb        (Optuna TPE, 3 модели)      │
│       │                                             │
│  08-backtest.ipynb      (симуляция + анализ)        │
└─────────────────────────────────────────────────────┘
```

---

## Структура репозитория

```
btc-trading-ai/
│
├── binance-dataset-maker/
│   ├── parser/
│   │   ├── config.py              # параметры проекта
│   │   ├── main.py                # точка входа (запуск пайплайна)
│   │   ├── data_loader.py         # загрузка свечей с Binance
│   │   ├── feature_engineering.py # генерация 71 признака
│   │   ├── target_builder.py      # Triple-Barrier разметка
│   │   ├── dataset_builder.py     # split + нормализация
│   │   └── data/
│   │       ├── raw/               # сырые свечи (.parquet)
│   │       └── processed/         # train/val/test splits
│   │
│   └── analyze/
│       ├── analize_dataset.py     # EDA скрипт (8 графиков)
│       └── reports/               # результаты EDA
│
└── Machine learning/
    ├── 05-unsupervised.ipynb      # K-Means, PCA, UMAP, Isolation Forest
    ├── 06-supervised.ipynb        # обучение 7 классификаторов
    ├── 07-tuning.ipynb            # Optuna гиперпараметры
    ├── 08-backtest.ipynb          # бэктест торговой стратегии
    ├── models/                    # обученные модели (.pkl)
    ├── models_tuned/              # дообученные модели (.pkl)
    ├── data/                      # промежуточные данные
    └── Analyze result/            # все графики и отчёты
```

---

## Данные

| Параметр        | Значение                            |
|-----------------|-------------------------------------|
| Символ          | BTC/USDT (Binance Futures)          |
| Таймфрейм       | 5 минут                             |
| Период          | 2022-05-15 → 2026-05-15 (4 года)   |
| Train           | 294 379 свечей (до 2025-03-02)      |
| Validation      | 63 081 свечей (до 2025-10-07)       |
| Test            | 63 082 свечей (до 2026-05-14)       |
| Признаков       | **71** технический индикатор        |
| Target          | Triple-Barrier (TP=0.4%, SL=0.4%, горизонт=12 свечей) |

**Баланс классов:**
- Train: class 0 = 49.7% / class 1 = 50.3%
- Val: class 0 = 49.8% / class 1 = 50.2%
- Test: class 0 = 50.6% / class 1 = 49.4%

---

## Разведочный анализ (EDA)

<table>
<tr>
<td width="50%">

### История цены BTC
![История цены](binance-dataset-maker/analyze/reports/01_price_history.png)

</td>
<td width="50%">

### Распределение доходностей
![Доходности](binance-dataset-maker/analyze/reports/02_returns_distribution.png)

</td>
</tr>
<tr>
<td width="50%">

### Корреляционная матрица
![Корреляция](binance-dataset-maker/analyze/reports/04_correlation_matrix.png)

</td>
<td width="50%">

### Баланс классов
![Баланс классов](binance-dataset-maker/analyze/reports/06_target_balance.png)

</td>
</tr>
<tr>
<td width="50%">

### Корреляция признаков с target
![Корреляция с target](binance-dataset-maker/analyze/reports/05_target_correlations.png)

</td>
<td width="50%">

### Временные паттерны
![Временные паттерны](binance-dataset-maker/analyze/reports/08_time_patterns.png)

</td>
</tr>
</table>

> **Топ признаков по корреляции с целевой переменной:**
> `bb_position` (r=−0.039), `rsi_14` (r=−0.038), `rsi_7` (r=−0.037), `dmn` (r=+0.033), `stoch_k` (r=−0.033)
>
> Все корреляции <0.04 — рынок близок к случайному блужданию.

---

## Обучение моделей

### Unsupervised Learning

**K-Means кластеризация** выявила 4 режима рынка:

<table>
<tr>
<td width="50%">

![K-Means PCA](Machine%20learning/Analyze%20result/kmeans_clusters_pca.png)

</td>
<td width="50%">

![Кластеры на цене](Machine%20learning/Analyze%20result/clusters_on_price.png)

</td>
</tr>
<tr>
<td width="50%">

**PCA — объяснённая дисперсия**

![PCA variance](Machine%20learning/Analyze%20result/pca_explained_variance.png)

</td>
<td width="50%">

**UMAP — проекция признаков**

![UMAP](Machine%20learning/Analyze%20result/umap_projection.png)

</td>
</tr>
</table>

**Isolation Forest** обнаружил аномальные свечи (экстремальный объём, выбросы volatility):

![Аномалии](Machine%20learning/Analyze%20result/anomalies_iso_forest.png)

---

### Supervised Learning

Обучено **7 классификаторов** с одинаковыми признаками:

| Модель               | Accuracy | F1     | ROC-AUC | Время обучения |
|----------------------|----------|--------|---------|----------------|
| **Random Forest** ⭐  | 0.5142   | 0.5264 | **0.5225** | 732 сек     |
| LightGBM             | 0.5157   | 0.4457 | 0.5221  | —              |
| Logistic Regression  | 0.5156   | 0.4977 | 0.5205  | —              |
| Gradient Boosting    | 0.5118   | 0.5159 | 0.5165  | —              |
| XGBoost              | 0.5106   | 0.5233 | 0.5162  | —              |
| MLP                  | 0.5062   | 0.5096 | 0.5073  | —              |
| KNN                  | 0.5062   | 0.4773 | 0.5072  | —              |
| *Baseline (majority)*| 0.5058   | —      | 0.5000  | —              |

<table>
<tr>
<td width="50%">

![Сравнение моделей](Machine%20learning/Analyze%20result/plots_supervised/models_comparison.png)

</td>
<td width="50%">

![ROC-кривые](Machine%20learning/Analyze%20result/plots_supervised/roc_curves.png)

</td>
</tr>
<tr>
<td width="50%">

![Важность признаков](Machine%20learning/Analyze%20result/plots_supervised/feature_importance.png)

</td>
<td width="50%">

![Confusion matrices](Machine%20learning/Analyze%20result/plots_supervised/confusion_matrices.png)

</td>
</tr>
</table>

---

## Подбор гиперпараметров

Использован **Optuna (TPE)** — Tree-structured Parzen Estimator.

| Модель        | Default ROC-AUC | Tuned ROC-AUC | Δ          |
|---------------|-----------------|---------------|------------|
| LightGBM      | 0.5221          | 0.5193        | −0.28 п.п. |
| XGBoost       | 0.5162          | 0.5176        | +0.14 п.п. |
| **Random Forest** | 0.5225      | 0.5199        | −0.26 п.п. |

<table>
<tr>
<td width="50%">

![История оптимизации](Machine%20learning/Analyze%20result/plots_tuning/optuna_optimization_history.png)

</td>
<td width="50%">

![Важность параметров](Machine%20learning/Analyze%20result/plots_tuning/optuna_param_importance.png)

</td>
</tr>
<tr>
<td width="50%">

![Анализ порогов](Machine%20learning/Analyze%20result/plots_tuning/threshold_analysis.png)

</td>
<td width="50%">

![Сравнение tuning](Machine%20learning/Analyze%20result/plots_tuning/tuning_comparison.png)

</td>
</tr>
</table>

> Тюнинг практически не улучшил результат — модели уже близки к потолку предсказуемости.

---

## Бэктест стратегии

**Модель:** `random_forest_tuned` (ROC-AUC = 0.5199)
**Период:** 2025-10-07 → 2026-05-14 (219 дней)
**Начальный капитал:** $10 000

### Параметры базовой стратегии

| Параметр         | Значение                      |
|------------------|-------------------------------|
| Порог входа      | 0.55 (вероятность роста)      |
| Удержание        | 12 свечей (1 час)             |
| Комиссия         | 0.1% за сторону (Binance taker) |

### Результаты

| Метрика              | Значение       |
|----------------------|----------------|
| Итоговый капитал     | $124.97        |
| Total Return         | **−98.75%**    |
| Annualized Return    | −99.93%        |
| Buy & Hold Return    | −33.39%        |
| Alpha vs B&H         | −65.37%        |
| Количество сделок    | 2 108          |
| Win Rate             | 27.0%          |
| Avg Return/Trade     | −0.2064%       |
| Sharpe Ratio         | −32.13         |
| Max Drawdown         | −98.75%        |
| Profit Factor        | 0.28           |

<table>
<tr>
<td width="50%">

![Финальная стратегия](Machine%20learning/Analyze%20result/plots_backtest/FINAL_STRATEGY.png)

</td>
<td width="50%">

![Симуляция торговли](Machine%20learning/Analyze%20result/plots_backtest/TRADING_SIMULATION.png)

</td>
</tr>
<tr>
<td width="50%">

![Equity & Drawdown](Machine%20learning/Analyze%20result/plots_backtest/equity_drawdown.png)

</td>
<td width="50%">

![Анализ сделок](Machine%20learning/Analyze%20result/plots_backtest/trades_analysis.png)

</td>
</tr>
<tr>
<td width="50%">

![Sweep по порогу](Machine%20learning/Analyze%20result/plots_backtest/threshold_sweep.png)

</td>
<td width="50%">

![Sweep по периоду удержания](Machine%20learning/Analyze%20result/plots_backtest/holding_period_sweep.png)

</td>
</tr>
</table>

**Оптимальный порог** (минимизация убытков): threshold = 0.66 → Return = −5.91%, 18 сделок, Win Rate 16.7%.

---

## Быстрый старт

### Требования

```bash
pip install pandas numpy scikit-learn lightgbm xgboost optuna pandas_ta pyarrow umap-learn joblib matplotlib seaborn
```

### 1. Сбор и подготовка данных

```bash
cd binance-dataset-maker/parser
python main.py
```

Скрипт последовательно:
- Загружает свечи BTC/USDT 5m с Binance (2022–2026)
- Генерирует 71 технический признак
- Размечает целевую переменную методом Triple-Barrier
- Разделяет на train/val/test (70/15/15)
- Сохраняет нормализованные и сырые версии в `data/processed/`

### 2. EDA

```bash
cd binance-dataset-maker/analyze
python analize_dataset.py
```

Генерирует 8 графиков в `reports/`.

### 3. Обучение моделей

Открыть ноутбуки в порядке нумерации:

```
Machine learning/05-unsupervised.ipynb
Machine learning/06-supervised.ipynb
Machine learning/07-tuning.ipynb
Machine learning/08-backtest.ipynb
```

### Конфигурация

Все параметры в [`binance-dataset-maker/parser/config.py`](binance-dataset-maker/parser/config.py):

```python
SYMBOL      = 'BTCUSDT'
INTERVAL    = '5m'
TAKE_PROFIT = 0.004    # +0.4%
STOP_LOSS   = 0.004    # -0.4%
HORIZON     = 12       # свечей (= 1 час)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
```

---

## Выводы

### Что получилось

- Построен полный ML-пайплайн: от API до симуляции торговли
- 71 признак, корректное временно́е разбиение без data leakage
- Лучший ROC-AUC: **0.5225** (Random Forest) — превышение над случайным на 2.25 п.п.
- Optuna работает — но уперлись в потолок предсказуемости

### Честные выводы

> ROC-AUC ~0.52 — это статистически значимый, но практически бесполезный сигнал. Комиссия 0.1% × 2 сделки = 0.2% за раунд полностью убивает слабый edge модели при высокой частоте торговли.

**Что стоит попробовать дальше:**
- Снизить частоту сделок (порог 0.65+, holding 3–6 часов)
- Перейти на старший таймфрейм (15m, 1h)
- Добавить on-chain метрики, sentiment, order book features
- Попробовать LSTM/Transformer для захвата временны́х зависимостей
- Использовать maker-комиссии (лимитные ордера, 0.02%)

---

*Проект создан в исследовательских целях. Не является финансовым советом.*
