"""Генерация технических индикаторов и фичей."""
import numpy as np
import pandas as pd
import pandas_ta as ta





class FeatureBuilder:
    """Создаёт признаки для ML-модели."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def add_returns(self, lags=(1, 3, 5, 10, 20)) -> 'FeatureBuilder':
        """Логарифмические доходности на разных лагах."""
        for n in lags:
            self.df[f'return_{n}'] = np.log(self.df['close'] / self.df['close'].shift(n))
        return self

    def add_volatility(self) -> 'FeatureBuilder':
        """Метрики волатильности."""
        if 'return_1' not in self.df.columns:
            self.df['return_1'] = np.log(self.df['close'] / self.df['close'].shift(1))

        self.df['volatility_20'] = self.df['return_1'].rolling(20).std()
        self.df['volatility_60'] = self.df['return_1'].rolling(60).std()
        self.df['atr_14'] = ta.atr(self.df['high'], self.df['low'],
                                    self.df['close'], length=14)
        self.df['atr_pct'] = self.df['atr_14'] / self.df['close']
        return self

    def add_macd(self, fast=12, slow=26, signal=9) -> 'FeatureBuilder':
        """MACD: линия, сигнал, гистограмма."""
        macd = ta.macd(self.df['close'], fast=fast, slow=slow, signal=signal)

        if macd is None or macd.empty:
            return self

        macd_col = [c for c in macd.columns if c.startswith('MACD_')][0]
        signal_col = [c for c in macd.columns if c.startswith('MACDs')][0]
        hist_col = [c for c in macd.columns if c.startswith('MACDh')][0]

        self.df['macd'] = macd[macd_col]
        self.df['macd_signal'] = macd[signal_col]
        self.df['macd_hist'] = macd[hist_col]
        self.df['macd_cross'] = (self.df['macd'] > self.df['macd_signal']).astype(int)
        self.df['macd_hist_change'] = self.df['macd_hist'].diff()
        return self

    def add_stochastic(self, k=14, d=3) -> 'FeatureBuilder':
        """Стохастический осциллятор."""
        stoch = ta.stoch(self.df['high'], self.df['low'], self.df['close'], k=k, d=d)

        if stoch is None or stoch.empty:
            return self

        k_col = [c for c in stoch.columns if c.startswith('STOCHk')][0]
        d_col = [c for c in stoch.columns if c.startswith('STOCHd')][0]

        self.df['stoch_k'] = stoch[k_col]
        self.df['stoch_d'] = stoch[d_col]
        self.df['stoch_overbought'] = (self.df['stoch_k'] > 80).astype(int)
        self.df['stoch_oversold'] = (self.df['stoch_k'] < 20).astype(int)
        self.df['stoch_cross'] = (self.df['stoch_k'] > self.df['stoch_d']).astype(int)
        return self

    def add_rsi(self, periods=(7, 14, 21)) -> 'FeatureBuilder':
        """RSI на нескольких периодах."""
        for p in periods:
            self.df[f'rsi_{p}'] = ta.rsi(self.df['close'], length=p)
        return self

    def add_bollinger(self, length=20, std=2) -> 'FeatureBuilder':
        """Полосы Боллинджера."""
        bb = ta.bbands(self.df['close'], length=length, std=std)

        if bb is None or bb.empty:
            print('[WARN] Bollinger bands не рассчитались')
            return self

        upper_col = [c for c in bb.columns if c.startswith('BBU')][0]
        lower_col = [c for c in bb.columns if c.startswith('BBL')][0]
        middle_col = [c for c in bb.columns if c.startswith('BBM')][0]

        self.df['bb_upper'] = bb[upper_col]
        self.df['bb_lower'] = bb[lower_col]
        self.df['bb_middle'] = bb[middle_col]
        self.df['bb_position'] = (self.df['close'] - bb[lower_col]) / (bb[upper_col] - bb[lower_col])
        self.df['bb_width'] = (bb[upper_col] - bb[lower_col]) / self.df['close']
        return self

    def add_ema(self, periods=(9, 21, 50, 200)) -> 'FeatureBuilder':
        """Экспоненциальные средние и их отношения."""
        for p in periods:
            self.df[f'ema_{p}'] = ta.ema(self.df['close'], length=p)
            self.df[f'close_ema_{p}_ratio'] = self.df['close'] / self.df[f'ema_{p}'] - 1

        # Кросс короткой и длинной
        if 9 in periods and 21 in periods:
            self.df['ema_9_21_cross'] = (self.df['ema_9'] > self.df['ema_21']).astype(int)
        return self

    def add_adx(self, length=14) -> 'FeatureBuilder':
        """Average Directional Index."""
        adx = ta.adx(self.df['high'], self.df['low'], self.df['close'], length=length)

        if adx is None or adx.empty:
            return self

        adx_col = [c for c in adx.columns if c.startswith('ADX_')][0]
        dmp_col = [c for c in adx.columns if c.startswith('DMP')][0]
        dmn_col = [c for c in adx.columns if c.startswith('DMN')][0]

        self.df['adx'] = adx[adx_col]
        self.df['dmp'] = adx[dmp_col]
        self.df['dmn'] = adx[dmn_col]
        return self

    def add_volume_features(self) -> 'FeatureBuilder':
        """Признаки объёма и микроструктуры."""
        self.df['volume_ma_20'] = self.df['volume'].rolling(20).mean()
        self.df['volume_ratio'] = self.df['volume'] / self.df['volume_ma_20']
        self.df['taker_buy_ratio'] = self.df['taker_buy_volume'] / self.df['volume']
        self.df['obv'] = ta.obv(self.df['close'], self.df['volume'])
        self.df['obv_ema'] = ta.ema(self.df['obv'], length=20)
        return self

    def add_price_features(self) -> 'FeatureBuilder':
        """Производные от свечей признаки."""
        self.df['hl_range'] = (self.df['high'] - self.df['low']) / self.df['close']
        self.df['oc_range'] = (self.df['close'] - self.df['open']) / self.df['open']
        self.df['upper_shadow'] = (self.df['high'] - self.df[['open','close']].max(axis=1)) / self.df['close']

    def add_price_features(self) -> 'FeatureBuilder':
        """Производные от свечей признаки."""
        self.df['hl_range'] = (self.df['high'] - self.df['low']) / self.df['close']
        self.df['oc_range'] = (self.df['close'] - self.df['open']) / self.df['open']
        self.df['upper_shadow'] = (self.df['high'] - self.df[['open', 'close']].max(axis=1)) / self.df['close']
        self.df['lower_shadow'] = (self.df[['open', 'close']].min(axis=1) - self.df['low']) / self.df['close']
        return self

    def add_time_features(self) -> 'FeatureBuilder':
        """Циклическое кодирование времени."""
        hour = self.df.index.hour
        dow = self.df.index.dayofweek

        self.df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        self.df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        self.df['dow_sin'] = np.sin(2 * np.pi * dow / 7)
        self.df['dow_cos'] = np.cos(2 * np.pi * dow / 7)

        # Торговые сессии (UTC)
        self.df['asian_session'] = ((hour >= 0) & (hour < 8)).astype(int)
        self.df['european_session'] = ((hour >= 7) & (hour < 16)).astype(int)
        self.df['us_session'] = ((hour >= 13) & (hour < 22)).astype(int)
        return self

    def add_lag_features(self, columns=('return_1', 'volume_ratio', 'macd_hist'),
                         lags=(1, 2, 3, 5)) -> 'FeatureBuilder':
        """Лаговые значения важных признаков."""
        for col in columns:
            if col not in self.df.columns:
                continue
            for lag in lags:
                self.df[f'{col}_lag_{lag}'] = self.df[col].shift(lag)
        return self

    def build_all(self) -> pd.DataFrame:
        """Применяет все методы и возвращает финальный DataFrame."""
        return (self
                .add_returns()
                .add_volatility()
                .add_macd()
                .add_stochastic()
                .add_rsi()
                .add_bollinger()
                .add_ema()
                .add_adx()
                .add_volume_features()
                .add_price_features()
                .add_time_features()
                .add_lag_features()
                .df)