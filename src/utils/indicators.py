"""
Technical Indicators Module
Custom implementations for trading indicators
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


class Indicators:
    """Collection of technical indicators for Forex trading"""
    
    @staticmethod
    def sma(data: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average"""
        return data.rolling(window=period).mean()
    
    @staticmethod
    def ema(data: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average"""
        return data.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def rsi(data: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index"""
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rs = rs.replace([np.inf, -np.inf], np.nan)
        rs = rs.fillna(0)
        
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def macd(data: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD Indicator - returns MACD line, Signal line, Histogram"""
        ema_fast = data.ewm(span=fast, adjust=False).mean()
        ema_slow = data.ewm(span=slow, adjust=False).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        
        return macd_line, signal_line, histogram
    
    @staticmethod
    def bollinger_bands(data: pd.Series, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands - returns Upper, Middle, Lower bands"""
        middle = data.rolling(window=period).mean()
        std = data.rolling(window=period).std()
        
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return upper, middle, lower
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average True Range"""
        prev_close = close.shift(1)
        
        tr1 = high - low
        tr2 = abs(high - prev_close)
        tr3 = abs(low - prev_close)
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return true_range.rolling(window=period).mean()
    
    @staticmethod
    def donchian_channel(high: pd.Series, low: pd.Series, period: int = 20) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Donchian Channel - returns Upper, Middle, Lower"""
        upper = high.rolling(window=period).max()
        lower = low.rolling(window=period).min()
        middle = (upper + lower) / 2
        
        return upper, middle, lower
    
    @staticmethod
    def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, 
                   k_period: int = 14, d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Stochastic Oscillator - returns %K and %D"""
        lowest_low = low.rolling(window=k_period).min()
        highest_high = high.rolling(window=k_period).max()
        
        k = 100 * (close - lowest_low) / (highest_high - lowest_low)
        k = k.replace([np.inf, -np.inf], np.nan).fillna(50)
        d = k.rolling(window=d_period).mean()
        
        return k, d
    
    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """Average Directional Index (Trend Strength)"""
        plus_dm = high.diff()
        minus_dm = -low.diff()
        
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        tr = Indicators.atr(high, low, close, period)
        
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / tr)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / tr)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        dx = dx.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        return dx.rolling(window=period).mean()
    
    @staticmethod
    def vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        """Volume Weighted Average Price"""
        typical_price = (high + low + close) / 3
        return (typical_price * volume).cumsum() / volume.cumsum()
    
    @staticmethod
    def fibonacci_retracement(high: float, low: float) -> dict:
        """Calculate Fibonacci retracement levels"""
        diff = high - low
        
        return {
            '0.0': high,
            '0.236': high - (diff * 0.236),
            '0.382': high - (diff * 0.382),
            '0.5': high - (diff * 0.5),
            '0.618': high - (diff * 0.618),
            '0.786': high - (diff * 0.786),
            '1.0': low
        }


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all required indicators to a DataFrame
    
    Args:
        df: DataFrame with OHLCV columns
        
    Returns:
        DataFrame with added indicators
    """
    df = df.copy()
    
    # Moving Averages
    df['sma_10'] = Indicators.sma(df['close'], 10)
    df['sma_20'] = Indicators.sma(df['close'], 20)
    df['sma_30'] = Indicators.sma(df['close'], 30)
    df['sma_50'] = Indicators.sma(df['close'], 50)
    df['sma_200'] = Indicators.sma(df['close'], 200)
    
    df['ema_10'] = Indicators.ema(df['close'], 10)
    df['ema_20'] = Indicators.ema(df['close'], 20)
    df['ema_50'] = Indicators.ema(df['close'], 50)
    
    # RSI
    df['rsi_14'] = Indicators.rsi(df['close'], 14)
    
    # MACD
    df['macd'], df['macd_signal'], df['macd_hist'] = Indicators.macd(df['close'])
    
    # Bollinger Bands
    df['bb_upper'], df['bb_middle'], df['bb_lower'] = Indicators.bollinger_bands(df['close'])
    
    # ATR
    df['atr_14'] = Indicators.atr(df['high'], df['low'], df['close'], 14)
    
    # Donchian Channel
    df['donchian_upper'], df['donchian_middle'], df['donchian_lower'] = \
        Indicators.donchian_channel(df['high'], df['low'], 20)
    
    # Stochastic
    df['stoch_k'], df['stoch_d'] = Indicators.stochastic(df['high'], df['low'], df['close'])
    
    # ADX (Trend Strength)
    df['adx_14'] = Indicators.adx(df['high'], df['low'], df['close'], 14)
    
    return df
