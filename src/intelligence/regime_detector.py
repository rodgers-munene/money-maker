"""
Market Regime Detector
Detects market conditions for adaptive strategy selection
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
from enum import Enum
from loguru import logger


class MarketRegime(Enum):
    STRONG_TREND_UP = "strong_trend_up"
    STRONG_TREND_DOWN = "strong_trend_down"
    WEAK_TREND_UP = "weak_trend_up"
    WEAK_TREND_DOWN = "weak_trend_down"
    RANGING = "ranging"
    VOLATILE_BREAKOUT = "volatile_breakout"
    LOW_VOLATILITY = "low_volatility"


class RegimeDetector:
    """
    Detects market regime using multiple indicators:
    - ADX for trend strength
    - ATR for volatility
    - Bollinger Bands for range detection
    - EMA slope for trend direction
    """
    
    def __init__(self):
        # ADX thresholds
        self.strong_trend_adx = 25
        self.weak_trend_adx = 15
        
        # Volatility thresholds (ATR as % of price)
        self.high_volatility_pct = 0.01  # 1%
        self.low_volatility_pct = 0.003  # 0.3%
        
        # Bollinger Band squeeze threshold
        self.bb_squeeze_pct = 0.005  # 0.5%
        
    def detect(self, df: pd.DataFrame) -> Dict:
        """
        Detect current market regime
        
        Returns:
            Dict with regime, confidence, and metrics
        """
        result = {
            'regime': MarketRegime.RANGING,
            'confidence': 0.0,
            'metrics': {},
            'recommended_strategies': []
        }
        
        if len(df) < 50:
            return result
        
        # Calculate indicators
        adx = self._calculate_adx(df)
        atr_pct = self._calculate_atr_percentage(df)
        bb_width = self._calculate_bollinger_width(df)
        ema_slope = self._calculate_ema_slope(df)
        trend_direction = self._get_trend_direction(df)
        
        # Store metrics
        result['metrics'] = {
            'adx': adx.iloc[-1] if len(adx) > 0 else 0,
            'atr_pct': atr_pct.iloc[-1] if len(atr_pct) > 0 else 0,
            'bb_width_pct': bb_width.iloc[-1] if len(bb_width) > 0 else 0,
            'ema_slope': ema_slope,
            'trend_direction': trend_direction
        }
        
        # Detect regime
        regime, confidence = self._classify_regime(
            adx.iloc[-1],
            atr_pct.iloc[-1],
            bb_width.iloc[-1],
            ema_slope,
            trend_direction
        )
        
        result['regime'] = regime
        result['confidence'] = confidence
        result['recommended_strategies'] = self._get_recommended_strategies(regime)
        
        logger.debug(f"Market Regime: {regime.value} (confidence: {confidence:.2f})")
        
        return result
    
    def _calculate_adx(self, df: pd.DataFrame) -> pd.Series:
        """Calculate ADX (Average Directional Index)"""
        high = df['high']
        low = df['low']
        close = df['close']
        
        plus_dm = high.diff()
        minus_dm = -low.diff()
        
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        atr = tr.rolling(14).mean()
        
        plus_di = 100 * (plus_dm.rolling(14).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(14).mean() / atr)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        dx = dx.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        return dx.rolling(14).mean()
    
    def _calculate_atr_percentage(self, df: pd.DataFrame) -> pd.Series:
        """Calculate ATR as percentage of price (volatility measure)"""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        atr = tr.rolling(14).mean()
        return (atr / close) * 100
    
    def _calculate_bollinger_width(self, df: pd.DataFrame) -> pd.Series:
        """Calculate Bollinger Band width"""
        close = df['close']
        sma = close.rolling(20).mean()
        std = close.rolling(20).std()
        
        upper = sma + (std * 2)
        lower = sma - (std * 2)
        
        return ((upper - lower) / sma) * 100
    
    def _calculate_ema_slope(self, df: pd.DataFrame) -> float:
        """Calculate EMA slope (trend direction indicator)"""
        ema = df['close'].ewm(span=20, adjust=False).mean()
        if len(ema) < 5:
            return 0
        return (ema.iloc[-1] - ema.iloc[-5]) / ema.iloc[-5] * 100
    
    def _get_trend_direction(self, df: pd.DataFrame) -> int:
        """Get trend direction: 1=up, -1=down, 0=neutral"""
        if len(df) < 50:
            return 0
        
        ema_fast = df['close'].ewm(span=20, adjust=False).mean()
        ema_slow = df['close'].ewm(span=50, adjust=False).mean()
        
        if ema_fast.iloc[-1] > ema_slow.iloc[-1]:
            return 1
        elif ema_fast.iloc[-1] < ema_slow.iloc[-1]:
            return -1
        return 0
    
    def _classify_regime(self, adx: float, atr_pct: float, 
                         bb_width: float, ema_slope: float,
                         trend_dir: int) -> Tuple[MarketRegime, float]:
        """Classify market regime based on indicators"""
        confidence = 0.5
        
        # Strong trend (ADX > 25)
        if adx > self.strong_trend_adx:
            confidence = min(0.7 + (adx - 25) / 100, 0.95)
            if trend_dir > 0:
                return MarketRegime.STRONG_TREND_UP, confidence
            else:
                return MarketRegime.STRONG_TREND_DOWN, confidence
        
        # Weak trend (ADX 15-25)
        if adx > self.weak_trend_adx:
            confidence = 0.5 + (adx - 15) / 100
            if trend_dir > 0:
                return MarketRegime.WEAK_TREND_UP, confidence
            else:
                return MarketRegime.WEAK_TREND_DOWN, confidence
        
        # High volatility breakout
        if atr_pct > self.high_volatility_pct:
            confidence = 0.6
            return MarketRegime.VOLATILE_BREAKOUT, confidence
        
        # Low volatility / squeeze
        if bb_width < self.bb_squeeze_pct:
            confidence = 0.65
            return MarketRegime.LOW_VOLATILITY, confidence
        
        # Ranging market (default)
        confidence = 0.5
        return MarketRegime.RANGING, confidence
    
    def _get_recommended_strategies(self, regime: MarketRegime) -> list:
        """Get recommended strategies for each regime"""
        recommendations = {
            MarketRegime.STRONG_TREND_UP: ['ma_crossover', 'ema_pullback'],
            MarketRegime.STRONG_TREND_DOWN: ['ma_crossover', 'ema_pullback'],
            MarketRegime.WEAK_TREND_UP: ['ema_pullback', 'breakout'],
            MarketRegime.WEAK_TREND_DOWN: ['ema_pullback', 'breakout'],
            MarketRegime.RANGING: ['donchian'],
            MarketRegime.VOLATILE_BREAKOUT: ['breakout', 'donchian'],
            MarketRegime.LOW_VOLATILITY: ['donchian'],
        }
        return recommendations.get(regime, ['donchian'])
    
    def get_strategy_weights(self, regime: MarketRegime) -> Dict[str, float]:
        """Get adaptive strategy weights based on regime"""
        base_weights = {
            'ma_crossover': 0.25,
            'ema_pullback': 0.25,
            'breakout': 0.25,
            'donchian': 0.25
        }
        
        # Adjust weights based on regime
        if regime in [MarketRegime.STRONG_TREND_UP, MarketRegime.STRONG_TREND_DOWN]:
            return {'ma_crossover': 0.4, 'ema_pullback': 0.35, 'breakout': 0.15, 'donchian': 0.1}
        
        elif regime in [MarketRegime.WEAK_TREND_UP, MarketRegime.WEAK_TREND_DOWN]:
            return {'ma_crossover': 0.2, 'ema_pullback': 0.4, 'breakout': 0.3, 'donchian': 0.1}
        
        elif regime == MarketRegime.RANGING:
            return {'ma_crossover': 0.1, 'ema_pullback': 0.15, 'breakout': 0.25, 'donchian': 0.5}
        
        elif regime == MarketRegime.VOLATILE_BREAKOUT:
            return {'ma_crossover': 0.1, 'ema_pullback': 0.1, 'breakout': 0.4, 'donchian': 0.4}
        
        elif regime == MarketRegime.LOW_VOLATILITY:
            return {'ma_crossover': 0.15, 'ema_pullback': 0.15, 'breakout': 0.2, 'donchian': 0.5}
        
        return base_weights
