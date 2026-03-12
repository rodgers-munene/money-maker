"""
Moving Average Crossover Strategy
Golden Cross (bullish): Fast MA crosses above Slow MA
Death Cross (bearish): Fast MA crosses below Slow MA
"""

import pandas as pd
from typing import Dict, Optional, Tuple
from loguru import logger


class MACrossover:
    """Moving Average Crossover Strategy"""
    
    def __init__(self, fast_period: int = 10, slow_period: int = 30, weight: float = 0.25):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.weight = weight
        self.name = "MA_Crossover"
        
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Analyze the market and generate signals
        
        Returns:
            Dict with signal, strength, and metadata
        """
        result = {
            'strategy': self.name,
            'signal': 0,  # 0: none, 1: buy, -1: sell
            'strength': 0.0,
            'price': df['close'].iloc[-1],
            'timestamp': df.index[-1],
            'metadata': {}
        }
        
        if len(df) < self.slow_period + 5:
            return result
        
        # Calculate MAs
        fast_ma = df['close'].rolling(window=self.fast_period).mean()
        slow_ma = df['close'].rolling(window=self.slow_period).mean()
        
        # Current and previous values
        fast_curr = fast_ma.iloc[-1]
        fast_prev = fast_ma.iloc[-2]
        slow_curr = slow_ma.iloc[-1]
        slow_prev = slow_ma.iloc[-2]
        
        # Detect crossover
        golden_cross = (fast_prev <= slow_prev) and (fast_curr > slow_curr)
        death_cross = (fast_prev >= slow_prev) and (fast_curr < slow_curr)
        
        # Also check if already in crossover state (trend continuation)
        bullish_trend = fast_curr > slow_curr
        bearish_trend = fast_curr < slow_curr
        
        # Calculate distance between MAs (strength indicator)
        ma_distance = (fast_curr - slow_curr) / slow_curr * 100
        
        result['metadata'] = {
            'fast_ma': fast_curr,
            'slow_ma': slow_curr,
            'ma_distance_pct': ma_distance,
            'trend': 'bullish' if bullish_trend else 'bearish'
        }
        
        # Generate signals
        if golden_cross:
            result['signal'] = 1
            result['strength'] = min(abs(ma_distance) / 2, 1.0) * self.weight
            logger.info(f"{self.name}: Golden Cross detected - BULLISH")
            
        elif death_cross:
            result['signal'] = -1
            result['strength'] = min(abs(ma_distance) / 2, 1.0) * self.weight
            logger.info(f"{self.name}: Death Cross detected - BEARISH")
            
        # Optional: Add trend continuation signals (weaker)
        elif bullish_trend and ma_distance > 0.1:
            result['signal'] = 1
            result['strength'] = min(ma_distance / 4, 0.5) * self.weight
            
        elif bearish_trend and ma_distance < -0.1:
            result['signal'] = -1
            result['strength'] = min(abs(ma_distance) / 4, 0.5) * self.weight
        
        return result
    
    def get_params(self) -> Dict:
        """Get strategy parameters"""
        return {
            'fast_period': self.fast_period,
            'slow_period': self.slow_period,
            'weight': self.weight
        }
