"""
Breakout Strategy
Trade breakouts above previous highs or below previous lows
"""

import pandas as pd
import numpy as np
from typing import Dict
from loguru import logger


class Breakout:
    """Breakout Strategy - Trade breaks of previous high/low"""
    
    def __init__(self, lookback_period: int = 20, volume_filter: bool = True, weight: float = 0.25):
        self.lookback_period = lookback_period
        self.volume_filter = volume_filter
        self.weight = weight
        self.name = "Breakout"
        
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Analyze breakout above previous high or below previous low
        """
        result = {
            'strategy': self.name,
            'signal': 0,
            'strength': 0.0,
            'price': df['close'].iloc[-1],
            'timestamp': df.index[-1],
            'metadata': {}
        }
        
        if len(df) < self.lookback_period + 5:
            return result
        
        # Calculate previous high/low (excluding current candle)
        prev_high = df['high'].iloc[-2:-self.lookback_period-2:-1].max()
        prev_low = df['low'].iloc[-2:-self.lookback_period-2:-1].min()
        
        # Current candle values
        close_curr = df['close'].iloc[-1]
        high_curr = df['high'].iloc[-1]
        low_curr = df['low'].iloc[-1]
        open_curr = df['open'].iloc[-1]
        volume_curr = df['volume'].iloc[-1] if 'volume' in df.columns else 0
        
        # Average volume for filter
        avg_volume = df['volume'].rolling(window=20).mean().iloc[-2] if 'volume' in df.columns else 0
        
        # Calculate range
        price_range = prev_high - prev_low
        if price_range == 0:
            return result
        
        # Detect breakout
        bullish_breakout = high_curr > prev_high
        bearish_breakout = low_curr < prev_low
        
        # Confirm breakout (close beyond the level)
        bullish_confirm = close_curr > prev_high
        bearish_confirm = close_curr < prev_low
        
        # Fake breakout detection
        bullish_wick = high_curr > prev_high and close_curr < open_curr
        bearish_wick = low_curr < prev_low and close_curr > open_curr
        
        # Volume confirmation
        volume_confirmed = True
        if self.volume_filter and avg_volume > 0:
            volume_ratio = volume_curr / avg_volume
            volume_confirmed = volume_ratio > 1.2  # 20% above average
        
        # Breakout strength
        breakout_strength_up = (close_curr - prev_high) / price_range if price_range > 0 else 0
        breakout_strength_down = (prev_low - close_curr) / price_range if price_range > 0 else 0
        
        result['metadata'] = {
            'prev_high': prev_high,
            'prev_low': prev_low,
            'price_range': price_range,
            'breakout_strength_up': breakout_strength_up,
            'breakout_strength_down': breakout_strength_down,
            'volume_ratio': volume_curr / avg_volume if avg_volume > 0 else 1.0
        }
        
        # Generate signals
        if bullish_breakout and bullish_confirm and volume_confirmed and not bullish_wick:
            result['signal'] = 1
            result['strength'] = min(breakout_strength_up * 2, 1.0) * self.weight
            logger.info(f"{self.name}: Bullish breakout confirmed above {prev_high:.5f}")
            
        elif bearish_breakout and bearish_confirm and volume_confirmed and not bearish_wick:
            result['signal'] = -1
            result['strength'] = min(breakout_strength_down * 2, 1.0) * self.weight
            logger.info(f"{self.name}: Bearish breakout confirmed below {prev_low:.5f}")
        
        # Weaker signals without volume confirmation
        elif self.volume_filter:
            if bullish_confirm and not bullish_wick:
                result['signal'] = 1
                result['strength'] = 0.4 * self.weight
                
            elif bearish_confirm and not bearish_wick:
                result['signal'] = -1
                result['strength'] = 0.4 * self.weight
        
        return result
    
    def get_params(self) -> Dict:
        """Get strategy parameters"""
        return {
            'lookback_period': self.lookback_period,
            'volume_filter': self.volume_filter,
            'weight': self.weight
        }
