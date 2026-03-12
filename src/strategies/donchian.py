"""
Donchian Channel Breakout Strategy
Trade breakouts of the Donchian Channel (20-period high/low)
"""

import pandas as pd
import numpy as np
from typing import Dict
from loguru import logger


class DonchianBreakout:
    """Donchian Channel Breakout Strategy"""
    
    def __init__(self, period: int = 20, weight: float = 0.25):
        self.period = period
        self.weight = weight
        self.name = "Donchian_Breakout"
        
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Analyze Donchian Channel breakout signals
        """
        result = {
            'strategy': self.name,
            'signal': 0,
            'strength': 0.0,
            'price': df['close'].iloc[-1],
            'timestamp': df.index[-1],
            'metadata': {}
        }
        
        if len(df) < self.period + 5:
            return result
        
        # Calculate Donchian Channel
        upper = df['high'].rolling(window=self.period).max()
        lower = df['low'].rolling(window=self.period).min()
        middle = (upper + lower) / 2
        
        # Current values
        close_curr = df['close'].iloc[-1]
        high_curr = df['high'].iloc[-1]
        low_curr = df['low'].iloc[-1]
        open_curr = df['open'].iloc[-1]
        
        upper_curr = upper.iloc[-1]
        upper_prev = upper.iloc[-2]
        lower_curr = lower.iloc[-1]
        lower_prev = lower.iloc[-2]
        middle_curr = middle.iloc[-1]
        
        # Channel width (volatility measure)
        channel_width = upper_curr - lower_curr
        avg_channel_width = channel_width / middle_curr * 100 if middle_curr > 0 else 0
        
        # Position within channel
        if channel_width > 0:
            channel_position = (close_curr - lower_curr) / channel_width
        else:
            channel_position = 0.5
        
        # Detect breakout
        # Upper breakout: price breaks above previous upper band
        bullish_breakout = high_curr > upper_prev
        bearish_breakout = low_curr < lower_prev
        
        # Confirm breakout (close beyond the band)
        bullish_confirm = close_curr > upper_prev
        bearish_confirm = close_curr < lower_prev
        
        # Candle strength
        candle_range = high_curr - low_curr
        candle_body = abs(close_curr - open_curr)
        bullish_candle = close_curr > open_curr
        bearish_candle = close_curr < open_curr
        
        # Strong candle: large body, small wicks
        body_ratio = candle_body / candle_range if candle_range > 0 else 0
        
        result['metadata'] = {
            'donchian_upper': upper_curr,
            'donchian_lower': lower_curr,
            'donchian_middle': middle_curr,
            'channel_width': channel_width,
            'channel_position': channel_position,
            'avg_channel_width_pct': avg_channel_width
        }
        
        # Generate signals
        if bullish_breakout and bullish_confirm and bullish_candle and body_ratio > 0.5:
            result['signal'] = 1
            # Strength based on how far above the band and channel width
            breakout_distance = (close_curr - upper_prev) / channel_width if channel_width > 0 else 0
            result['strength'] = min(0.5 + breakout_distance, 1.0) * self.weight
            logger.info(f"{self.name}: Bullish breakout above {upper_prev:.5f}")
            
        elif bearish_breakout and bearish_confirm and bearish_candle and body_ratio > 0.5:
            result['signal'] = -1
            breakout_distance = (lower_prev - close_curr) / channel_width if channel_width > 0 else 0
            result['strength'] = min(0.5 + breakout_distance, 1.0) * self.weight
            logger.info(f"{self.name}: Bearish breakout below {lower_prev:.5f}")
        
        # Weaker signals for touch without strong close
        elif bullish_breakout and bullish_candle:
            result['signal'] = 1
            result['strength'] = 0.4 * self.weight
            
        elif bearish_breakout and bearish_candle:
            result['signal'] = -1
            result['strength'] = 0.4 * self.weight
        
        # Mean reversion signal (optional): fade extreme channel positions
        # When price is at extreme and showing reversal
        if channel_position > 0.9 and bearish_candle and body_ratio > 0.6:
            # Potential reversal at top
            if result['signal'] != -1:
                result['signal'] = -1
                result['strength'] = 0.3 * self.weight
                
        elif channel_position < 0.1 and bullish_candle and body_ratio > 0.6:
            # Potential reversal at bottom
            if result['signal'] != 1:
                result['signal'] = 1
                result['strength'] = 0.3 * self.weight
        
        return result
    
    def get_params(self) -> Dict:
        """Get strategy parameters"""
        return {
            'period': self.period,
            'weight': self.weight
        }
