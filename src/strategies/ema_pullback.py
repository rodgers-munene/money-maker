"""
EMA Pullback Strategy
Enter trades when price pulls back to EMA in a trending market
"""

import pandas as pd
from typing import Dict
from loguru import logger


class EMAPullback:
    """EMA Pullback Strategy - Buy dips in uptrend, sell rallies in downtrend"""
    
    def __init__(self, ema_period: int = 20, rsi_period: int = 14,
                 rsi_oversold: int = 30, rsi_overbought: int = 70,
                 weight: float = 0.25):
        self.ema_period = ema_period
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.weight = weight
        self.name = "EMA_Pullback"
        
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Analyze pullback to EMA with RSI confirmation
        """
        result = {
            'strategy': self.name,
            'signal': 0,
            'strength': 0.0,
            'price': df['close'].iloc[-1],
            'timestamp': df.index[-1],
            'metadata': {}
        }
        
        if len(df) < self.ema_period + 10:
            return result
        
        # Calculate EMA
        ema = df['close'].ewm(span=self.ema_period, adjust=False).mean()
        
        # Calculate RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        rs = gain / loss
        rs = rs.replace([np.inf, -np.inf], np.nan).fillna(0)
        rsi = 100 - (100 / (1 + rs))
        
        # Current values
        close_curr = df['close'].iloc[-1]
        close_prev = df['close'].iloc[-2]
        close_prev2 = df['close'].iloc[-3]
        ema_curr = ema.iloc[-1]
        ema_prev = ema.iloc[-2]
        rsi_curr = rsi.iloc[-1]
        rsi_prev = rsi.iloc[-2]
        
        # Determine trend using EMA slope
        ema_slope = ema_curr - ema.iloc[-5] if len(ema) >= 5 else 0
        uptrend = ema_slope > 0
        downtrend = ema_slope < 0
        
        # Calculate distance from EMA
        distance_from_ema = (close_curr - ema_curr) / ema_curr * 100
        
        result['metadata'] = {
            'ema': ema_curr,
            'rsi': rsi_curr,
            'distance_from_ema_pct': distance_from_ema,
            'trend': 'bullish' if uptrend else 'bearish' if downtrend else 'neutral'
        }
        
        # Bullish setup: Uptrend + pullback to EMA + RSI oversold/turning up
        if uptrend:
            # Price at or slightly below EMA (pullback)
            at_ema = -2 <= distance_from_ema <= 2
            below_ema = -5 <= distance_from_ema < -2
            
            # RSI conditions
            rsi_oversold_cond = rsi_curr <= self.rsi_oversold + 10
            rsi_turning_up = rsi_curr > rsi_prev
            
            # Price action: bullish rejection
            bullish_rejection = (close_prev < ema_prev and close_curr > ema_curr) or \
                               (close_curr > close_prev and close_prev < ema_prev)
            
            if at_ema and rsi_oversold_cond and rsi_turning_up:
                result['signal'] = 1
                result['strength'] = min(abs(distance_from_ema) / 5, 1.0) * self.weight
                if bullish_rejection:
                    result['strength'] *= 1.2  # Boost strength
                logger.info(f"{self.name}: Pullback buy signal - BULLISH")
                
            elif below_ema and rsi_curr <= self.rsi_oversold:
                result['signal'] = 1
                result['strength'] = 0.7 * self.weight
                logger.info(f"{self.name}: Deep pullback + oversold - BULLISH")
        
        # Bearish setup: Downtrend + rally to EMA + RSI overbought/turning down
        elif downtrend:
            at_ema = -2 <= distance_from_ema <= 2
            above_ema = 2 < distance_from_ema <= 5
            
            rsi_overbought_cond = rsi_curr >= self.rsi_overbought - 10
            rsi_turning_down = rsi_curr < rsi_prev
            
            bearish_rejection = (close_prev > ema_prev and close_curr < ema_curr) or \
                               (close_curr < close_prev and close_prev > ema_prev)
            
            if at_ema and rsi_overbought_cond and rsi_turning_down:
                result['signal'] = -1
                result['strength'] = min(abs(distance_from_ema) / 5, 1.0) * self.weight
                if bearish_rejection:
                    result['strength'] *= 1.2
                logger.info(f"{self.name}: Pullback sell signal - BEARISH")
                
            elif above_ema and rsi_curr >= self.rsi_overbought:
                result['signal'] = -1
                result['strength'] = 0.7 * self.weight
                logger.info(f"{self.name}: High rally + overbought - BEARISH")
        
        return result
    
    def get_params(self) -> Dict:
        """Get strategy parameters"""
        return {
            'ema_period': self.ema_period,
            'rsi_period': self.rsi_period,
            'rsi_oversold': self.rsi_oversold,
            'rsi_overbought': self.rsi_overbought,
            'weight': self.weight
        }


# Import numpy at module level for the strategy
import numpy as np
