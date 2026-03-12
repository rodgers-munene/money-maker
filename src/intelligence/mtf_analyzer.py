"""
Multi-Timeframe Analyzer
Analyzes trends across multiple timeframes for confluence
"""

import pandas as pd
from typing import Dict, List, Optional
from loguru import logger


class MultiTimeframeAnalyzer:
    """
    Analyzes price action across multiple timeframes
    to identify confluence and higher-probability setups
    """
    
    def __init__(self, timeframes: List[str] = None):
        self.timeframes = timeframes or ['15m', '1h', '4h', '1d']
        
    def analyze(self, df_dict: Dict[str, pd.DataFrame]) -> Dict:
        """
        Analyze multiple timeframes
        
        Args:
            df_dict: Dictionary of {timeframe: DataFrame}
            
        Returns:
            Dict with multi-timeframe analysis
        """
        result = {
            'timeframes': {},
            'confluence': {},
            'signal': 0,
            'confidence': 0.0,
            'recommendation': 'neutral'
        }
        
        if not df_dict:
            return result
        
        # Analyze each timeframe
        for tf, df in df_dict.items():
            if df is None or len(df) < 20:
                continue
            
            tf_analysis = self._analyze_timeframe(df)
            result['timeframes'][tf] = tf_analysis
        
        # Calculate confluence
        result['confluence'] = self._calculate_confluence(result['timeframes'])
        
        # Determine overall signal
        result['signal'], result['confidence'] = self._get_combined_signal(
            result['timeframes'],
            result['confluence']
        )
        
        # Generate recommendation
        result['recommendation'] = self._get_recommendation(result['signal'], result['confidence'])
        
        logger.debug(f"MTF Analysis: Signal={result['signal']}, Confidence={result['confidence']:.2f}")
        
        return result
    
    def _analyze_timeframe(self, df: pd.DataFrame) -> Dict:
        """Analyze a single timeframe"""
        close = df['close']
        
        # Trend indicators
        ema_20 = close.ewm(span=20, adjust=False).mean()
        ema_50 = close.ewm(span=50, adjust=False).mean()
        ema_200 = close.ewm(span=200, adjust=False).mean() if len(df) >= 200 else ema_50
        
        # Current price position
        current_price = close.iloc[-1]
        
        # EMA alignment
        ema_20_above_50 = ema_20.iloc[-1] > ema_50.iloc[-1]
        ema_50_above_200 = ema_50.iloc[-1] > ema_200.iloc[-1] if len(df) >= 200 else True
        ema_20_above_200 = ema_20.iloc[-1] > ema_200.iloc[-1] if len(df) >= 200 else ema_20_above_50
        
        # Price relative to EMAs
        price_above_ema20 = current_price > ema_20.iloc[-1]
        price_above_ema50 = current_price > ema_50.iloc[-1]
        price_above_ema200 = current_price > ema_200.iloc[-1] if len(df) >= 200 else True
        
        # Momentum
        rsi = self._calculate_rsi(close)
        macd, macd_signal = self._calculate_macd(close)
        
        # Determine trend
        bullish_alignment = ema_20_above_50 and ema_50_above_200
        bearish_alignment = not ema_20_above_50 and not ema_50_above_200
        
        if bullish_alignment and price_above_ema20:
            trend = 'strong_bullish'
        elif bearish_alignment and not price_above_ema20:
            trend = 'strong_bearish'
        elif ema_20_above_50:
            trend = 'bullish'
        elif not ema_20_above_50:
            trend = 'bearish'
        else:
            trend = 'neutral'
        
        return {
            'trend': trend,
            'trend_score': self._calculate_trend_score(
                ema_20_above_50, ema_50_above_200, 
                price_above_ema20, price_above_ema50
            ),
            'rsi': rsi.iloc[-1] if len(rsi) > 0 else 50,
            'macd_signal': macd.iloc[-1] - macd_signal.iloc[-1] if len(macd) > 0 else 0,
            'price': current_price,
            'ema_20': ema_20.iloc[-1],
            'ema_50': ema_50.iloc[-1],
            'ema_200': ema_200.iloc[-1] if len(df) >= 200 else None
        }
    
    def _calculate_trend_score(self, e20_above_e50: bool, e50_above_e200: bool,
                               price_above_e20: bool, price_above_e50: bool) -> float:
        """Calculate trend strength score (-1 to 1)"""
        score = 0
        
        if e20_above_e50:
            score += 0.3
        else:
            score -= 0.3
        
        if e50_above_e200:
            score += 0.3
        else:
            score -= 0.3
        
        if price_above_e20:
            score += 0.2
        else:
            score -= 0.2
        
        if price_above_e50:
            score += 0.2
        else:
            score -= 0.2
        
        return max(-1, min(1, score))
    
    def _calculate_confluence(self, timeframes: Dict) -> Dict:
        """Calculate confluence across timeframes"""
        if not timeframes:
            return {'score': 0, 'alignment': 'none'}
        
        # Count bullish/bearish timeframes
        bullish_count = 0
        bearish_count = 0
        total_trend_score = 0
        
        for tf, analysis in timeframes.items():
            trend = analysis.get('trend', 'neutral')
            if 'bullish' in trend:
                bullish_count += 1
            elif 'bearish' in trend:
                bearish_count += 1
            total_trend_score += analysis.get('trend_score', 0)
        
        total = len(timeframes)
        
        # Determine alignment
        if bullish_count == total:
            alignment = 'strong_bullish'
        elif bearish_count == total:
            alignment = 'strong_bearish'
        elif bullish_count > bearish_count:
            alignment = 'bullish'
        elif bearish_count > bullish_count:
            alignment = 'bearish'
        else:
            alignment = 'mixed'
        
        # Confluence score (0-1)
        confluence_score = max(bullish_count, bearish_count) / total
        
        return {
            'score': confluence_score,
            'alignment': alignment,
            'bullish_timeframes': bullish_count,
            'bearish_timeframes': bearish_count,
            'total_timeframes': total,
            'trend_score': total_trend_score / total if total > 0 else 0
        }
    
    def _get_combined_signal(self, timeframes: Dict, confluence: Dict) -> tuple:
        """Get combined signal from all timeframes"""
        if not timeframes or not confluence:
            return 0, 0.0
        
        # Base signal from confluence
        if confluence['alignment'] == 'strong_bullish':
            signal = 1
        elif confluence['alignment'] == 'strong_bearish':
            signal = -1
        elif confluence['alignment'] == 'bullish':
            signal = 1
        elif confluence['alignment'] == 'bearish':
            signal = -1
        else:
            signal = 0
        
        # Confidence based on confluence score
        confidence = confluence['score']
        
        # Boost confidence if higher timeframe agrees
        if '1h' in timeframes and '4h' in timeframes:
            if timeframes['1h']['trend'] == timeframes['4h']['trend']:
                confidence = min(confidence + 0.15, 0.95)
        
        if '4h' in timeframes and '1d' in timeframes:
            if timeframes['4h']['trend'] == timeframes['1d']['trend']:
                confidence = min(confidence + 0.1, 0.95)
        
        return signal, confidence
    
    def _get_recommendation(self, signal: int, confidence: float) -> str:
        """Generate trading recommendation"""
        if signal == 0:
            return 'neutral'
        
        if confidence >= 0.8:
            strength = 'strong'
        elif confidence >= 0.6:
            strength = 'moderate'
        else:
            strength = 'weak'
        
        direction = 'buy' if signal > 0 else 'sell'
        
        if confidence < 0.5:
            return 'wait'
        
        return f'{strength}_{direction}'
    
    def _calculate_rsi(self, close: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI"""
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rs = rs.replace([np.inf, -np.inf], np.nan).fillna(0)
        return 100 - (100 / (1 + rs))
    
    def _calculate_macd(self, close: pd.Series) -> tuple:
        """Calculate MACD"""
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(span=9, adjust=False).mean()
        return macd, signal


# Import numpy for RSI calculation
import numpy as np
