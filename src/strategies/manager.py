"""
Strategy Manager
Combines signals from multiple strategies with weighted voting
"""

import pandas as pd
from typing import Dict, List, Optional
from loguru import logger

from .ma_crossover import MACrossover
from .ema_pullback import EMAPullback
from .breakout import Breakout
from .donchian import DonchianBreakout


class StrategyManager:
    """
    Manages multiple trading strategies and combines their signals
    using weighted voting for higher accuracy
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.strategies: List = []
        self._init_strategies()
        
    def _init_strategies(self):
        """Initialize enabled strategies from config"""
        strat_config = self.config.get('strategies', {})
        
        # Moving Average Crossover
        if strat_config.get('ma_crossover', {}).get('enabled', True):
            ma_cfg = strat_config['ma_crossover']
            self.strategies.append(MACrossover(
                fast_period=ma_cfg.get('fast_period', 10),
                slow_period=ma_cfg.get('slow_period', 30),
                weight=ma_cfg.get('weight', 0.25)
            ))
            logger.info("Initialized MA Crossover strategy")
        
        # EMA Pullback
        if strat_config.get('ema_pullback', {}).get('enabled', True):
            ema_cfg = strat_config['ema_pullback']
            self.strategies.append(EMAPullback(
                ema_period=ema_cfg.get('ema_period', 20),
                rsi_period=ema_cfg.get('rsi_period', 14),
                rsi_oversold=ema_cfg.get('rsi_oversold', 30),
                rsi_overbought=ema_cfg.get('rsi_overbought', 70),
                weight=ema_cfg.get('weight', 0.25)
            ))
            logger.info("Initialized EMA Pullback strategy")
        
        # Breakout
        if strat_config.get('breakout', {}).get('enabled', True):
            bo_cfg = strat_config['breakout']
            self.strategies.append(Breakout(
                lookback_period=bo_cfg.get('lookback_period', 20),
                volume_filter=bo_cfg.get('volume_filter', True),
                weight=bo_cfg.get('weight', 0.25)
            ))
            logger.info("Initialized Breakout strategy")
        
        # Donchian Channel
        if strat_config.get('donchian', {}).get('enabled', True):
            don_cfg = strat_config['donchian']
            self.strategies.append(DonchianBreakout(
                period=don_cfg.get('period', 20),
                weight=don_cfg.get('weight', 0.25)
            ))
            logger.info("Initialized Donchian Channel strategy")
        
        logger.info(f"Total strategies loaded: {len(self.strategies)}")
    
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Analyze market using all strategies and combine signals
        
        Returns:
            Dict with combined signal, confidence, and individual strategy results
        """
        results = []
        total_weight = 0
        weighted_signal = 0
        bullish_count = 0
        bearish_count = 0
        
        for strategy in self.strategies:
            try:
                result = strategy.analyze(df)
                results.append(result)
                
                # Calculate weighted signal
                weight = strategy.weight
                total_weight += weight
                weighted_signal += result['signal'] * weight
                
                if result['signal'] > 0:
                    bullish_count += 1
                elif result['signal'] < 0:
                    bearish_count += 1
                    
            except Exception as e:
                logger.error(f"Error in strategy {strategy.name}: {e}")
                continue
        
        # Calculate combined signal
        num_strategies = len(results)
        if num_strategies == 0:
            return self._empty_result()
        
        # Normalize weighted signal
        combined_signal = weighted_signal / total_weight if total_weight > 0 else 0
        
        # Calculate confidence based on strategy agreement
        # Higher confidence when more strategies agree
        if bullish_count > bearish_count:
            agreement_ratio = bullish_count / num_strategies
            direction = 1
        elif bearish_count > bullish_count:
            agreement_ratio = bearish_count / num_strategies
            direction = -1
        else:
            agreement_ratio = 0
            direction = 0
        
        # Confidence: combination of signal strength and agreement
        confidence = abs(combined_signal) * agreement_ratio
        
        # Apply threshold for signal generation
        signal_threshold = 0.3  # Minimum combined signal to act
        final_signal = 0
        if combined_signal > signal_threshold:
            final_signal = 1
        elif combined_signal < -signal_threshold:
            final_signal = -1
        
        return {
            'signal': final_signal,
            'confidence': confidence,
            'combined_score': combined_signal,
            'bullish_strategies': bullish_count,
            'bearish_strategies': bearish_count,
            'neutral_strategies': num_strategies - bullish_count - bearish_count,
            'total_strategies': num_strategies,
            'individual_results': results,
            'timestamp': df.index[-1] if len(df) > 0 else None,
            'price': df['close'].iloc[-1] if len(df) > 0 else None
        }
    
    def _empty_result(self) -> Dict:
        """Return empty result when no strategies are available"""
        return {
            'signal': 0,
            'confidence': 0.0,
            'combined_score': 0.0,
            'bullish_strategies': 0,
            'bearish_strategies': 0,
            'neutral_strategies': 0,
            'total_strategies': 0,
            'individual_results': [],
            'timestamp': None,
            'price': None
        }
    
    def get_strategy_summary(self) -> List[Dict]:
        """Get summary of all loaded strategies"""
        return [
            {
                'name': s.name,
                'params': s.get_params()
            }
            for s in self.strategies
        ]
