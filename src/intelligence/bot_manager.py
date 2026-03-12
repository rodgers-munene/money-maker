"""
Intelligent Trading Bot Manager
Integrates all intelligence modules for high-accuracy trading
"""

import pandas as pd
from typing import Dict, List, Optional, Tuple
from loguru import logger
from datetime import datetime

from .regime_detector import RegimeDetector, MarketRegime
from .mtf_analyzer import MultiTimeframeAnalyzer
from .ml_filter import MLSignalFilter
from .smart_exit import SmartExitManager, ExitConfig
from .portfolio_optimizer import PortfolioOptimizer, PortfolioConfig


class IntelligentTradingBot:
    """
    Main intelligent trading bot that combines all AI/ML modules
    
    Features:
    1. Adaptive Strategy Selection (regime detection)
    2. Multi-Timeframe Analysis
    3. ML Signal Filtering
    4. Dynamic Position Sizing
    5. Smart Exit Management
    6. Portfolio Optimization
    7. Continuous Learning
    """
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Initialize all intelligence modules
        self.regime_detector = RegimeDetector()
        self.mtf_analyzer = MultiTimeframeAnalyzer()
        self.ml_filter = MLSignalFilter()
        
        # Exit management
        exit_config = ExitConfig(
            stop_loss_pips=config.get('risk', {}).get('stop_loss_pips', 50),
            take_profit_pips=config.get('risk', {}).get('take_profit_pips', 100),
            trailing_stop_enabled=config.get('intelligence', {}).get('trailing_stop', True),
            trailing_activation_pips=config.get('intelligence', {}).get('trailing_activation', 25),
            partial_close_enabled=config.get('intelligence', {}).get('partial_close', True),
            breakeven_enabled=config.get('intelligence', {}).get('breakeven', True),
        )
        self.exit_manager = SmartExitManager(exit_config)
        
        # Portfolio optimization
        portfolio_config = PortfolioConfig(
            max_total_risk=config.get('risk', {}).get('max_total_risk', 3.0),
            max_positions=config.get('risk', {}).get('max_positions', 5),
            risk_per_trade=config.get('risk', {}).get('risk_percent', 1.0),
        )
        self.portfolio = PortfolioOptimizer(portfolio_config)
        
        # State
        self.capital = config.get('backtest', {}).get('initial_capital', 10000)
        self.trade_history: List[Dict] = []
        self.is_ml_trained = False
        
        logger.info("Intelligent Trading Bot initialized")
    
    def train_ml_model(self, df: pd.DataFrame) -> Dict:
        """Train the ML signal filter on historical data"""
        logger.info("Training ML model...")
        metrics = self.ml_filter.train(df)
        
        if metrics:
            self.is_ml_trained = True
            logger.info(f"ML model trained: Accuracy={metrics.get('accuracy', 0):.2%}")
        
        return metrics
    
    def analyze(self, df: pd.DataFrame, mtf_data: Dict[str, pd.DataFrame] = None) -> Dict:
        """
        Comprehensive market analysis using all intelligence modules
        
        Args:
            df: Current timeframe DataFrame
            mtf_data: Optional multi-timeframe data
            
        Returns:
            Dict with combined analysis and signal
        """
        result = {
            'timestamp': datetime.now(),
            'price': df['close'].iloc[-1],
            'regime': None,
            'mtf_analysis': None,
            'ml_prediction': None,
            'signal': 0,
            'confidence': 0.0,
            'position_size': 0,
            'recommendation': 'hold'
        }
        
        # 1. Detect market regime
        regime_result = self.regime_detector.detect(df)
        result['regime'] = regime_result
        
        # 2. Multi-timeframe analysis
        if mtf_data:
            mtf_result = self.mtf_analyzer.analyze(mtf_data)
            result['mtf_analysis'] = mtf_result
        
        # 3. ML signal prediction
        if self.is_ml_trained:
            ml_prediction = self.ml_filter.predict(df)
            result['ml_prediction'] = ml_prediction
        
        # 4. Combine signals for final decision
        signal, confidence = self._combine_signals(regime_result, 
                                                    result.get('mtf_analysis'),
                                                    result.get('ml_prediction'))
        
        result['signal'] = signal
        result['confidence'] = confidence
        
        # 5. Calculate position size
        if signal != 0 and confidence > 0.5:
            position_size = self.portfolio.calculate_optimal_size(
                pair='EUR/USD',  # Would be passed in
                direction=signal,
                capital=self.capital,
                confidence=confidence
            )
            result['position_size'] = position_size
        
        # 6. Generate recommendation
        result['recommendation'] = self._generate_recommendation(signal, confidence)
        
        return result
    
    def execute_trade(self, pair: str, signal: int, size: float, 
                     entry_price: float, confidence: float) -> Optional[Dict]:
        """
        Execute a trade with intelligent risk management
        
        Returns:
            Trade confirmation or None if rejected
        """
        # Calculate risk amount
        risk_pct = self.config.get('risk', {}).get('risk_percent', 1.0) / 100
        risk_amount = self.capital * risk_pct * confidence  # Scale by confidence
        
        # Check with portfolio optimizer
        can_open, reason = self.portfolio.can_open_position(
            pair, signal, risk_amount, self.capital
        )
        
        if not can_open:
            logger.warning(f"Trade rejected: {reason}")
            return None
        
        # Calculate SL/TP
        pip_value = 0.0001
        sl_pips = self.config.get('risk', {}).get('stop_loss_pips', 50)
        tp_pips = self.config.get('risk', {}).get('take_profit_pips', 100)
        
        if signal > 0:
            stop_loss = entry_price - (sl_pips * pip_value)
            take_profit = entry_price + (tp_pips * pip_value)
        else:
            stop_loss = entry_price + (sl_pips * pip_value)
            take_profit = entry_price - (tp_pips * pip_value)
        
        # Create trade ID
        trade_id = f"{pair}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # Add to exit manager
        self.exit_manager.add_position(
            trade_id=trade_id,
            entry_price=entry_price,
            direction=signal,
            size=size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_bar=0  # Would track actual bar
        )
        
        # Add to portfolio
        self.portfolio.add_position(pair, signal, size, entry_price, risk_amount)
        
        # Record trade
        trade_record = {
            'trade_id': trade_id,
            'pair': pair,
            'direction': 'long' if signal > 0 else 'short',
            'entry_price': entry_price,
            'size': size,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'confidence': confidence,
            'entry_time': datetime.now()
        }
        self.trade_history.append(trade_record)
        
        logger.info(f"Trade executed: {trade_id} | {signal > 0 and 'LONG' or 'SHORT'} "
                   f"{pair} @ {entry_price:.5f}")
        
        return trade_record
    
    def update_positions(self, prices: Dict[str, float], current_bar: int = 0) -> List[Dict]:
        """
        Update all open positions (check for exits)
        
        Args:
            prices: Dict of {pair: current_price}
            current_bar: Current bar index
            
        Returns:
            List of exit actions
        """
        actions = []
        
        for trade in self.trade_history:
            if trade['trade_id'] not in self.exit_manager.active_exits:
                continue
            
            pair = trade['pair']
            if pair not in prices:
                continue
            
            current_price = prices[pair]
            
            # Update exit manager
            exit_action = self.exit_manager.update(
                trade['trade_id'],
                current_price,
                current_bar
            )
            
            if exit_action.get('action') == 'exit':
                # Position closed
                self.portfolio.remove_position(pair)
                actions.append(exit_action)
                
                # Update capital
                self.capital += exit_action.get('pnl', 0)
            
            elif exit_action.get('actions'):
                # Partial close or other actions
                for action in exit_action['actions']:
                    if action.get('action') == 'partial_close':
                        self.capital += action.get('partial_pnl', 0)
                    actions.append(action)
        
        return actions
    
    def _combine_signals(self, regime: Dict, mtf: Dict, 
                         ml: Dict) -> Tuple[int, float]:
        """Combine all signals into final decision"""
        signal = 0
        confidence = 0.0
        votes = []
        weights = []
        
        # 1. Regime-based signal (weight: 0.2)
        if regime:
            recommended = regime.get('recommended_strategies', [])
            regime_confidence = regime.get('confidence', 0.5)
            
            # Get trend direction from regime
            regime_type = regime.get('regime')
            if regime_type:
                if 'up' in regime_type.value:
                    votes.append(1)
                    weights.append(0.2 * regime_confidence)
                elif 'down' in regime_type.value:
                    votes.append(-1)
                    weights.append(0.2 * regime_confidence)
        
        # 2. MTF signal (weight: 0.25)
        if mtf:
            mtf_signal = mtf.get('signal', 0)
            mtf_confidence = mtf.get('confidence', 0.5)
            
            if mtf_signal != 0:
                votes.append(mtf_signal)
                weights.append(0.25 * mtf_confidence)
        
        # 3. ML signal (weight: 0.35)
        if ml:
            ml_rec = ml.get('recommendation', 'hold')
            ml_prob = ml.get('win_probability', 0.5)
            ml_confidence = ml.get('confidence', 0.5)
            
            if 'buy' in ml_rec:
                votes.append(1)
                weights.append(0.35 * ml_confidence)
            elif 'sell' in ml_rec:
                votes.append(-1)
                weights.append(0.35 * ml_confidence)
        
        # 4. Calculate weighted signal
        if votes:
            total_weight = sum(weights)
            if total_weight > 0:
                weighted_signal = sum(v * w for v, w in zip(votes, weights)) / total_weight
                
                # Threshold for action
                if weighted_signal > 0.3:
                    signal = 1
                elif weighted_signal < -0.3:
                    signal = -1
                
                confidence = min(abs(weighted_signal) * 1.5, 0.95)
        
        return signal, confidence
    
    def _generate_recommendation(self, signal: int, confidence: float) -> str:
        """Generate trading recommendation"""
        if signal == 0 or confidence < 0.5:
            return 'hold'
        
        if confidence >= 0.8:
            strength = 'strong'
        elif confidence >= 0.6:
            strength = 'moderate'
        else:
            strength = 'weak'
        
        direction = 'buy' if signal > 0 else 'sell'
        return f'{strength}_{direction}'
    
    def get_bot_status(self) -> Dict:
        """Get current bot status"""
        portfolio_summary = self.portfolio.get_portfolio_summary(self.capital)
        exit_stats = self.exit_manager.get_statistics()
        
        return {
            'capital': self.capital,
            'total_trades': len(self.trade_history),
            'open_positions': len(self.exit_manager.active_exits),
            'ml_trained': self.is_ml_trained,
            'portfolio': portfolio_summary,
            'exit_stats': exit_stats
        }
