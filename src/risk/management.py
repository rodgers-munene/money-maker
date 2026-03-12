"""
Risk Management Module
Handles position sizing, stop loss, take profit, and portfolio risk
"""

import numpy as np
from typing import Dict, Optional, Tuple
from loguru import logger


class RiskManager:
    """
    Comprehensive risk management for Forex trading
    """
    
    def __init__(self, config: Dict):
        self.config = config
        risk_config = config.get('risk', {})
        
        # Risk parameters
        self.risk_percent = risk_config.get('risk_percent', 1.0) / 100
        self.max_positions = risk_config.get('max_positions', 3)
        self.stop_loss_pips = risk_config.get('stop_loss_pips', 50)
        self.take_profit_pips = risk_config.get('take_profit_pips', 100)
        self.min_rr_ratio = risk_config.get('min_rr_ratio', 1.5)
        self.max_daily_loss = risk_config.get('max_daily_loss', 5.0) / 100
        self.max_drawdown = risk_config.get('max_drawdown', 15.0) / 100
        
        # Tracking
        self.daily_pnl = 0.0
        self.peak_capital = 0.0
        self.current_capital = 0.0
        
    def calculate_position_size(self, capital: float, entry_price: float,
                                stop_loss_price: float, direction: int) -> float:
        """
        Calculate position size based on risk parameters
        
        Args:
            capital: Current account capital
            entry_price: Entry price
            stop_loss_price: Stop loss price
            direction: 1 for long, -1 for short
            
        Returns:
            Position size in units
        """
        # Risk amount in account currency
        risk_amount = capital * self.risk_percent
        
        # Distance to stop loss in pips
        if direction > 0:
            pip_distance = (entry_price - stop_loss_price) / 0.0001
        else:
            pip_distance = (stop_loss_price - entry_price) / 0.0001
        
        if pip_distance <= 0:
            logger.warning("Invalid stop loss distance")
            return 0.0
        
        # Position size = Risk Amount / (Stop Loss in Pips * Pip Value)
        # Assuming pip value of $10 per standard lot (100,000 units)
        pip_value_per_unit = 0.0001
        position_size = risk_amount / (pip_distance * pip_value_per_unit)
        
        # Round to nearest 100 units
        position_size = round(position_size / 100) * 100
        
        # Minimum position size
        min_size = 100
        if position_size < min_size:
            logger.warning(f"Position size too small: {position_size}, using minimum: {min_size}")
            position_size = min_size
        
        return position_size
    
    def calculate_stop_loss(self, entry_price: float, direction: int,
                           atr: Optional[float] = None) -> float:
        """
        Calculate stop loss price
        
        Args:
            entry_price: Entry price
            direction: 1 for long, -1 for short
            atr: Average True Range for dynamic stop loss
            
        Returns:
            Stop loss price
        """
        if atr:
            # Use ATR-based stop loss (2x ATR)
            stop_distance = atr * 2
        else:
            # Use fixed pip stop loss
            stop_distance = self.stop_loss_pips * 0.0001
        
        if direction > 0:
            stop_loss = entry_price - stop_distance
        else:
            stop_loss = entry_price + stop_distance
        
        return round(stop_loss, 5)
    
    def calculate_take_profit(self, entry_price: float, stop_loss: float,
                             direction: int) -> float:
        """
        Calculate take profit price based on risk/reward ratio
        
        Args:
            entry_price: Entry price
            stop_loss: Stop loss price
            direction: 1 for long, -1 for short
            
        Returns:
            Take profit price
        """
        # Risk in pips
        if direction > 0:
            risk_pips = (entry_price - stop_loss) / 0.0001
        else:
            risk_pips = (stop_loss - entry_price) / 0.0001
        
        # Reward based on minimum R/R ratio
        reward_pips = risk_pips * self.min_rr_ratio
        
        if direction > 0:
            take_profit = entry_price + (reward_pips * 0.0001)
        else:
            take_profit = entry_price - (reward_pips * 0.0001)
        
        return round(take_profit, 5)
    
    def can_open_position(self, current_positions: int) -> bool:
        """
        Check if a new position can be opened
        
        Args:
            current_positions: Number of currently open positions
            
        Returns:
            True if new position is allowed
        """
        if current_positions >= self.max_positions:
            logger.info(f"Maximum positions ({self.max_positions}) reached")
            return False
        
        if self.daily_pnl <= -self.max_daily_loss * self.current_capital:
            logger.warning("Daily loss limit reached")
            return False
        
        current_drawdown = self._calculate_drawdown()
        if current_drawdown >= self.max_drawdown:
            logger.warning(f"Maximum drawdown ({self.max_drawdown*100}%) reached")
            return False
        
        return True
    
    def update_capital(self, new_capital: float):
        """Update capital tracking for drawdown calculation"""
        self.current_capital = new_capital
        if new_capital > self.peak_capital:
            self.peak_capital = new_capital
    
    def update_daily_pnl(self, pnl: float):
        """Update daily PnL tracking"""
        self.daily_pnl += pnl
    
    def reset_daily_pnl(self):
        """Reset daily PnL (call at start of new trading day)"""
        self.daily_pnl = 0.0
    
    def _calculate_drawdown(self) -> float:
        """Calculate current drawdown from peak"""
        if self.peak_capital == 0:
            return 0.0
        
        drawdown = (self.peak_capital - self.current_capital) / self.peak_capital
        return drawdown
    
    def get_risk_metrics(self) -> Dict:
        """Get current risk metrics"""
        return {
            'daily_pnl': self.daily_pnl,
            'daily_pnl_percent': (self.daily_pnl / self.current_capital * 100) if self.current_capital > 0 else 0,
            'current_drawdown': self._calculate_drawdown() * 100,
            'peak_capital': self.peak_capital,
            'current_capital': self.current_capital,
            'risk_remaining_today': self.max_daily_loss + (self.daily_pnl / self.current_capital if self.current_capital > 0 else 0),
        }
    
    def validate_trade(self, entry_price: float, stop_loss: float,
                      take_profit: float, direction: int) -> Tuple[bool, str]:
        """
        Validate a trade setup
        
        Returns:
            Tuple of (is_valid, message)
        """
        # Calculate risk/reward
        if direction > 0:
            risk = entry_price - stop_loss
            reward = take_profit - entry_price
        else:
            risk = stop_loss - entry_price
            reward = entry_price - take_profit
        
        if risk <= 0:
            return False, "Invalid stop loss (no risk)"
        
        rr_ratio = reward / risk
        
        if rr_ratio < self.min_rr_ratio:
            return False, f"R/R ratio {rr_ratio:.2f} below minimum {self.min_rr_ratio}"
        
        return True, f"Trade valid (R/R: {rr_ratio:.2f})"


class PositionSizer:
    """
    Advanced position sizing using Kelly Criterion and other methods
    """
    
    @staticmethod
    def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
        """
        Calculate Kelly Criterion position size
        
        Args:
            win_rate: Win rate (0-1)
            avg_win: Average win amount
            avg_loss: Average loss amount (positive number)
            
        Returns:
            Kelly percentage (0-1)
        """
        if avg_loss == 0:
            return 0.0
        
        win_loss_ratio = avg_win / avg_loss
        kelly = win_rate - ((1 - win_rate) / win_loss_ratio)
        
        # Use half-Kelly for more conservative sizing
        return max(0, min(kelly / 2, 0.25))  # Cap at 25%
    
    @staticmethod
    def fixed_fractional(capital: float, risk_percent: float,
                        stop_distance: float) -> float:
        """
        Fixed fractional position sizing
        
        Args:
            capital: Account capital
            risk_percent: Risk percentage (0-1)
            stop_distance: Stop loss distance in pips
            
        Returns:
            Position size in units
        """
        risk_amount = capital * risk_percent
        pip_value = 0.0001
        
        if stop_distance <= 0:
            return 0.0
        
        return risk_amount / (stop_distance * pip_value)
    
    @staticmethod
    def volatility_adjusted(capital: float, base_risk: float,
                           current_vol: float, avg_vol: float) -> float:
        """
        Volatility-adjusted position sizing
        
        Args:
            capital: Account capital
            base_risk: Base risk percentage
            current_vol: Current volatility (ATR)
            avg_vol: Average volatility
            
        Returns:
            Adjusted position size
        """
        if avg_vol == 0 or current_vol == 0:
            return capital * base_risk
        
        # Reduce position size when volatility is high
        vol_ratio = avg_vol / current_vol
        adjusted_risk = base_risk * vol_ratio
        
        return capital * adjusted_risk
