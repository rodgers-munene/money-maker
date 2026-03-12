"""
Smart Exit Manager
Trailing stops, partial closes, and dynamic exit management
"""

import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from loguru import logger
from enum import Enum


class ExitType(Enum):
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    TRAILING_STOP = "trailing_stop"
    PARTIAL_CLOSE = "partial_close"
    TIME_EXIT = "time_exit"
    SIGNAL_REVERSAL = "signal_reversal"
    BREAKEVEN = "breakeven"


@dataclass
class ExitConfig:
    """Configuration for exit management"""
    # Standard SL/TP
    stop_loss_pips: float = 50
    take_profit_pips: float = 100
    
    # Trailing stop
    trailing_stop_enabled: bool = True
    trailing_stop_pips: float = 30
    trailing_activation_pips: float = 30  # Activate after X pips profit
    
    # Partial close
    partial_close_enabled: bool = True
    partial_close_pct: float = 0.5  # Close 50% at TP1
    partial_close_tp_pips: float = 50  # First target
    
    # Breakeven
    breakeven_enabled: bool = True
    breakeven_activation_pips: float = 25  # Move to BE after X pips profit
    
    # Time-based exit
    time_exit_enabled: bool = True
    time_exit_bars: int = 20  # Exit after N bars if no profit
    
    # Minimum R/R
    min_rr_ratio: float = 1.5


@dataclass
class PositionExit:
    """Tracks exit parameters for a position"""
    trade_id: str
    entry_price: float
    direction: int  # 1=long, -1=short
    size: float
    
    # Initial levels
    initial_stop_loss: float
    initial_take_profit: float
    
    # Dynamic levels
    current_stop_loss: float
    current_take_profit: float
    trailing_stop_activated: bool = False
    
    # Partial close tracking
    partial_close_done: bool = False
    remaining_size: float = 0.0
    
    # Entry tracking
    entry_bar: int = 0
    highest_profit_pips: float = 0.0
    lowest_profit_pips: float = 0.0
    
    # Exit
    exit_type: Optional[ExitType] = None
    exit_price: Optional[float] = None
    exit_bar: Optional[int] = None
    pnl: float = 0.0


class SmartExitManager:
    """
    Manages intelligent trade exits
    
    Features:
    - Trailing stops that activate after profit
    - Partial closes at multiple targets
    - Auto-move to breakeven
    - Time-based exits
    - Signal reversal exits
    """
    
    def __init__(self, config: ExitConfig = None):
        self.config = config or ExitConfig()
        self.active_exits: Dict[str, PositionExit] = {}
        self.closed_exits: List[PositionExit] = []
        
    def add_position(self, trade_id: str, entry_price: float, 
                     direction: int, size: float,
                     stop_loss: float, take_profit: float,
                    entry_bar: int = 0) -> PositionExit:
        """Add a new position to track"""
        exit_info = PositionExit(
            trade_id=trade_id,
            entry_price=entry_price,
            direction=direction,
            size=size,
            initial_stop_loss=stop_loss,
            initial_take_profit=take_profit,
            current_stop_loss=stop_loss,
            current_take_profit=take_profit,
            remaining_size=size,
            entry_bar=entry_bar
        )
        
        self.active_exits[trade_id] = exit_info
        
        logger.debug(f"Added position {trade_id} @ {entry_price:.5f}")
        
        return exit_info
    
    def update(self, trade_id: str, current_price: float, 
               current_bar: int, df: pd.DataFrame = None) -> Dict:
        """
        Update position exits based on current price
        
        Returns:
            Dict with exit actions
        """
        if trade_id not in self.active_exits:
            return {'action': 'none'}
        
        position = self.active_exits[trade_id]
        actions = []
        
        # Calculate current profit in pips
        pip_value = 0.0001
        if position.direction > 0:
            profit_pips = (current_price - position.entry_price) / pip_value
        else:
            profit_pips = (position.entry_price - current_price) / pip_value
        
        # Track highest/lowest profit
        if profit_pips > position.highest_profit_pips:
            position.highest_profit_pips = profit_pips
        if profit_pips < position.lowest_profit_pips:
            position.lowest_profit_pips = profit_pips
        
        # Check for full exit
        exit_action = self._check_full_exit(position, current_price, current_bar)
        if exit_action:
            return exit_action
        
        # Update trailing stop
        if self.config.trailing_stop_enabled:
            trailing_action = self._update_trailing_stop(
                position, current_price, profit_pips
            )
            if trailing_action:
                actions.append(trailing_action)
        
        # Check breakeven
        if self.config.breakeven_enabled:
            be_action = self._check_breakeven(
                position, current_price, profit_pips
            )
            if be_action:
                actions.append(be_action)
        
        # Check partial close
        if self.config.partial_close_enabled:
            partial_action = self._check_partial_close(
                position, current_price, profit_pips
            )
            if partial_action:
                actions.append(partial_action)
        
        return {
            'action': 'update',
            'trade_id': trade_id,
            'current_profit_pips': profit_pips,
            'current_stop_loss': position.current_stop_loss,
            'actions': actions
        }
    
    def _check_full_exit(self, position: PositionExit, current_price: float,
                        current_bar: int) -> Optional[Dict]:
        """Check if position should be fully exited"""
        pip_value = 0.0001
        
        # Stop loss hit
        if position.direction > 0 and current_price <= position.current_stop_loss:
            return self._create_exit(position, current_price, current_bar, 
                                    ExitType.STOP_LOSS)
        elif position.direction < 0 and current_price >= position.current_stop_loss:
            return self._create_exit(position, current_price, current_bar,
                                    ExitType.STOP_LOSS)
        
        # Take profit hit
        if position.direction > 0 and current_price >= position.current_take_profit:
            return self._create_exit(position, current_price, current_bar,
                                    ExitType.TAKE_PROFIT)
        elif position.direction < 0 and current_price <= position.current_take_profit:
            return self._create_exit(position, current_price, current_bar,
                                    ExitType.TAKE_PROFIT)
        
        # Time-based exit
        if self.config.time_exit_enabled:
            bars_held = current_bar - position.entry_bar
            if bars_held >= self.config.time_exit_bars:
                # Only exit if no profit
                if position.direction > 0:
                    profit = current_price - position.entry_price
                else:
                    profit = position.entry_price - current_price
                
                if profit <= 0:
                    return self._create_exit(position, current_price, current_bar,
                                            ExitType.TIME_EXIT)
        
        return None
    
    def _create_exit(self, position: PositionExit, exit_price: float,
                    current_bar: int, exit_type: ExitType) -> Dict:
        """Create exit record"""
        pip_value = 0.0001
        
        if position.direction > 0:
            pnl = (exit_price - position.entry_price) * position.remaining_size
        else:
            pnl = (position.entry_price - exit_price) * position.remaining_size
        
        position.exit_type = exit_type
        position.exit_price = exit_price
        position.exit_bar = current_bar
        position.pnl = pnl
        
        # Move to closed
        self.closed_exits.append(position)
        del self.active_exits[position.trade_id]
        
        logger.info(f"Exit {position.trade_id}: {exit_type.value} @ {exit_price:.5f} | PnL: {pnl:.2f}")
        
        return {
            'action': 'exit',
            'trade_id': position.trade_id,
            'exit_type': exit_type.value,
            'exit_price': exit_price,
            'pnl': pnl,
            'size': position.remaining_size
        }
    
    def _update_trailing_stop(self, position: PositionExit, current_price: float,
                             profit_pips: float) -> Optional[Dict]:
        """Update trailing stop if activated"""
        pip_value = 0.0001
        
        # Check if trailing stop should activate
        if not position.trailing_stop_activated:
            if profit_pips >= self.config.trailing_activation_pips:
                position.trailing_stop_activated = True
                
                # Set initial trailing stop
                if position.direction > 0:
                    position.current_stop_loss = current_price - (self.config.trailing_stop_pips * pip_value)
                else:
                    position.current_stop_loss = current_price + (self.config.trailing_stop_pips * pip_value)
                
                return {
                    'action': 'trailing_activated',
                    'trade_id': position.trade_id,
                    'new_stop_loss': position.current_stop_loss
                }
        
        # Update trailing stop (only move in profitable direction)
        if position.trailing_stop_activated:
            if position.direction > 0:
                new_sl = current_price - (self.config.trailing_stop_pips * pip_value)
                if new_sl > position.current_stop_loss:
                    position.current_stop_loss = new_sl
                    return {
                        'action': 'trailing_updated',
                        'trade_id': position.trade_id,
                        'new_stop_loss': position.current_stop_loss
                    }
            else:
                new_sl = current_price + (self.config.trailing_stop_pips * pip_value)
                if new_sl < position.current_stop_loss:
                    position.current_stop_loss = new_sl
                    return {
                        'action': 'trailing_updated',
                        'trade_id': position.trade_id,
                        'new_stop_loss': position.current_stop_loss
                    }
        
        return None
    
    def _check_breakeven(self, position: PositionExit, current_price: float,
                        profit_pips: float) -> Optional[Dict]:
        """Move stop loss to breakeven"""
        pip_value = 0.0001
        
        # Only move to BE if not already trailing
        if position.trailing_stop_activated:
            return None
        
        if profit_pips >= self.config.breakeven_activation_pips:
            # Check if SL is still at initial level
            if position.current_stop_loss == position.initial_stop_loss:
                # Move to breakeven (entry price)
                if position.direction > 0:
                    position.current_stop_loss = position.entry_price + (2 * pip_value)  # Small buffer
                else:
                    position.current_stop_loss = position.entry_price - (2 * pip_value)
                
                return {
                    'action': 'breakeven',
                    'trade_id': position.trade_id,
                    'new_stop_loss': position.current_stop_loss
                }
        
        return None
    
    def _check_partial_close(self, position: PositionExit, current_price: float,
                            profit_pips: float) -> Optional[Dict]:
        """Check if partial close should be executed"""
        if position.partial_close_done:
            return None
        
        if profit_pips >= self.config.partial_close_tp_pips:
            close_size = position.remaining_size * self.config.partial_close_pct
            close_size = round(close_size / 100) * 100  # Round to 100 units
            
            if close_size < 100:
                close_size = 100
            
            # Can't close more than remaining
            if close_size >= position.remaining_size:
                return None
            
            position.partial_close_done = True
            position.remaining_size -= close_size
            
            # Calculate realized PnL from partial close
            pip_value = 0.0001
            if position.direction > 0:
                partial_pnl = (current_price - position.entry_price) * close_size
            else:
                partial_pnl = (position.entry_price - current_price) * close_size
            
            return {
                'action': 'partial_close',
                'trade_id': position.trade_id,
                'close_size': close_size,
                'close_price': current_price,
                'partial_pnl': partial_pnl,
                'remaining_size': position.remaining_size
            }
        
        return None
    
    def get_position_info(self, trade_id: str) -> Optional[Dict]:
        """Get current position information"""
        if trade_id not in self.active_exits:
            return None
        
        position = self.active_exits[trade_id]
        return {
            'trade_id': trade_id,
            'entry_price': position.entry_price,
            'direction': 'long' if position.direction > 0 else 'short',
            'size': position.remaining_size,
            'current_stop_loss': position.current_stop_loss,
            'current_take_profit': position.current_take_profit,
            'trailing_active': position.trailing_stop_activated,
            'partial_close_done': position.partial_close_done,
            'highest_profit_pips': position.highest_profit_pips,
            'lowest_profit_pips': position.lowest_profit_pips
        }
    
    def get_statistics(self) -> Dict:
        """Get exit statistics"""
        if not self.closed_exits:
            return {}
        
        total_trades = len(self.closed_exits)
        
        # Count by exit type
        exit_types = {}
        for exit_info in self.closed_exits:
            et = exit_info.exit_type.value if exit_info.exit_type else 'unknown'
            exit_types[et] = exit_types.get(et, 0) + 1
        
        # PnL stats
        total_pnl = sum(e.pnl for e in self.closed_exits)
        winning_trades = sum(1 for e in self.closed_exits if e.pnl > 0)
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'win_rate': winning_trades / total_trades * 100 if total_trades > 0 else 0,
            'total_pnl': total_pnl,
            'exit_types': exit_types,
            'avg_profit': total_pnl / winning_trades if winning_trades > 0 else 0,
            'avg_loss': total_pnl / (total_trades - winning_trades) if (total_trades - winning_trades) > 0 else 0
        }
