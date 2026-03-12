"""
Execution Engine
Handles order execution for paper and live trading
"""

import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional
from loguru import logger
from dataclasses import dataclass, field
from enum import Enum


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    """Represents a trading order"""
    id: str
    pair: str
    side: OrderSide
    type: OrderType
    size: float
    price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.now)
    status: str = "pending"
    fill_price: Optional[float] = None
    fill_time: Optional[datetime] = None


@dataclass
class Position:
    """Represents an open position"""
    pair: str
    direction: int  # 1: long, -1: short
    size: float
    entry_price: float
    entry_time: datetime
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    unrealized_pnl: float = 0.0


class ExecutionEngine:
    """
    Handles order execution for paper and live trading
    """
    
    def __init__(self, config: Dict, mode: str = "paper"):
        self.config = config
        self.mode = mode  # paper or live
        self.api_config = config.get('api', {})
        
        # State
        self.orders: List[Order] = []
        self.positions: Dict[str, Position] = {}
        self.order_history: List[Order] = []
        self.trade_history: List[Dict] = []
        
        # Account info (paper trading)
        self.capital = config.get('backtest', {}).get('initial_capital', 10000)
        self.initial_capital = self.capital
        
        # Slippage and commission
        self.slippage_pips = config.get('backtest', {}).get('slippage', 1)
        self.commission = config.get('backtest', {}).get('commission', 0.0001)
        
        logger.info(f"Execution Engine initialized in {mode} mode")
    
    def execute_signal(self, signal: Dict, df: pd.DataFrame, pair: str) -> Optional[Order]:
        """
        Execute a trading signal
        
        Args:
            signal: Signal dictionary from strategy manager
            df: Current market data
            pair: Currency pair
            
        Returns:
            Executed order or None
        """
        if signal['signal'] == 0:
            return None
        
        # Get current price
        current_price = df['close'].iloc[-1]
        
        # Determine side
        side = OrderSide.BUY if signal['signal'] > 0 else OrderSide.SELL
        direction = 1 if signal['signal'] > 0 else -1
        
        # Calculate position size (simplified)
        risk_config = self.config.get('risk', {})
        risk_percent = risk_config.get('risk_percent', 1.0) / 100
        stop_loss_pips = risk_config.get('stop_loss_pips', 50)
        take_profit_pips = risk_config.get('take_profit_pips', 100)
        
        # Risk amount
        risk_amount = self.capital * risk_percent
        pip_value = 0.0001
        size = risk_amount / (stop_loss_pips * pip_value)
        size = round(size / 100) * 100  # Round to 100 units
        
        # Calculate SL and TP
        if direction > 0:
            stop_loss = current_price - (stop_loss_pips * pip_value)
            take_profit = current_price + (take_profit_pips * pip_value)
        else:
            stop_loss = current_price + (stop_loss_pips * pip_value)
            take_profit = current_price - (take_profit_pips * pip_value)
        
        # Create order
        order_id = f"ORD-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        order = Order(
            id=order_id,
            pair=pair,
            side=side,
            type=OrderType.MARKET,
            size=size,
            stop_loss=stop_loss,
            take_profit=take_profit
        )
        
        # Execute order
        if self.mode == "paper":
            self._execute_paper_order(order, current_price)
        else:
            self._execute_live_order(order)
        
        return order
    
    def _execute_paper_order(self, order: Order, current_price: float):
        """Execute order in paper trading mode"""
        # Apply slippage
        if order.side == OrderSide.BUY:
            fill_price = current_price + (self.slippage_pips * 0.0001)
        else:
            fill_price = current_price - (self.slippage_pips * 0.0001)
        
        # Calculate commission
        commission = order.size * self.commission
        
        # Update order
        order.fill_price = fill_price
        order.fill_time = datetime.now()
        order.status = "filled"
        
        # Create or update position
        if order.pair in self.positions:
            # Close existing position
            self._close_position(order, fill_price, commission)
        else:
            # Open new position
            self._open_position(order, fill_price, commission)
        
        self.order_history.append(order)
        
        logger.info(f"[PAPER] {order.side.value.upper()} {order.pair} | "
                   f"Size: {order.size} | Fill: {fill_price:.5f} | "
                   f"SL: {order.stop_loss:.5f} | TP: {order.take_profit:.5f}")
    
    def _open_position(self, order: Order, fill_price: float, commission: float):
        """Open a new position"""
        # Deduct commission from capital
        self.capital -= commission
        
        direction = 1 if order.side == OrderSide.BUY else -1
        
        position = Position(
            pair=order.pair,
            direction=direction,
            size=order.size,
            entry_price=fill_price,
            entry_time=datetime.now(),
            stop_loss=order.stop_loss,
            take_profit=order.take_profit
        )
        
        self.positions[order.pair] = position
        
        # Record trade
        self.trade_history.append({
            'type': 'open',
            'order_id': order.id,
            'pair': order.pair,
            'direction': 'long' if direction > 0 else 'short',
            'size': order.size,
            'price': fill_price,
            'time': datetime.now()
        })
    
    def _close_position(self, order: Order, fill_price: float, commission: float):
        """Close an existing position"""
        position = self.positions.pop(order.pair)
        
        # Calculate PnL
        if position.direction > 0:
            pnl = (fill_price - position.entry_price) * position.size
        else:
            pnl = (position.entry_price - fill_price) * position.size
        
        # Subtract commission
        pnl -= commission
        
        # Update capital
        self.capital += pnl
        
        # Record trade
        self.trade_history.append({
            'type': 'close',
            'order_id': order.id,
            'pair': order.pair,
            'size': position.size,
            'entry_price': position.entry_price,
            'exit_price': fill_price,
            'pnl': pnl,
            'time': datetime.now()
        })
        
        logger.info(f"[PAPER] Closed {order.pair} | PnL: {pnl:.2f}")
    
    def _execute_live_order(self, order: Order):
        """Execute order in live trading mode"""
        # This would integrate with OANDA/FXCM API
        logger.warning("Live trading not yet implemented")
        logger.info(f"Would execute: {order.side.value} {order.pair} x {order.size}")
        
        # Placeholder: treat as paper order
        # In production, this would call the broker's API
        pass
    
    def check_position_exits(self, df: pd.DataFrame) -> List[str]:
        """
        Check if any positions should be exited (SL/TP hit)
        
        Returns:
            List of closed position pairs
        """
        closed = []
        
        for pair, position in list(self.positions.items()):
            if pair not in df.columns:
                continue
            
            bar = df[pair].iloc[-1] if isinstance(df[pair].iloc[-1], pd.Series) else df.iloc[-1]
            high = bar.get('high', bar['close'])
            low = bar.get('low', bar['close'])
            
            should_close = False
            exit_price = None
            reason = ""
            
            # Check stop loss
            if position.direction > 0 and position.stop_loss:
                if low <= position.stop_loss:
                    should_close = True
                    exit_price = position.stop_loss
                    reason = "stop_loss"
            
            elif position.direction < 0 and position.stop_loss:
                if high >= position.stop_loss:
                    should_close = True
                    exit_price = position.stop_loss
                    reason = "stop_loss"
            
            # Check take profit
            if position.direction > 0 and position.take_profit:
                if high >= position.take_profit:
                    should_close = True
                    exit_price = position.take_profit
                    reason = "take_profit"
            
            elif position.direction < 0 and position.take_profit:
                if low <= position.take_profit:
                    should_close = True
                    exit_price = position.take_profit
                    reason = "take_profit"
            
            if should_close and exit_price:
                # Create closing order
                order = Order(
                    id=f"CLOSE-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                    pair=pair,
                    side=OrderSide.SELL if position.direction > 0 else OrderSide.BUY,
                    type=OrderType.MARKET,
                    size=position.size
                )
                
                if self.mode == "paper":
                    self._close_paper_position(position, exit_price, reason)
                
                closed.append(pair)
        
        return closed
    
    def _close_paper_position(self, position: Position, exit_price: float, reason: str):
        """Close a paper position"""
        if position.direction > 0:
            pnl = (exit_price - position.entry_price) * position.size
        else:
            pnl = (position.entry_price - exit_price) * position.size
        
        self.capital += pnl
        
        del self.positions[position.pair]
        
        self.trade_history.append({
            'type': 'close',
            'pair': position.pair,
            'direction': 'long' if position.direction > 0 else 'short',
            'size': position.size,
            'entry_price': position.entry_price,
            'exit_price': exit_price,
            'pnl': pnl,
            'exit_reason': reason,
            'time': datetime.now()
        })
        
        logger.info(f"[PAPER] Closed {position.pair} @ {exit_price:.5f} | "
                   f"PnL: {pnl:.2f} ({reason})")
    
    def update_unrealized_pnl(self, prices: Dict[str, float]):
        """Update unrealized PnL for all positions"""
        for pair, position in self.positions.items():
            if pair in prices:
                current_price = prices[pair]
                
                if position.direction > 0:
                    position.unrealized_pnl = (current_price - position.entry_price) * position.size
                else:
                    position.unrealized_pnl = (position.entry_price - current_price) * position.size
    
    def get_account_summary(self) -> Dict:
        """Get account summary"""
        total_unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        
        return {
            'mode': self.mode,
            'initial_capital': self.initial_capital,
            'current_capital': round(self.capital, 2),
            'total_unrealized_pnl': round(total_unrealized, 2),
            'equity': round(self.capital + total_unrealized, 2),
            'open_positions': len(self.positions),
            'total_trades': len([t for t in self.trade_history if t['type'] == 'close']),
            'positions': [
                {
                    'pair': p.pair,
                    'direction': 'long' if p.direction > 0 else 'short',
                    'size': p.size,
                    'entry_price': p.entry_price,
                    'unrealized_pnl': round(p.unrealized_pnl, 2)
                }
                for p in self.positions.values()
            ]
        }
