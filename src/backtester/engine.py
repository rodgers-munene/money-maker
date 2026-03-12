"""
Backtesting Engine
Test trading strategies on historical data
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from loguru import logger
from dataclasses import dataclass, field

from ..strategies.manager import StrategyManager
from ..risk.management import RiskManager
from ..utils.indicators import add_indicators


@dataclass
class Trade:
    """Represents a single trade"""
    entry_time: datetime
    entry_price: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    direction: int = 1  # 1: long, -1: short
    size: float = 0.0
    pnl: float = 0.0
    pnl_percent: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    metadata: Dict = field(default_factory=dict)


class Backtester:
    """
    Backtesting engine for Forex trading strategies
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.initial_capital = config.get('backtest', {}).get('initial_capital', 10000)
        self.commission = config.get('backtest', {}).get('commission', 0.0001)
        self.slippage = config.get('backtest', {}).get('slippage', 1)  # pips
        
        self.strategy_manager = StrategyManager(config)
        self.risk_manager = RiskManager(config)
        
        self.capital = self.initial_capital
        self.positions: Dict[str, Trade] = {}
        self.closed_trades: List[Trade] = []
        self.equity_curve: List[float] = []
        self.results: Dict = {}
        
    def run(self, df: pd.DataFrame, pair: str) -> Dict:
        """
        Run backtest on historical data
        
        Args:
            df: DataFrame with OHLCV data
            pair: Currency pair name
            
        Returns:
            Dictionary with backtest results
        """
        logger.info(f"Starting backtest for {pair}")
        
        # Reset state
        self.capital = self.initial_capital
        self.positions = {}
        self.closed_trades = []
        self.equity_curve = []
        
        # Add indicators
        df = add_indicators(df)
        
        # Remove NaN rows
        df = df.dropna()
        
        if len(df) == 0:
            logger.error("No data available after adding indicators")
            return self._empty_results()
        
        logger.info(f"Running backtest on {len(df)} bars")
        
        # Iterate through data
        for i in range(len(df)):
            current_idx = i
            current_bar = df.iloc[i]
            
            # Check for existing position exits
            self._check_exits(pair, current_bar)
            
            # Check for new entries (only if no position and have signals)
            if pair not in self.positions:
                # Use data up to current point for signal generation
                historical_df = df.iloc[:current_idx+1]
                signal = self.strategy_manager.analyze(historical_df)
                
                if signal['signal'] != 0 and signal['confidence'] > 0.3:
                    self._enter_trade(pair, current_bar, signal)
            
            # Record equity
            current_equity = self._calculate_equity(pair, current_bar)
            self.equity_curve.append(current_equity)
        
        # Close any remaining positions at the end
        self._close_all_positions(df.iloc[-1])
        
        # Calculate results
        self.results = self._calculate_results(pair)
        
        return self.results
    
    def _enter_trade(self, pair: str, bar: pd.Series, signal: Dict):
        """Enter a new trade"""
        direction = signal['signal']
        price = bar['close']
        
        # Apply slippage
        if direction > 0:
            entry_price = price + (self.slippage * 0.0001)
        else:
            entry_price = price - (self.slippage * 0.0001)
        
        # Calculate position size based on risk
        risk_config = self.config.get('risk', {})
        risk_percent = risk_config.get('risk_percent', 1.0) / 100
        stop_loss_pips = risk_config.get('stop_loss_pips', 50)
        
        # Risk amount in account currency
        risk_amount = self.capital * risk_percent
        
        # Position size (simplified for Forex)
        pip_value = 0.0001  # Standard pip value per unit
        position_size = risk_amount / (stop_loss_pips * pip_value)
        
        # Calculate stop loss and take profit
        if direction > 0:
            stop_loss = entry_price - (stop_loss_pips * 0.0001)
            take_profit = entry_price + (risk_config.get('take_profit_pips', 100) * 0.0001)
        else:
            stop_loss = entry_price + (stop_loss_pips * 0.0001)
            take_profit = entry_price - (risk_config.get('take_profit_pips', 100) * 0.0001)
        
        # Create trade
        trade = Trade(
            entry_time=bar.name,
            entry_price=entry_price,
            direction=direction,
            size=position_size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            metadata=signal
        )
        
        self.positions[pair] = trade
        
        logger.info(f"Entered {direction > 0 and 'LONG' or 'SHORT'} on {pair} "
                   f"@ {entry_price:.5f} | SL: {stop_loss:.5f} | TP: {take_profit:.5f}")
    
    def _check_exits(self, pair: str, bar: pd.Series):
        """Check if existing position should be exited"""
        if pair not in self.positions:
            return
        
        trade = self.positions[pair]
        high = bar['high']
        low = bar['low']
        close = bar['close']
        
        exit_reason = None
        exit_price = close
        
        # Check stop loss
        if trade.direction > 0 and low <= trade.stop_loss:
            exit_price = trade.stop_loss
            exit_reason = 'stop_loss'
        elif trade.direction < 0 and high >= trade.stop_loss:
            exit_price = trade.stop_loss
            exit_reason = 'stop_loss'
        
        # Check take profit
        elif trade.direction > 0 and high >= trade.take_profit:
            exit_price = trade.take_profit
            exit_reason = 'take_profit'
        elif trade.direction < 0 and low <= trade.take_profit:
            exit_price = trade.take_profit
            exit_reason = 'take_profit'
        
        # Check signal reversal
        if exit_reason is None:
            # Simple exit on signal reversal could be added here
            pass
        
        if exit_reason:
            self._exit_trade(pair, exit_price, bar.name, exit_reason)
    
    def _exit_trade(self, pair: str, exit_price: float, exit_time: datetime, reason: str):
        """Exit a trade"""
        trade = self.positions.pop(pair)
        trade.exit_price = exit_price
        trade.exit_time = exit_time
        
        # Calculate PnL
        if trade.direction > 0:
            pnl = (exit_price - trade.entry_price) * trade.size
        else:
            pnl = (trade.entry_price - exit_price) * trade.size
        
        # Subtract commission
        commission = trade.size * self.commission
        pnl -= commission
        
        trade.pnl = pnl
        trade.pnl_percent = (pnl / self.capital) * 100
        trade.metadata['exit_reason'] = reason
        
        # Update capital
        self.capital += pnl
        
        self.closed_trades.append(trade)
        
        logger.info(f"Exited {pair} @ {exit_price:.5f} | PnL: {pnl:.2f} ({reason})")
    
    def _close_all_positions(self, bar: pd.Series):
        """Close all open positions"""
        for pair in list(self.positions.keys()):
            self._exit_trade(pair, bar['close'], bar.name, 'end_of_data')
    
    def _calculate_equity(self, pair: str, bar: pd.Series) -> float:
        """Calculate current equity"""
        equity = self.capital
        
        # Add unrealized PnL from open positions
        for p, trade in self.positions.items():
            if trade.direction > 0:
                unrealized = (bar['close'] - trade.entry_price) * trade.size
            else:
                unrealized = (trade.entry_price - bar['close']) * trade.size
            equity += unrealized
        
        return equity
    
    def _calculate_results(self, pair: str) -> Dict:
        """Calculate backtest statistics"""
        if len(self.closed_trades) == 0:
            return self._empty_results()
        
        # Basic stats
        total_trades = len(self.closed_trades)
        winning_trades = sum(1 for t in self.closed_trades if t.pnl > 0)
        losing_trades = sum(1 for t in self.closed_trades if t.pnl <= 0)
        win_rate = winning_trades / total_trades * 100
        
        # PnL stats
        total_pnl = sum(t.pnl for t in self.closed_trades)
        total_pnl_percent = (total_pnl / self.initial_capital) * 100
        
        # Profit factor
        gross_profit = sum(t.pnl for t in self.closed_trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self.closed_trades if t.pnl < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Drawdown
        equity_series = pd.Series(self.equity_curve)
        running_max = equity_series.expanding().max()
        drawdown = (equity_series - running_max) / running_max * 100
        max_drawdown = drawdown.min()
        
        # Sharpe ratio (simplified)
        returns = equity_series.pct_change().dropna()
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if len(returns) > 0 and returns.std() > 0 else 0
        
        # Average trade
        avg_pnl = total_pnl / total_trades
        avg_winner = gross_profit / winning_trades if winning_trades > 0 else 0
        avg_loser = gross_loss / losing_trades if losing_trades > 0 else 0
        
        # Final capital
        final_capital = self.initial_capital + total_pnl
        
        results = {
            'pair': pair,
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': round(win_rate, 2),
            'total_pnl': round(total_pnl, 2),
            'total_pnl_percent': round(total_pnl_percent, 2),
            'profit_factor': round(profit_factor, 2),
            'max_drawdown': round(max_drawdown, 2),
            'sharpe_ratio': round(sharpe, 2),
            'average_pnl': round(avg_pnl, 2),
            'average_winner': round(avg_winner, 2),
            'average_loser': round(avg_loser, 2),
            'initial_capital': self.initial_capital,
            'final_capital': round(final_capital, 2),
            'equity_curve': self.equity_curve,
            'trades': [
                {
                    'entry_time': t.entry_time,
                    'exit_time': t.exit_time,
                    'entry_price': t.entry_price,
                    'exit_price': t.exit_price,
                    'direction': 'long' if t.direction > 0 else 'short',
                    'pnl': round(t.pnl, 2),
                    'exit_reason': t.metadata.get('exit_reason', 'unknown')
                }
                for t in self.closed_trades
            ]
        }
        
        # Print summary
        self._print_summary(results)
        
        return results
    
    def _empty_results(self) -> Dict:
        """Return empty results dictionary"""
        return {
            'total_trades': 0,
            'win_rate': 0,
            'total_pnl': 0,
            'total_pnl_percent': 0,
            'profit_factor': 0,
            'max_drawdown': 0,
            'sharpe_ratio': 0,
            'final_capital': self.initial_capital
        }
    
    def _print_summary(self, results: Dict):
        """Print backtest summary"""
        logger.info("=" * 50)
        logger.info("BACKTEST RESULTS")
        logger.info("=" * 50)
        logger.info(f"Pair: {results['pair']}")
        logger.info(f"Total Trades: {results['total_trades']}")
        logger.info(f"Win Rate: {results['win_rate']}%")
        logger.info(f"Profit Factor: {results['profit_factor']}")
        logger.info(f"Total PnL: {results['total_pnl']} ({results['total_pnl_percent']}%)")
        logger.info(f"Max Drawdown: {results['max_drawdown']}%")
        logger.info(f"Sharpe Ratio: {results['sharpe_ratio']}")
        logger.info(f"Initial Capital: {results['initial_capital']}")
        logger.info(f"Final Capital: {results['final_capital']}")
        logger.info("=" * 50)
