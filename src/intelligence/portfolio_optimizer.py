"""
Portfolio Optimizer
Correlation analysis, risk budgeting, and position management
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger
from dataclasses import dataclass


@dataclass
class PortfolioConfig:
    """Portfolio risk configuration"""
    max_total_risk: float = 3.0  # Max 3% of capital at risk
    max_correlation: float = 0.7  # Max correlation between positions
    max_positions: int = 5
    risk_per_trade: float = 1.0  # Default 1% risk per trade
    max_sector_exposure: float = 0.5  # Max 50% in correlated pairs


@dataclass
class Position:
    """Represents an open position"""
    pair: str
    direction: int  # 1=long, -1=short
    size: float
    entry_price: float
    risk_amount: float  # Amount at risk in account currency


class PortfolioOptimizer:
    """
    Manages portfolio-level risk and position sizing
    
    Features:
    - Correlation matrix analysis
    - Risk budgeting across positions
    - Position sizing based on portfolio context
    - Exposure limits by currency/sector
    """
    
    def __init__(self, config: PortfolioConfig = None):
        self.config = config or PortfolioConfig()
        self.positions: Dict[str, Position] = {}
        self.correlation_matrix: Optional[pd.DataFrame] = None
        self.currency_exposure: Dict[str, float] = {}
        
        # Forex pair to currency mapping
        self.pair_currencies = {
            'EUR/USD': ('EUR', 'USD'),
            'GBP/USD': ('GBP', 'USD'),
            'USD/JPY': ('USD', 'JPY'),
            'AUD/USD': ('AUD', 'USD'),
            'USD/CAD': ('USD', 'CAD'),
            'NZD/USD': ('NZD', 'USD'),
            'EUR/GBP': ('EUR', 'GBP'),
            'EUR/JPY': ('EUR', 'JPY'),
            'GBP/JPY': ('GBP', 'JPY'),
        }
    
    def can_open_position(self, pair: str, direction: int, 
                         risk_amount: float, capital: float) -> Tuple[bool, str]:
        """
        Check if a new position can be opened based on portfolio constraints
        
        Returns:
            Tuple of (allowed, reason)
        """
        # Check max positions
        if len(self.positions) >= self.config.max_positions:
            return False, f"Max positions ({self.config.max_positions}) reached"
        
        # Check total risk
        total_risk = self._calculate_total_risk() + risk_amount
        max_risk_amount = capital * (self.config.max_total_risk / 100)
        
        if total_risk > max_risk_amount:
            return False, f"Total risk ({total_risk:.2f}) exceeds limit ({max_risk_amount:.2f})"
        
        # Check correlation with existing positions
        correlation_check = self._check_correlation(pair, direction)
        if not correlation_check[0]:
            return False, correlation_check[1]
        
        # Check currency exposure
        exposure_check = self._check_currency_exposure(pair, direction, capital)
        if not exposure_check[0]:
            return False, exposure_check[1]
        
        # Check if already have position in this pair
        if pair in self.positions:
            return False, f"Already have position in {pair}"
        
        return True, "OK"
    
    def add_position(self, pair: str, direction: int, size: float,
                    entry_price: float, risk_amount: float):
        """Add a position to the portfolio"""
        position = Position(
            pair=pair,
            direction=direction,
            size=size,
            entry_price=entry_price,
            risk_amount=risk_amount
        )
        
        self.positions[pair] = position
        self._update_currency_exposure(pair, direction, size)
        
        logger.debug(f"Added position: {direction > 0 and 'LONG' or 'SHORT'} {pair} x {size}")
    
    def remove_position(self, pair: str):
        """Remove a position from the portfolio"""
        if pair in self.positions:
            position = self.positions[pair]
            self._update_currency_exposure(pair, position.direction, -position.size)
            del self.positions[pair]
            logger.debug(f"Removed position: {pair}")
    
    def calculate_optimal_size(self, pair: str, direction: int,
                              capital: float, base_risk_pct: float = 1.0,
                              confidence: float = 1.0) -> float:
        """
        Calculate optimal position size based on portfolio context
        
        Args:
            pair: Currency pair
            direction: 1=long, -1=short
            capital: Account capital
            base_risk_pct: Base risk percentage
            confidence: Signal confidence (0-1)
            
        Returns:
            Optimal position size
        """
        # Base risk amount
        base_risk = capital * (base_risk_pct / 100)
        
        # Adjust for confidence
        confidence_adjusted_risk = base_risk * confidence
        
        # Check available risk budget
        total_risk = self._calculate_total_risk()
        max_risk = capital * (self.config.max_total_risk / 100)
        available_risk = max_risk - total_risk
        
        # Use minimum of confidence-adjusted and available
        final_risk = min(confidence_adjusted_risk, available_risk)
        
        # Reduce size if high correlation with existing positions
        correlation_penalty = self._get_correlation_penalty(pair)
        final_risk *= correlation_penalty
        
        # Convert risk to position size (simplified for Forex)
        pip_value = 0.0001
        stop_loss_pips = 50  # Default
        size = final_risk / (stop_loss_pips * pip_value)
        
        # Round to nearest 100
        size = round(size / 100) * 100
        
        return max(0, size)
    
    def update_correlation_matrix(self, price_data: Dict[str, pd.DataFrame]):
        """
        Update correlation matrix from price data
        
        Args:
            price_data: Dict of {pair: DataFrame with 'close' column}
        """
        if len(price_data) < 2:
            return
        
        # Get returns for each pair
        returns_data = {}
        for pair, df in price_data.items():
            if len(df) < 20:
                continue
            returns_data[pair] = df['close'].pct_change() * 100
        
        # Create returns DataFrame
        returns_df = pd.DataFrame(returns_data)
        returns_df = returns_df.dropna()
        
        # Calculate correlation matrix
        self.correlation_matrix = returns_df.corr()
        
        logger.debug("Correlation matrix updated")
    
    def get_correlation(self, pair1: str, pair2: str) -> float:
        """Get correlation between two pairs"""
        if self.correlation_matrix is None:
            return 0.0
        
        if pair1 not in self.correlation_matrix.columns or \
           pair2 not in self.correlation_matrix.columns:
            return 0.0
        
        return self.correlation_matrix.loc[pair1, pair2]
    
    def get_portfolio_summary(self, capital: float) -> Dict:
        """Get portfolio summary"""
        total_risk = self._calculate_total_risk()
        
        # Calculate unrealized PnL
        total_unrealized = 0.0
        for pair, position in self.positions.items():
            # Would need current price to calculate
            pass
        
        # Currency exposure
        exposure_summary = {}
        for currency, exposure in self.currency_exposure.items():
            exposure_pct = (exposure / capital) * 100 if capital > 0 else 0
            exposure_summary[currency] = {
                'net_exposure': exposure,
                'percentage': exposure_pct
            }
        
        return {
            'total_positions': len(self.positions),
            'max_positions': self.config.max_positions,
            'total_risk': total_risk,
            'max_risk': capital * (self.config.max_total_risk / 100),
            'risk_utilization': (total_risk / (capital * self.config.max_total_risk / 100)) * 100 if capital > 0 else 0,
            'currency_exposure': exposure_summary,
            'positions': [
                {
                    'pair': p.pair,
                    'direction': 'long' if p.direction > 0 else 'short',
                    'size': p.size,
                    'risk': p.risk_amount
                }
                for p in self.positions.values()
            ]
        }
    
    def _calculate_total_risk(self) -> float:
        """Calculate total risk from open positions"""
        return sum(p.risk_amount for p in self.positions.values())
    
    def _check_correlation(self, pair: str, direction: int) -> Tuple[bool, str]:
        """Check correlation with existing positions"""
        if self.correlation_matrix is None or len(self.positions) == 0:
            return True, "OK"
        
        for existing_pair, position in self.positions.items():
            corr = self.get_correlation(pair, existing_pair)
            
            # Same direction + high correlation = reject
            if corr > self.config.max_correlation and direction == position.direction:
                return False, f"High correlation ({corr:.2f}) with {existing_pair}"
            
            # Opposite direction + high negative correlation = reject
            if corr < -self.config.max_correlation and direction != position.direction:
                return False, f"High negative correlation ({corr:.2f}) with {existing_pair}"
        
        return True, "OK"
    
    def _check_currency_exposure(self, pair: str, direction: int,
                                capital: float) -> Tuple[bool, str]:
        """Check currency exposure limits"""
        if pair not in self.pair_currencies:
            return True, "OK"
        
        base, quote = self.pair_currencies[pair]
        max_exposure = capital * self.config.max_sector_exposure
        
        # Check base currency
        base_exposure = abs(self.currency_exposure.get(base, 0))
        if base_exposure > max_exposure:
            return False, f"Max {base} exposure reached"
        
        # Check quote currency
        quote_exposure = abs(self.currency_exposure.get(quote, 0))
        if quote_exposure > max_exposure:
            return False, f"Max {quote} exposure reached"
        
        return True, "OK"
    
    def _get_correlation_penalty(self, pair: str) -> float:
        """Get position size penalty based on correlation"""
        if len(self.positions) == 0 or self.correlation_matrix is None:
            return 1.0
        
        max_corr = 0.0
        for existing_pair in self.positions.keys():
            corr = abs(self.get_correlation(pair, existing_pair))
            max_corr = max(max_corr, corr)
        
        # Reduce size by correlation factor
        return 1.0 - (max_corr * 0.5)  # Max 50% reduction
    
    def _update_currency_exposure(self, pair: str, direction: int, size: float):
        """Update currency exposure after position change"""
        if pair not in self.pair_currencies:
            return
        
        base, quote = self.pair_currencies[pair]
        
        # Long EUR/USD = Long EUR, Short USD
        # Short EUR/USD = Short EUR, Long USD
        
        if direction > 0:
            self.currency_exposure[base] = self.currency_exposure.get(base, 0) + size
            self.currency_exposure[quote] = self.currency_exposure.get(quote, 0) - size
        else:
            self.currency_exposure[base] = self.currency_exposure.get(base, 0) - size
            self.currency_exposure[quote] = self.currency_exposure.get(quote, 0) + size
