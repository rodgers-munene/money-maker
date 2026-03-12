"""
Data Handler Module
Fetches and manages Forex market data from various sources
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List, Dict
from loguru import logger
import os


class DataHandler:
    """
    Handles fetching and caching of Forex market data
    Supports multiple data sources
    """
    
    def __init__(self, data_dir: str = "./data", cache_data: bool = True):
        self.data_dir = data_dir
        self.cache_data = cache_data
        self._ensure_data_dir()
        
        # Forex pair mappings for different APIs
        self.pair_mappings = {
            'EUR/USD': 'EURUSD',
            'GBP/USD': 'GBPUSD',
            'USD/JPY': 'USDJPY',
            'AUD/USD': 'AUDUSD',
            'USD/CAD': 'USDCAD',
            'NZD/USD': 'NZDUSD',
            'EUR/GBP': 'EURGBP',
            'EUR/JPY': 'EURJPY',
            'GBP/JPY': 'GBPJPY',
        }
        
    def _ensure_data_dir(self):
        """Ensure data directory exists"""
        os.makedirs(self.data_dir, exist_ok=True)
    
    def fetch_historical_data(self, pair: str, timeframe: str = '1h',
                             start_date: Optional[datetime] = None,
                             end_date: Optional[datetime] = None,
                             bars: int = 1000) -> pd.DataFrame:
        """
        Fetch historical data for a forex pair
        
        Args:
            pair: Currency pair (e.g., 'EUR/USD')
            timeframe: Timeframe (1m, 5m, 15m, 30m, 1h, 4h, 1d)
            start_date: Start date
            end_date: End date
            bars: Number of bars to fetch
            
        Returns:
            DataFrame with OHLCV data
        """
        # Try to load from cache first
        if self.cache_data:
            cached = self._load_from_cache(pair, timeframe)
            if cached is not None:
                logger.info(f"Loaded cached data for {pair}")
                return cached
        
        # Fetch from API
        logger.info(f"Fetching data for {pair} [{timeframe}]")
        df = self._fetch_from_api(pair, timeframe, start_date, end_date, bars)
        
        if df is not None and len(df) > 0:
            # Cache the data
            if self.cache_data:
                self._save_to_cache(df, pair, timeframe)
            
            logger.info(f"Fetched {len(df)} bars for {pair}")
        
        return df
    
    def _fetch_from_api(self, pair: str, timeframe: str,
                       start_date: Optional[datetime],
                       end_date: Optional[datetime],
                       bars: int) -> Optional[pd.DataFrame]:
        """
        Fetch data from API (simulated for now)
        In production, this would connect to OANDA, FXCM, etc.
        """
        try:
            # For demo/testing: generate realistic synthetic data
            return self._generate_synthetic_data(pair, timeframe, bars)
            
        except Exception as e:
            logger.error(f"Error fetching data for {pair}: {e}")
            return None
    
    def _generate_synthetic_data(self, pair: str, timeframe: str, 
                                 bars: int) -> pd.DataFrame:
        """
        Generate realistic synthetic Forex data for testing
        Uses geometric Brownian motion with realistic parameters
        """
        np.random.seed(42)  # For reproducibility
        
        # Base prices for major pairs
        base_prices = {
            'EUR/USD': 1.0800,
            'GBP/USD': 1.2700,
            'USD/JPY': 148.00,
            'AUD/USD': 0.6600,
            'USD/CAD': 1.3500,
            'NZD/USD': 0.6200,
        }
        
        # Volatility by timeframe (daily volatility scaled)
        timeframe_vol = {
            '1m': 0.0001,
            '5m': 0.0002,
            '15m': 0.0003,
            '30m': 0.0004,
            '1h': 0.0005,
            '4h': 0.001,
            '1d': 0.005,
        }
        
        base_price = base_prices.get(pair, 1.0)
        vol = timeframe_vol.get(timeframe, 0.0005)
        
        # Generate returns using geometric Brownian motion
        dt = 1 / bars
        returns = np.random.normal(0, vol, bars)
        
        # Add some trending behavior
        trend = np.sin(np.linspace(0, 4 * np.pi, bars)) * vol * 0.5
        returns = returns + trend
        
        # Calculate cumulative price
        prices = base_price * np.exp(np.cumsum(returns))
        
        # Generate OHLC from prices
        df = pd.DataFrame({'close': prices})
        df['open'] = prices * (1 + np.random.normal(0, vol/2, bars))
        df['high'] = df[['open', 'close']].max(axis=1) * (1 + np.abs(np.random.normal(0, vol/2, bars)))
        df['low'] = df[['open', 'close']].min(axis=1) * (1 - np.abs(np.random.normal(0, vol/2, bars)))
        
        # Reorder OHLC
        df = df[['open', 'high', 'low', 'close']]
        
        # Add realistic volume
        df['volume'] = np.random.randint(100, 1000, bars).astype(float)
        
        # Create datetime index
        end_date = datetime.now()
        freq_map = {
            '1m': '1min',
            '5m': '5min',
            '15m': '15min',
            '30m': '30min',
            '1h': '1h',
            '4h': '4h',
            '1d': '1D'
        }
        freq = freq_map.get(timeframe, '1h')

        df.index = pd.date_range(end=end_date, periods=bars, freq=freq)
        df.index.name = 'timestamp'
        
        return df
    
    def _load_from_cache(self, pair: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Load data from cache file"""
        cache_file = self._get_cache_path(pair, timeframe)
        
        if os.path.exists(cache_file):
            try:
                df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                return df
            except Exception as e:
                logger.warning(f"Error loading cache: {e}")
        
        return None
    
    def _save_to_cache(self, df: pd.DataFrame, pair: str, timeframe: str):
        """Save data to cache file"""
        cache_file = self._get_cache_path(pair, timeframe)
        
        try:
            df.to_csv(cache_file)
            logger.debug(f"Cached data to {cache_file}")
        except Exception as e:
            logger.warning(f"Error saving cache: {e}")
    
    def _get_cache_path(self, pair: str, timeframe: str) -> str:
        """Get cache file path for a pair"""
        safe_pair = pair.replace('/', '_')
        return os.path.join(self.data_dir, f"{safe_pair}_{timeframe}.csv")
    
    def get_latest_price(self, pair: str) -> Optional[float]:
        """Get the latest price for a pair"""
        df = self.fetch_historical_data(pair, bars=10)
        if df is not None and len(df) > 0:
            return df['close'].iloc[-1]
        return None
    
    def refresh_data(self, pair: str, timeframe: str):
        """Force refresh of data (clear cache and refetch)"""
        cache_file = self._get_cache_path(pair, timeframe)
        if os.path.exists(cache_file):
            os.remove(cache_file)
            logger.info(f"Cleared cache for {pair}")


class LiveDataHandler(DataHandler):
    """
    Extended DataHandler for live data streaming
    """
    
    def __init__(self, api_config: Dict, **kwargs):
        super().__init__(**kwargs)
        self.api_config = api_config
        self._connected = False
        
    def connect(self) -> bool:
        """Connect to live data feed"""
        # Implement connection to OANDA/FXCM API
        logger.info("Connecting to live data feed...")
        self._connected = True
        return True
    
    def disconnect(self):
        """Disconnect from live data feed"""
        self._connected = False
        logger.info("Disconnected from live data feed")
    
    def stream_price(self, pair: str):
        """Stream real-time price for a pair"""
        # Implement WebSocket or streaming API
        pass
