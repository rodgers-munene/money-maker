"""
CSV Data Loader
Load historical Forex data from CSV files

Supports two formats:
1. Tick data: Pair, Timestamp, Bid, Ask
2. OHLCV: Gmt time,Open,High,Low,Close,Volume
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict
from loguru import logger
import os


class CSVDataLoader:
    """
    Load and process Forex data from CSV files

    Supported formats:
    1. Tick data: Pair, Timestamp, Bid, Ask
       EUR/USD, 20260101 18:02:25.204, 1.17286, 1.17567

    2. OHLCV: Gmt time,Open,High,Low,Close,Volume
       01.07.2020 00:00:00.000,1.12336,1.12336,1.12275,1.12306,4148.0298
    """

    def __init__(self, data_dir: str = "./"):
        self.data_dir = data_dir

    def load_csv(self, filename: str) -> pd.DataFrame:
        """
        Load CSV file - auto-detect format

        Args:
            filename: CSV filename

        Returns:
            DataFrame with tick or OHLCV data
        """
        filepath = os.path.join(self.data_dir, filename)

        if not os.path.exists(filepath):
            logger.error(f"CSV file not found: {filepath}")
            return pd.DataFrame()

        logger.info(f"Loading CSV: {filepath}")

        # Read first line to detect format
        with open(filepath, 'r') as f:
            first_line = f.readline().strip()

        # Detect format
        is_ohlcv = first_line.startswith('Gmt time') or 'Open,High,Low,Close' in first_line

        if is_ohlcv:
            logger.info("Detected OHLCV format")
            df = self._load_ohlcv_csv(filepath)
        else:
            logger.info("Detected tick data format")
            df = self._load_tick_csv(filepath)

        logger.info(f"Loaded {len(df)} rows from {filename}")
        return df

    def _load_ohlcv_csv(self, filepath: str) -> pd.DataFrame:
        """
        Load OHLCV format CSV (your format)

        Format: Gmt time,Open,High,Low,Close,Volume
        """
        df = pd.read_csv(
            filepath,
            dtype={'Open': float, 'High': float, 'Low': float, 'Close': float, 'Volume': float}
        )

        # Parse timestamp: "01.07.2020 00:00:00.000"
        df['Gmt time'] = pd.to_datetime(df['Gmt time'], format='%d.%m.%Y %H:%M:%S.%f')
        df.set_index('Gmt time', inplace=True)

        # Rename to standard columns
        df.rename(columns={
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume'
        }, inplace=True)

        # Keep only OHLCV columns
        df = df[['open', 'high', 'low', 'close', 'volume']]

        return df

    def _load_tick_csv(self, filepath: str) -> pd.DataFrame:
        """
        Load tick data format CSV

        Format: Pair, Timestamp, Bid, Ask
        """
        df = pd.read_csv(
            filepath,
            header=None,
            names=['pair', 'timestamp', 'bid', 'ask'],
            dtype={'pair': str, 'timestamp': str, 'bid': float, 'ask': float}
        )

        return df
    
    def ticks_to_ohlcv(self, df: pd.DataFrame, timeframe: str = '1h') -> pd.DataFrame:
        """
        Convert tick data to OHLCV candles
        
        Args:
            df: Tick data DataFrame
            timeframe: Target timeframe (1m, 5m, 15m, 30m, 1h, 4h, 1d)
            
        Returns:
            DataFrame with OHLCV data
        """
        if df.empty:
            return df
        
        # Parse timestamp
        df = df.copy()
        df['timestamp'] = pd.to_datetime(
            df['timestamp'], 
            format='%Y%m%d %H:%M:%S.%f'
        )
        df.set_index('timestamp', inplace=True)
        
        # Use mid-price for OHLC
        df['mid'] = (df['bid'] + df['ask']) / 2
        
        # Resample to timeframe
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
        
        # Resample tick data to OHLCV
        ohlcv = df['mid'].resample(freq).ohlc()
        
        # Add volume (tick count as proxy)
        ohlcv['volume'] = df['bid'].resample(freq).count()
        
        # Calculate typical bid/ask for the period
        bid_resample = df['bid'].resample(freq)
        ask_resample = df['ask'].resample(freq)
        
        ohlcv['bid_open'] = bid_resample.first()
        ohlcv['ask_open'] = ask_resample.first()
        ohlcv['bid_close'] = bid_resample.last()
        ohlcv['ask_close'] = ask_resample.last()
        
        # Clean up
        ohlcv = ohlcv.dropna()
        ohlcv.index.name = 'timestamp'
        
        logger.info(f"Converted to {len(ohlcv)} {timeframe} candles")
        
        return ohlcv
    
    def load_and_convert(self, filename: str, timeframe: str = '1h') -> pd.DataFrame:
        """
        Load CSV and convert to OHLCV in one step

        Args:
            filename: CSV filename
            timeframe: Target timeframe (ignored if data is already OHLCV)

        Returns:
            OHLCV DataFrame
        """
        df = self.load_csv(filename)

        if df.empty:
            return df

        # Check if already OHLCV (has 'open' column)
        if 'open' in df.columns:
            logger.info(f"Data already in OHLCV format, skipping conversion")
            # Ensure index is datetime
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            return df[['open', 'high', 'low', 'close', 'volume']]

        # Convert tick data to OHLCV
        ohlcv_df = self.ticks_to_ohlcv(df, timeframe)

        # Rename columns to standard format
        ohlcv_df = ohlcv_df.rename(columns={
            'open': 'open',
            'high': 'high',
            'low': 'low',
            'close': 'close'
        })

        # Reorder columns
        if 'open' in ohlcv_df.columns:
            ohlcv_df = ohlcv_df[['open', 'high', 'low', 'close', 'volume']]

        return ohlcv_df
    
    def get_pair_from_filename(self, filename: str) -> str:
        """Extract pair name from filename"""
        # EURUSD-2026-01.csv -> EUR/USD
        if 'EURUSD' in filename:
            return 'EUR/USD'
        elif 'GBPUSD' in filename:
            return 'GBP/USD'
        elif 'USDJPY' in filename:
            return 'USD/JPY'
        elif 'AUDUSD' in filename:
            return 'AUD/USD'
        elif 'USDCAD' in filename:
            return 'USD/CAD'
        elif 'NZDUSD' in filename:
            return 'NZD/USD'
        elif 'EURGBP' in filename:
            return 'EUR/GBP'
        else:
            return 'EUR/USD'
    
    def filter_by_date(self, df: pd.DataFrame, 
                       start_date: Optional[str] = None,
                       end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Filter data by date range
        
        Args:
            df: DataFrame with datetime index
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
        """
        if start_date:
            df = df[df.index >= start_date]
        if end_date:
            df = df[df.index <= end_date]
        return df
    
    def filter_weekends(self, df: pd.DataFrame, remove: bool = True) -> pd.DataFrame:
        """
        Filter weekend data
        
        Args:
            df: DataFrame with datetime index
            remove: If True, remove weekends; if False, keep only weekends
        """
        if remove:
            # Remove Saturday (5) and Sunday (6)
            return df[df.index.dayofweek < 5]
        else:
            return df[df.index.dayofweek >= 5]
    
    def get_statistics(self, df: pd.DataFrame) -> Dict:
        """Get data statistics"""
        if df.empty:
            return {}
        
        return {
            'total_candles': len(df),
            'start_date': str(df.index[0]),
            'end_date': str(df.index[-1]),
            'price_range': f"{df['low'].min():.5f} - {df['high'].max():.5f}",
            'avg_volume': df['volume'].mean() if 'volume' in df.columns else 0,
        }
