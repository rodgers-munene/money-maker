"""
Forex Trading Bot
Main entry point
"""

import argparse
import yaml
import os
import sys
from datetime import datetime
from pathlib import Path
from loguru import logger
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.data_handler import DataHandler
from src.data.csv_loader import CSVDataLoader
from src.strategies.manager import StrategyManager
from src.backtester.engine import Backtester
from src.execution.engine import ExecutionEngine
from src.utils.indicators import add_indicators


def setup_logging(config: dict):
    """Setup logging configuration"""
    log_config = config.get('logging', {})
    log_dir = log_config.get('log_dir', './logs')
    
    # Create log directory
    os.makedirs(log_dir, exist_ok=True)
    
    # Configure loguru
    logger.remove()  # Remove default handler
    
    # Console handler
    logger.add(
        sys.stderr,
        level=log_config.get('level', 'INFO'),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    )
    
    # File handler
    logger.add(
        os.path.join(log_dir, "trading_{time:YYYY-MM-DD}.log"),
        level=log_config.get('level', 'INFO'),
        rotation="1 day"
    )


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file"""
    if not os.path.exists(config_path):
        logger.warning(f"Config file {config_path} not found, using defaults")
        return {}
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def run_backtest_csv(config: dict, csv_file: str, timeframe: str):
    """Run backtesting using CSV file"""
    logger.info("=" * 60)
    logger.info("RUNNING BACKTEST (CSV DATA)")
    logger.info("=" * 60)
    
    # Load CSV data
    loader = CSVDataLoader(data_dir="./")
    
    logger.info(f"Loading {csv_file}...")
    ohlcv_df = loader.load_and_convert(csv_file, timeframe)
    
    if ohlcv_df is None or len(ohlcv_df) == 0:
        logger.error("Failed to load CSV data")
        return None
    
    # Get pair from filename
    pair = loader.get_pair_from_filename(csv_file)
    
    # Get statistics
    stats = loader.get_statistics(ohlcv_df)
    logger.info(f"Data Statistics:")
    logger.info(f"  Pair: {pair}")
    logger.info(f"  Candles: {stats['total_candles']}")
    logger.info(f"  Period: {stats['start_date']} to {stats['end_date']}")
    logger.info(f"  Price Range: {stats['price_range']}")
    
    # Run backtest
    backtester = Backtester(config)
    result = backtester.run(ohlcv_df, pair)
    
    return result


def run_backtest(config: dict, pairs: list, data_handler: DataHandler):
    """Run backtesting mode"""
    logger.info("=" * 60)
    logger.info("RUNNING BACKTEST")
    logger.info("=" * 60)
    
    timeframe = config.get('timeframe', '1h')
    results = []
    
    for pair in pairs:
        logger.info(f"\nBacktesting {pair}...")
        
        # Fetch data
        df = data_handler.fetch_historical_data(pair, timeframe, bars=2000)
        
        if df is None or len(df) == 0:
            logger.error(f"No data available for {pair}")
            continue
        
        # Run backtest
        backtester = Backtester(config)
        result = backtester.run(df, pair)
        results.append(result)
    
    # Print combined summary
    if results:
        logger.info("\n" + "=" * 60)
        logger.info("COMBINED RESULTS")
        logger.info("=" * 60)
        
        total_trades = sum(r.get('total_trades', 0) for r in results)
        total_pnl = sum(r.get('total_pnl', 0) for r in results)
        avg_win_rate = sum(r.get('win_rate', 0) for r in results) / len(results) if results else 0
        
        logger.info(f"Total Trades: {total_trades}")
        logger.info(f"Total PnL: {total_pnl:.2f}")
        logger.info(f"Average Win Rate: {avg_win_rate:.2f}%")
    
    return results


def run_paper_trading(config: dict, pairs: list, data_handler: DataHandler):
    """Run paper trading mode"""
    logger.info("=" * 60)
    logger.info("RUNNING PAPER TRADING")
    logger.info("=" * 60)
    
    timeframe = config.get('timeframe', '1h')
    
    # Initialize execution engine
    executor = ExecutionEngine(config, mode='paper')
    strategy_manager = StrategyManager(config)
    
    logger.info(f"Starting paper trading for pairs: {pairs}")
    logger.info(f"Initial Capital: ${executor.initial_capital:,.2f}")
    
    for pair in pairs:
        logger.info(f"\nAnalyzing {pair}...")
        
        # Fetch latest data
        df = data_handler.fetch_historical_data(pair, timeframe, bars=200)
        
        if df is None or len(df) == 0:
            logger.error(f"No data available for {pair}")
            continue
        
        # Add indicators
        df = add_indicators(df)
        
        # Get signal
        signal = strategy_manager.analyze(df)
        
        logger.info(f"Signal: {signal['signal']} | Confidence: {signal['confidence']:.2f}")
        logger.info(f"Bullish: {signal['bullish_strategies']} | Bearish: {signal['bearish_strategies']}")
        
        # Execute signal
        if signal['signal'] != 0 and signal['confidence'] > 0.3:
            executor.execute_signal(signal, df, pair)
        
        # Check for position exits
        executor.check_position_exits(df)
    
    # Print account summary
    summary = executor.get_account_summary()
    logger.info("\n" + "=" * 60)
    logger.info("ACCOUNT SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Mode: {summary['mode']}")
    logger.info(f"Equity: ${summary['equity']:,.2f}")
    logger.info(f"Total Trades: {summary['total_trades']}")
    logger.info(f"Open Positions: {summary['open_positions']}")
    
    return summary


def run_live_trading(config: dict, pairs: list, data_handler: DataHandler):
    """Run live trading mode"""
    logger.warning("=" * 60)
    logger.warning("LIVE TRADING MODE")
    logger.warning("This will execute REAL trades. Use with caution!")
    logger.warning("=" * 60)
    
    # In production, this would connect to the broker's API
    logger.error("Live trading requires API configuration. Please set up your broker credentials.")
    
    return None


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Forex Trading Bot')
    
    parser.add_argument(
        '--mode',
        type=str,
        default='paper',
        choices=['backtest', 'paper', 'live'],
        help='Trading mode'
    )
    
    parser.add_argument(
        '--pairs',
        type=str,
        default='EUR/USD,GBP/USD,USD/JPY',
        help='Comma-separated list of currency pairs'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--timeframe',
        type=str,
        default=None,
        choices=['1m', '5m', '15m', '30m', '1h', '4h', '1d'],
        help='Trading timeframe'
    )
    
    parser.add_argument(
        '--csv',
        type=str,
        default=None,
        help='Path to CSV file with historical data (e.g., EURUSD-2026-01.csv)'
    )
    
    parser.add_argument(
        '--filter-weekends',
        action='store_true',
        default=True,
        help='Filter out weekend data (default: True)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line args
    if args.timeframe:
        config['timeframe'] = args.timeframe
    
    # Setup logging
    setup_logging(config)
    
    logger.info("Forex Trading Bot Starting...")
    logger.info(f"Mode: {args.mode}")
    
    # CSV mode - run backtest on CSV file
    if args.csv:
        timeframe = args.timeframe or config.get('timeframe', '1h')
        run_backtest_csv(config, args.csv, timeframe)
        logger.info("Bot execution completed")
        return
    
    logger.info(f"Pairs: {args.pairs}")
    
    # Parse pairs
    pairs = [p.strip() for p in args.pairs.split(',')]
    
    # Initialize data handler
    data_config = config.get('data', {})
    data_handler = DataHandler(
        data_dir=data_config.get('data_dir', './data'),
        cache_data=data_config.get('cache_data', True)
    )
    
    # Run appropriate mode
    if args.mode == 'backtest':
        run_backtest(config, pairs, data_handler)
    elif args.mode == 'paper':
        run_paper_trading(config, pairs, data_handler)
    elif args.mode == 'live':
        run_live_trading(config, pairs, data_handler)
    
    logger.info("Bot execution completed")


if __name__ == "__main__":
    main()
