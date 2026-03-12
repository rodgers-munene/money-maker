"""
ML Model Training Script
Train the ML signal filter on your historical data
"""

import sys
import os
import pandas as pd
from loguru import logger

# Setup logging
logger.remove()
logger.add(sys.stderr, level="INFO")

from src.data.csv_loader import CSVDataLoader
from src.intelligence.ml_filter import MLSignalFilter


def train_model(csv_file: str = "EURUSD-2026-01.csv", 
                timeframe: str = "1h",
                stop_loss_pips: int = 50,
                take_profit_pips: int = 100):
    """
    Train ML model on historical CSV data
    
    Args:
        csv_file: Path to your CSV file
        timeframe: Timeframe to convert ticks to (1m, 5m, 15m, 30m, 1h, 4h, 1d)
        stop_loss_pips: Stop loss for training labels
        take_profit_pips: Take profit for training labels
    """
    
    logger.info("=" * 70)
    logger.info("ML SIGNAL FILTER - TRAINING")
    logger.info("=" * 70)
    
    # Step 1: Load CSV data
    logger.info(f"\n[1] Loading CSV data: {csv_file}")
    loader = CSVDataLoader(data_dir="./")
    df = loader.load_and_convert(csv_file, timeframe)
    
    if df.empty:
        logger.error("Failed to load data!")
        return None
    
    logger.info(f"Loaded {len(df)} candles")
    logger.info(f"Period: {df.index[0]} to {df.index[-1]}")
    logger.info(f"Price range: {df['low'].min():.5f} - {df['high'].max():.5f}")
    
    # Step 2: Initialize ML filter
    logger.info("\n[2] Initializing ML filter...")
    ml_filter = MLSignalFilter(model_path="./models")
    
    # Step 3: Train model
    logger.info(f"\n[3] Training ML model...")
    logger.info(f"    Stop Loss: {stop_loss_pips} pips")
    logger.info(f"    Take Profit: {take_profit_pips} pips")
    
    metrics = ml_filter.train(df, test_size=0.2)
    
    if not metrics:
        logger.error("Training failed!")
        return None
    
    # Step 4: Display results
    logger.info("\n" + "=" * 70)
    logger.info("TRAINING RESULTS")
    logger.info("=" * 70)
    
    logger.info(f"\n📊 Model Performance:")
    logger.info(f"    Accuracy:  {metrics['accuracy']:.2%}")
    logger.info(f"    Precision: {metrics['precision']:.2%}")
    logger.info(f"    Recall:    {metrics['recall']:.2%}")
    logger.info(f"    F1 Score:  {metrics['f1']:.2%}")
    logger.info(f"    Train size: {metrics['train_size']} samples")
    logger.info(f"    Test size:  {metrics['test_size']} samples")
    
    # Feature importance
    logger.info(f"\n🔍 Top 10 Feature Importances:")
    importance = ml_filter.model.feature_importances_
    feature_names = ml_filter.feature_columns
    
    # Sort by importance
    sorted_idx = importance.argsort()[::-1][:10]
    
    for i, idx in enumerate(sorted_idx, 1):
        logger.info(f"    {i:2d}. {feature_names[idx]:25s} {importance[idx]:.4f}")
    
    logger.info("\n" + "=" * 70)
    logger.info(f"✅ Model saved to: ./models/ml_signal_filter.pkl")
    logger.info("=" * 70)
    
    # Step 5: Test prediction on current data
    logger.info("\n[4] Testing prediction on latest bar...")
    prediction = ml_filter.predict(df)
    
    logger.info(f"    Win Probability: {prediction['win_probability']:.2%}")
    logger.info(f"    Recommendation:  {prediction['recommendation']}")
    logger.info(f"    Confidence:      {prediction['confidence']:.2%}")
    
    return ml_filter


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train ML Signal Filter')
    
    parser.add_argument(
        '--csv',
        type=str,
        default='EURUSD-2026-01.csv',
        help='CSV file with historical data'
    )
    
    parser.add_argument(
        '--timeframe',
        type=str,
        default='1h',
        choices=['1m', '5m', '15m', '30m', '1h', '4h', '1d'],
        help='Timeframe for candles'
    )
    
    parser.add_argument(
        '--sl',
        type=int,
        default=50,
        help='Stop loss in pips'
    )
    
    parser.add_argument(
        '--tp',
        type=int,
        default=100,
        help='Take profit in pips'
    )
    
    args = parser.parse_args()
    
    train_model(
        csv_file=args.csv,
        timeframe=args.timeframe,
        stop_loss_pips=args.sl,
        take_profit_pips=args.tp
    )
