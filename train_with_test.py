"""
Train ML Model with Separate Training & Testing Files

Usage:
    python train_with_test.py
    
This script:
1. Trains on EURUSD_Candlestick_1_Hour_BID_01.07.2020-15.07.2023.csv
2. Tests on test_EURUSD_Candlestick_1_Hour_BID_20.02.2023-22.02.2025.csv
3. Saves model to both models/ and dashboard/models/
"""

import sys
import os
from loguru import logger

# Setup logging
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>"
)

from src.data.csv_loader import CSVDataLoader
from src.intelligence.ml_filter import MLSignalFilter
from src.backtester.engine import Backtester


def main():
    logger.info("=" * 70)
    logger.info("TRAINING & TESTING WITH SEPARATE CSV FILES")
    logger.info("=" * 70)

    # File paths
    train_file = "EURUSD_Candlestick_1_Hour_BID_01.07.2020-15.07.2023.csv"
    test_file = "test_EURUSD_Candlestick_1_Hour_BID_20.02.2023-22.02.2025.csv"

    # Check files exist
    if not os.path.exists(train_file):
        logger.error(f"Training file not found: {train_file}")
        return

    if not os.path.exists(test_file):
        logger.error(f"Testing file not found: {test_file}")
        return

    loader = CSVDataLoader(data_dir="./")

    # =========================================================================
    # STEP 1: Load Training Data
    # =========================================================================
    logger.info("\n[STEP 1] Loading TRAINING data...")
    train_df = loader.load_and_convert(train_file, timeframe="1h")

    if train_df.empty:
        logger.error("Failed to load training data")
        return

    logger.info(f"✓ Loaded {len(train_df)} candles")
    logger.info(f"  Period: {train_df.index[0]} to {train_df.index[-1]}")
    logger.info(f"  Price Range: {train_df['low'].min():.5f} - {train_df['high'].max():.5f}")

    # =========================================================================
    # STEP 2: Train ML Model
    # =========================================================================
    logger.info("\n[STEP 2] Training ML Model...")
    logger.info("This may take 1-2 minutes for large datasets...")

    # Train on full training dataset
    ml_filter = MLSignalFilter(model_path="./models")
    train_metrics = ml_filter.train(train_df, test_size=0.2)

    if not train_metrics:
        logger.error("Training failed")
        return

    logger.info("\n📊 TRAINING METRICS:")
    logger.info(f"  Accuracy:  {train_metrics.get('accuracy', 0):.2%}")
    logger.info(f"  Precision: {train_metrics.get('precision', 0):.2%}")
    logger.info(f"  Recall:    {train_metrics.get('recall', 0):.2%}")
    logger.info(f"  F1 Score:  {train_metrics.get('f1', 0):.2%}")
    logger.info(f"  Train samples: {train_metrics.get('train_size', 0)}")
    logger.info(f"  Test samples:  {train_metrics.get('test_size', 0)}")

    # =========================================================================
    # STEP 3: Copy Model to Dashboard Folder
    # =========================================================================
    logger.info("\n[STEP 3] Saving model to dashboard/models/...")
    
    # Ensure dashboard/models directory exists
    os.makedirs("./dashboard/models", exist_ok=True)
    ml_filter.save("./dashboard/models/ml_signal_filter.pkl")

    # =========================================================================
    # STEP 4: Test on Unseen Data
    # =========================================================================
    logger.info("\n[STEP 4] Loading TESTING data...")
    test_df = loader.load_and_convert(test_file, timeframe="1h")

    if test_df.empty:
        logger.error("Failed to load testing data")
        return

    logger.info(f"✓ Loaded {len(test_df)} candles")
    logger.info(f"  Period: {test_df.index[0]} to {test_df.index[-1]}")

    # =========================================================================
    # STEP 5: Run Backtest on Test Data
    # =========================================================================
    logger.info("\n[STEP 5] Running Backtest on TEST data...")

    config = {
        'risk': {
            'stop_loss_pips': 50,
            'take_profit_pips': 100,
            'risk_percent': 1.0,
            'max_positions': 3,
        },
        'backtest': {
            'initial_capital': 10000,
            'commission': 0.0001,
            'slippage': 1,
        },
        'strategies': {
            'ma_crossover': {'enabled': True, 'weight': 0.25},
            'ema_pullback': {'enabled': True, 'weight': 0.25},
            'breakout': {'enabled': True, 'weight': 0.25},
            'donchian': {'enabled': True, 'weight': 0.25},
        }
    }

    backtester = Backtester(config)
    results = backtester.run(test_df.copy(), 'EUR/USD')

    # =========================================================================
    # STEP 6: Display Results
    # =========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("📈 BACKTEST RESULTS (on UNSEEN TEST DATA)")
    logger.info("=" * 70)

    logger.info(f"\n💰 Capital:")
    logger.info(f"  Initial:  ${results.get('initial_capital', 0):,.2f}")
    logger.info(f"  Final:    ${results.get('final_capital', 0):,.2f}")
    logger.info(f"  PnL:      ${results.get('total_pnl', 0):,.2f}")
    logger.info(f"  Return:   {results.get('total_pnl_percent', 0):.2f}%")

    logger.info(f"\n📊 Trading Statistics:")
    logger.info(f"  Total Trades:  {results.get('total_trades', 0)}")
    logger.info(f"  Winners:       {results.get('winning_trades', 0)}")
    logger.info(f"  Losers:        {results.get('losing_trades', 0)}")
    logger.info(f"  Win Rate:      {results.get('win_rate', 0):.2f}%")
    logger.info(f"  Profit Factor: {results.get('profit_factor', 0):.2f}")

    logger.info(f"\n⚠️ Risk Metrics:")
    logger.info(f"  Max Drawdown:  {results.get('max_drawdown', 0):.2f}%")
    logger.info(f"  Sharpe Ratio:  {results.get('sharpe_ratio', 0):.2f}")

    # =========================================================================
    # STEP 7: Get ML Predictions on Test Data
    # =========================================================================
    logger.info("\n[STEP 6] ML Model Performance on Test Data...")

    prediction = ml_filter.predict(test_df)
    logger.info(f"  Latest Prediction:")
    logger.info(f"    Win Probability: {prediction.get('win_probability', 0):.2%}")
    logger.info(f"    Recommendation:  {prediction.get('recommendation', 'N/A')}")
    logger.info(f"    Confidence:      {prediction.get('confidence', 0):.2%}")

    # Feature importance
    importance = prediction.get('feature_importance', {})
    if importance:
        top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
        logger.info(f"\n  Top 5 Features:")
        for feat, imp in top_features:
            logger.info(f"    {feat}: {imp:.4f}")

    # =========================================================================
    # Summary
    # =========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("✅ TRAINING & TESTING COMPLETE")
    logger.info("=" * 70)
    logger.info("\n📁 Model saved to:")
    logger.info("  - ./models/ml_signal_filter.pkl")
    logger.info("  - ./dashboard/models/ml_signal_filter.pkl")
    logger.info("\n🚀 Next steps:")
    logger.info("  1. Start dashboard: ./start_dashboard.sh")
    logger.info("  2. Open browser: http://localhost:5001")
    logger.info("  3. Upload test CSV and run backtest")
    logger.info("  4. Or attach MQL5 EA to MT5 chart for live predictions")


if __name__ == "__main__":
    main()
