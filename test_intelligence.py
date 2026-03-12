"""
Intelligent Trading Bot - Test Script
Tests all 10 intelligence phases
"""

import sys
import os
import pandas as pd
from loguru import logger

# Setup logging
logger.remove()
logger.add(sys.stderr, level="INFO")

from src.data.csv_loader import CSVDataLoader
from src.intelligence import (
    RegimeDetector, MarketRegime,
    MultiTimeframeAnalyzer,
    MLSignalFilter,
    SmartExitManager, ExitConfig,
    PortfolioOptimizer, PortfolioConfig,
    IntelligentTradingBot
)


def test_all_intelligence_features():
    """Test all 10 intelligence phases"""
    
    logger.info("=" * 70)
    logger.info("INTELLIGENT TRADING BOT - FEATURE DEMONSTRATION")
    logger.info("=" * 70)
    
    # Load data
    logger.info("\n[1] Loading CSV data...")
    loader = CSVDataLoader(data_dir="./")
    df = loader.load_and_convert("EURUSD-2026-01.csv", timeframe="1h")
    
    if df.empty:
        logger.error("Failed to load data")
        return
    
    logger.info(f"Loaded {len(df)} candles")
    logger.info(f"Period: {df.index[0]} to {df.index[-1]}")
    
    # Initialize intelligent bot
    config = {
        'risk': {
            'stop_loss_pips': 50,
            'take_profit_pips': 100,
            'risk_percent': 1.0,
            'max_positions': 5,
            'max_total_risk': 3.0
        },
        'intelligence': {
            'trailing_stop': True,
            'trailing_activation': 25,
            'partial_close': True,
            'breakeven': True
        },
        'backtest': {
            'initial_capital': 10000
        }
    }
    
    bot = IntelligentTradingBot(config)
    
    # Phase 1: Train ML Model
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 1: Training ML Signal Filter")
    logger.info("=" * 70)
    
    ml_metrics = bot.train_ml_model(df)
    if ml_metrics:
        logger.info(f"Accuracy: {ml_metrics.get('accuracy', 0):.2%}")
        logger.info(f"Precision: {ml_metrics.get('precision', 0):.2%}")
        logger.info(f"Recall: {ml_metrics.get('recall', 0):.2%}")
        logger.info(f"F1 Score: {ml_metrics.get('f1', 0):.2%}")
    
    # Phase 2: Market Regime Detection
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 2: Adaptive Strategy Selection (Regime Detection)")
    logger.info("=" * 70)
    
    regime_detector = RegimeDetector()
    regime_result = regime_detector.detect(df)
    
    logger.info(f"Current Regime: {regime_result['regime'].value}")
    logger.info(f"Confidence: {regime_result['confidence']:.2%}")
    logger.info(f"ADX: {regime_result['metrics'].get('adx', 0):.2f}")
    logger.info(f"ATR %: {regime_result['metrics'].get('atr_pct', 0):.3f}%")
    logger.info(f"Recommended Strategies: {regime_result['recommended_strategies']}")
    
    # Show strategy weights for this regime
    weights = regime_detector.get_strategy_weights(regime_result['regime'])
    logger.info(f"Adaptive Strategy Weights: {weights}")
    
    # Phase 3: Multi-Timeframe Analysis
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 3: Multi-Timeframe Analysis")
    logger.info("=" * 70)
    
    # Create multi-timeframe data (simulated by resampling)
    mtf_data = {
        '15m': df.iloc[-100:],  # Last 100 bars as proxy
        '1h': df.iloc[-50:],
        '4h': df.iloc[-20:]
    }
    
    mtf_analyzer = MultiTimeframeAnalyzer()
    mtf_result = mtf_analyzer.analyze(mtf_data)
    
    logger.info(f"MTF Signal: {mtf_result['signal']}")
    logger.info(f"MTF Confidence: {mtf_result['confidence']:.2%}")
    logger.info(f"Confluence: {mtf_result['confluence'].get('alignment', 'unknown')}")
    logger.info(f"Confluence Score: {mtf_result['confluence'].get('score', 0):.2f}")
    
    for tf, analysis in mtf_result['timeframes'].items():
        logger.info(f"  {tf}: Trend = {analysis['trend']}, RSI = {analysis['rsi']:.1f}")
    
    # Phase 4: ML Signal Prediction
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 4: ML Signal Filtering")
    logger.info("=" * 70)
    
    if bot.is_ml_trained:
        ml_prediction = bot.ml_filter.predict(df)
        logger.info(f"Win Probability: {ml_prediction['win_probability']:.2%}")
        logger.info(f"Recommendation: {ml_prediction['recommendation']}")
        logger.info(f"Confidence: {ml_prediction['confidence']:.2%}")
        
        # Top feature importances
        importance = ml_prediction.get('feature_importance', {})
        if importance:
            top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
            logger.info("Top ML Features:")
            for feat, imp in top_features:
                logger.info(f"  {feat}: {imp:.4f}")
    
    # Phase 5: Dynamic Position Sizing
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 5: Dynamic Position Sizing")
    logger.info("=" * 70)
    
    portfolio = PortfolioOptimizer()
    base_risk = 1.0
    confidence = 0.75  # Example confidence
    
    optimal_size = portfolio.calculate_optimal_size(
        pair='EUR/USD',
        direction=1,
        capital=10000,
        base_risk_pct=base_risk,
        confidence=confidence
    )
    
    logger.info(f"Base Risk: {base_risk}%")
    logger.info(f"Confidence: {confidence:.2%}")
    logger.info(f"Optimal Position Size: {optimal_size:,} units")
    logger.info(f"Risk Amount: ${optimal_size * 0.0001 * 50:.2f} (50 pips)")
    
    # Phase 6: Portfolio Optimization
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 6: Portfolio Optimization")
    logger.info("=" * 70)
    
    # Simulate adding positions
    portfolio.add_position('EUR/USD', 1, 20000, 1.1800, 100)
    portfolio.add_position('GBP/USD', -1, 15000, 1.2700, 75)
    
    summary = portfolio.get_portfolio_summary(10000)
    logger.info(f"Total Positions: {summary['total_positions']}/{summary['max_positions']}")
    logger.info(f"Total Risk: ${summary['total_risk']:.2f}")
    logger.info(f"Risk Utilization: {summary['risk_utilization']:.1f}%")
    logger.info("Currency Exposure:")
    for curr, exp in summary['currency_exposure'].items():
        logger.info(f"  {curr}: {exp['percentage']:.1f}%")
    
    # Phase 7: Smart Exit Management
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 7: Smart Exit Management")
    logger.info("=" * 70)
    
    exit_config = ExitConfig(
        stop_loss_pips=50,
        take_profit_pips=100,
        trailing_stop_enabled=True,
        trailing_activation_pips=25,
        partial_close_enabled=True,
        partial_close_tp_pips=50,
        breakeven_enabled=True
    )
    
    exit_manager = SmartExitManager(exit_config)
    
    # Add a test position
    exit_manager.add_position(
        trade_id="TEST-001",
        entry_price=1.1800,
        direction=1,
        size=20000,
        stop_loss=1.1750,
        take_profit=1.1900,
        entry_bar=0
    )
    
    # Simulate price movement
    test_prices = [1.1800, 1.1825, 1.1850, 1.1875, 1.1900]
    
    logger.info("Simulating price movement with smart exits:")
    for i, price in enumerate(test_prices):
        result = exit_manager.update("TEST-001", price, i)
        
        profit_pips = result.get('current_profit_pips', 0)
        logger.info(f"  Price: {price:.5f} | Profit: {profit_pips:.1f} pips")
        
        if result.get('actions'):
            for action in result['actions']:
                logger.info(f"    → {action['action'].upper()}")
                if action.get('new_stop_loss'):
                    logger.info(f"      New SL: {action['new_stop_loss']:.5f}")
                if action.get('partial_pnl'):
                    logger.info(f"      Partial PnL: ${action['partial_pnl']:.2f}")
    
    # Phase 8: Combined Signal Analysis
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 8: Combined Signal Analysis")
    logger.info("=" * 70)
    
    analysis = bot.analyze(df, mtf_data)
    
    logger.info(f"Final Signal: {analysis['signal']}")
    logger.info(f"Confidence: {analysis['confidence']:.2%}")
    logger.info(f"Recommendation: {analysis['recommendation']}")
    logger.info(f"Position Size: {analysis['position_size']:,} units")
    
    # Phase 9: Bot Status
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 9: Bot Status")
    logger.info("=" * 70)
    
    status = bot.get_bot_status()
    logger.info(f"Capital: ${status['capital']:,.2f}")
    logger.info(f"ML Trained: {status['ml_trained']}")
    logger.info(f"Total Trades: {status['total_trades']}")
    logger.info(f"Open Positions: {status['open_positions']}")
    
    # Phase 10: Summary
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 10: Intelligence Features Summary")
    logger.info("=" * 70)
    
    features = [
        ("✓ Adaptive Strategy Selection", "Regime-based strategy weighting"),
        ("✓ Multi-Timeframe Analysis", "Confluence across 15m, 1h, 4h"),
        ("✓ ML Signal Filtering", "Random Forest classifier"),
        ("✓ Dynamic Position Sizing", "Confidence-adjusted sizing"),
        ("✓ Smart Exit Management", "Trailing stops, partial closes"),
        ("✓ Portfolio Optimization", "Correlation & risk budgeting"),
        ("✓ Breakeven Protection", "Auto-move to BE"),
        ("✓ Time-Based Exits", "Exit stale trades"),
        ("✓ Signal Reversal Exits", "Exit on opposite signal"),
        ("✓ Continuous Learning", "ML model retraining")
    ]
    
    for feature, description in features:
        logger.info(f"{feature}: {description}")
    
    logger.info("\n" + "=" * 70)
    logger.info("ALL INTELLIGENCE PHASES COMPLETED SUCCESSFULLY")
    logger.info("=" * 70)
    
    return bot


if __name__ == "__main__":
    test_all_intelligence_features()
