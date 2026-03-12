"""
Advanced ML Model Training Script
Enhanced training with cross-validation, feature selection, and model comparison
"""

import sys
import os
import pandas as pd
import numpy as np
from loguru import logger
import argparse
from datetime import datetime

# Setup logging
logger.remove()
logger.add(sys.stderr, level="INFO")

from src.data.csv_loader import CSVDataLoader
from src.intelligence.ml_filter import MLSignalFilter


def train_advanced(csv_file: str = "EURUSD-2026-01.csv",
                   timeframe: str = "1h",
                   stop_loss_pips: int = 50,
                   take_profit_pips: int = 100,
                   use_cv: bool = True,
                   feature_selection: bool = True,
                   compare_models: bool = False):
    """
    Advanced ML training with multiple enhancements

    Args:
        csv_file: Path to CSV file
        timeframe: Timeframe for candles
        stop_loss_pips: Stop loss in pips
        take_profit_pips: Take profit in pips
        use_cv: Use cross-validation
        feature_selection: Perform feature selection
        compare_models: Compare different ML algorithms
    """

    logger.info("=" * 80)
    logger.info("ADVANCED ML SIGNAL FILTER - ENHANCED TRAINING")
    logger.info("=" * 80)

    # Step 1: Load and prepare data
    logger.info(f"\n[1] Loading and preparing data: {csv_file}")
    loader = CSVDataLoader(data_dir="./")
    df = loader.load_and_convert(csv_file, timeframe)

    if df.empty:
        logger.error("Failed to load data!")
        return None

    logger.info(f"Loaded {len(df)} candles from {df.index[0]} to {df.index[-1]}")
    logger.info(f"Price range: {df['low'].min():.5f} - {df['high'].max():.5f}")

    # Step 2: Initialize enhanced ML filter
    logger.info(f"\n[2] Initializing enhanced ML filter...")
    ml_filter = MLSignalFilter(model_path="./models")

    # Step 3: Create training data with improved labeling
    logger.info(f"\n[3] Creating training data (SL: {stop_loss_pips}p, TP: {take_profit_pips}p)...")
    features, target = ml_filter.create_training_data(df, stop_loss_pips, take_profit_pips)

    if len(features) < 20:  # Much lower threshold for demo purposes
        logger.error(f"Insufficient training data: {len(features)} samples. Need at least 20.")
        logger.info("Try using a larger dataset or different timeframe")
        return None

    logger.info(f"Created {len(features)} training samples")
    logger.info(f"Features: {len(ml_filter.feature_columns)}")
    logger.info(f"Class distribution: {target.value_counts().to_dict()}")

    # Step 4: Feature selection (optional)
    if feature_selection:
        logger.info(f"\n[4] Performing feature selection...")
        features, selected_features = perform_feature_selection(features, target)
        ml_filter.feature_columns = selected_features
        logger.info(f"Selected {len(selected_features)} important features")

    # Step 5: Model training with cross-validation
    logger.info(f"\n[5] Training model (CV: {use_cv})...")

    if compare_models:
        logger.info("Comparing multiple ML algorithms...")
        best_model, model_comparison = compare_ml_algorithms(features, target)
        ml_filter.model = best_model
        ml_filter.is_trained = True
    else:
        # Use enhanced Random Forest training
        metrics = ml_filter.train(df, use_cv=use_cv)

    # Step 6: Comprehensive evaluation
    logger.info(f"\n[6] Comprehensive model evaluation...")

    # Re-create the same features and target for evaluation
    features_eval, target_eval = ml_filter.create_training_data(df, stop_loss_pips, take_profit_pips)
    
    # Apply the same feature selection if it was done
    if feature_selection:
        features_eval = features_eval[ml_filter.feature_columns]

    # Get predictions
    X_test_scaled = ml_filter.scaler.transform(features_eval)
    y_pred = ml_filter.model.predict(X_test_scaled)
    y_pred_proba = ml_filter.model.predict_proba(X_test_scaled)

    # Calculate comprehensive metrics
    evaluation_results = evaluate_model_performance(target_eval, y_pred, y_pred_proba)

    # Step 7: Display results
    logger.info("\n" + "=" * 80)
    logger.info("ENHANCED TRAINING RESULTS")
    logger.info("=" * 80)

    logger.info(f"\n📊 Model Performance:")
    logger.info(f"    Accuracy:     {evaluation_results['accuracy']:.2%}")
    logger.info(f"    Macro F1:     {evaluation_results['macro_f1']:.3%}")
    logger.info(f"    Buy F1:       {evaluation_results['buy_f1']:.3%}")
    logger.info(f"    Sell F1:      {evaluation_results['sell_f1']:.3%}")
    logger.info(f"    Hold F1:      {evaluation_results['hold_f1']:.3%}")

    logger.info(f"\n🎯 Trading Metrics:")
    logger.info(f"    Win Rate:     {evaluation_results['win_rate']:.2%}")
    logger.info(f"    Profit Factor: {evaluation_results['profit_factor']:.3f}")
    logger.info(f"    Sharpe Ratio:  {evaluation_results['sharpe_ratio']:.3f}")

    logger.info(f"\n🔍 Top 10 Feature Importances:")
    if hasattr(ml_filter.model, 'feature_importances_'):
        importance = ml_filter.model.feature_importances_
        feature_names = ml_filter.feature_columns

        sorted_idx = importance.argsort()[::-1][:10]
        for i, idx in enumerate(sorted_idx, 1):
            logger.info(f"    {i:2d}. {feature_names[idx]:25s} {importance[idx]:.4f}")

    # Step 8: Test prediction on recent data
    logger.info(f"\n[7] Testing prediction on latest bars...")
    recent_predictions = []

    for i in range(-10, 0):  # Last 10 bars
        if abs(i) <= len(df):
            test_df = df.iloc[:i+1] if i != -1 else df
            pred = ml_filter.predict(test_df)
            recent_predictions.append(pred)

    # Summary of recent predictions
    signals = [p['signal'] for p in recent_predictions]
    buy_signals = signals.count(1)
    sell_signals = signals.count(-1)
    hold_signals = signals.count(0)

    logger.info(f"Recent signals (last 10 bars): Buy: {buy_signals}, Sell: {sell_signals}, Hold: {hold_signals}")

    # Step 9: Save enhanced model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"ml_signal_filter_advanced_{timestamp}.pkl"
    ml_filter.save(model_filename)

    logger.info("\n" + "=" * 80)
    logger.info(f"✅ Enhanced model saved as: {model_filename}")
    logger.info("=" * 80)

    return ml_filter, evaluation_results


def perform_feature_selection(features: pd.DataFrame, target: pd.Series,
                            max_features: int = 30) -> tuple:
    """
    Perform feature selection using Random Forest importance

    Args:
        features: Feature DataFrame
        target: Target series
        max_features: Maximum features to keep

    Returns:
        Tuple of (selected_features, selected_feature_names)
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    # Train a quick model to get feature importances
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, target)

    # Get feature importances
    importances = rf.feature_importances_
    feature_names = features.columns.tolist()

    # Sort by importance
    sorted_idx = importances.argsort()[::-1]
    selected_idx = sorted_idx[:max_features]

    selected_features = features.iloc[:, selected_idx]
    selected_names = [feature_names[i] for i in selected_idx]

    logger.info(f"Selected top {len(selected_names)} features out of {len(feature_names)}")

    return selected_features, selected_names


def compare_ml_algorithms(features: pd.DataFrame, target: pd.Series) -> tuple:
    """
    Compare different ML algorithms

    Args:
        features: Feature DataFrame
        target: Target series

    Returns:
        Tuple of (best_model, comparison_results)
    """
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler

    # Prepare data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    # Define models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
    }

    # Compare with cross-validation
    results = {}
    best_score = 0
    best_model = None

    for name, model in models.items():
        logger.info(f"Evaluating {name}...")
        scores = cross_val_score(model, X_scaled, target, cv=5, scoring='f1_macro')
        mean_score = scores.mean()
        std_score = scores.std()

        results[name] = {
            'mean_f1': mean_score,
            'std_f1': std_score,
            'scores': scores
        }

        logger.info(f"  {name}: F1 = {mean_score:.3f} (+/- {std_score*2:.3f})")

        if mean_score > best_score:
            best_score = mean_score
            best_model = model

    # Train best model on full data
    best_model.fit(X_scaled, target)

    logger.info(f"\nBest model: {type(best_model).__name__} with F1 = {best_score:.3f}")

    return best_model, results


def evaluate_model_performance(y_true: np.ndarray, y_pred: np.ndarray,
                              y_pred_proba: np.ndarray) -> dict:
    """
    Calculate comprehensive trading-focused metrics

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Prediction probabilities

    Returns:
        Dict with evaluation metrics
    """
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    # Basic classification metrics
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')

    # Per-class F1 scores
    class_f1 = f1_score(y_true, y_pred, average=None)
    buy_f1 = class_f1[2] if len(class_f1) > 2 else 0  # Assuming class order: sell, hold, buy
    sell_f1 = class_f1[0] if len(class_f1) > 0 else 0
    hold_f1 = class_f1[1] if len(class_f1) > 1 else 0

    # Trading-specific metrics
    # Simulate simple trading performance
    capital = 10000
    position_size = 1000  # Fixed position size
    commission = 0.0001  # 1 pip commission

    trades = []
    for i, (true_signal, pred_signal) in enumerate(zip(y_true, y_pred)):
        if pred_signal != 0:  # Only count actual trades (not hold)
            # Simulate trade outcome (simplified)
            if true_signal == pred_signal:
                pnl = position_size * 0.005  # Assume 50 pips profit for correct prediction
            else:
                pnl = -position_size * 0.0025  # Assume 25 pips loss for wrong prediction

            pnl -= position_size * commission  # Commission
            trades.append(pnl)

    # Calculate trading metrics
    if trades:
        total_pnl = sum(trades)
        win_rate = sum(1 for t in trades if t > 0) / len(trades)

        winning_trades = [t for t in trades if t > 0]
        losing_trades = [t for t in trades if t < 0]

        avg_win = sum(winning_trades) / len(winning_trades) if winning_trades else 0
        avg_loss = sum(losing_trades) / len(losing_trades) if losing_trades else 0

        profit_factor = abs(sum(winning_trades) / sum(losing_trades)) if losing_trades else float('inf')

        # Sharpe ratio (simplified)
        returns = pd.Series(trades)
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
    else:
        win_rate = 0
        profit_factor = 0
        sharpe_ratio = 0

    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'buy_f1': buy_f1,
        'sell_f1': sell_f1,
        'hold_f1': hold_f1,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'sharpe_ratio': sharpe_ratio,
        'total_trades': len(trades) if 'trades' in locals() else 0,
        'classification_report': classification_report(y_true, y_pred,
                                                     target_names=['sell', 'buy'],
                                                     zero_division=0)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Advanced ML Signal Filter Training')

    parser.add_argument('--csv', type=str, default='EURUSD-2026-01.csv',
                       help='CSV file with historical data')

    parser.add_argument('--timeframe', type=str, default='1h',
                       choices=['1m', '5m', '15m', '30m', '1h', '4h', '1d'],
                       help='Timeframe for candles')

    parser.add_argument('--sl', type=int, default=50,
                       help='Stop loss in pips')

    parser.add_argument('--tp', type=int, default=100,
                       help='Take profit in pips')

    parser.add_argument('--cv', action='store_true', default=True,
                       help='Use cross-validation')

    parser.add_argument('--feature-selection', action='store_true', default=True,
                       help='Perform feature selection')

    parser.add_argument('--compare-models', action='store_true', default=False,
                       help='Compare different ML algorithms')

    args = parser.parse_args()

    train_advanced(
        csv_file=args.csv,
        timeframe=args.timeframe,
        stop_loss_pips=args.sl,
        take_profit_pips=args.tp,
        use_cv=args.cv,
        feature_selection=args.feature_selection,
        compare_models=args.compare_models
    )