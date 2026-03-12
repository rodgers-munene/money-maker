"""
ML Signal Filter
Machine Learning model to filter and score trading signals
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger
from datetime import datetime
import joblib
import os

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class MLSignalFilter:
    """
    Machine Learning model to filter trading signals
    
    Features:
    - Technical indicators (RSI, MACD, ADX, ATR, etc.)
    - Price action patterns
    - Volume analysis
    - Time-based features
    
    Target:
    - 1 if trade hits TP before SL
    - 0 if trade hits SL before TP
    """
    
    def __init__(self, model_path: str = "./models"):
        self.model_path = model_path
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_columns = [
            # Technical Indicators
            'rsi', 'macd', 'macd_signal', 'macd_hist', 'adx', 'atr_pct',
            'bb_position', 'bb_width', 'stochastic_k', 'stochastic_d', 'williams_r',

            # Price Action
            'price_change_1', 'price_change_3', 'price_change_5', 'price_change_10', 'price_change_20',
            'high_change_1', 'high_change_3', 'high_change_5', 'high_change_10', 'high_change_20',
            'low_change_1', 'low_change_3', 'low_change_5', 'low_change_10', 'low_change_20',
            'high_low_range', 'body_size', 'upper_wick', 'lower_wick',

            # Trend Features
            'ema_10_slope', 'ema_20_slope', 'ema_50_slope',
            'close_vs_ema_10', 'close_vs_ema_20', 'close_vs_ema_50',

            # Volume Features
            'volume_ratio', 'volume_change_5',

            # Time Features
            'hour_of_day', 'is_london_session', 'is_new_york_session',

            # Momentum
            'roc_5', 'roc_10',

            # Pattern Recognition
            'distance_to_recent_high', 'distance_to_recent_low',

            # Statistical
            'price_zscore', 'returns_skew_20', 'returns_kurtosis_20'
        ]
        
        os.makedirs(model_path, exist_ok=True)
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare comprehensive features from OHLCV data

        Args:
            df: DataFrame with OHLCV and indicators

        Returns:
            DataFrame with features
        """
        features = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        open_price = df['open']
        volume = df.get('volume', pd.Series([1] * len(df), index=df.index))

        # === TECHNICAL INDICATORS ===
        # RSI
        features['rsi'] = self._calculate_rsi(close)

        # MACD
        macd, signal, hist = self._calculate_macd(close)
        features['macd'] = macd
        features['macd_signal'] = signal
        features['macd_hist'] = hist

        # ADX (trend strength)
        features['adx'] = self._calculate_adx(high, low, close)

        # ATR (volatility)
        atr = self._calculate_atr(high, low, close)
        features['atr_pct'] = (atr / close) * 100

        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self._calculate_bollinger_bands(close)
        features['bb_position'] = (close - bb_lower) / (bb_upper - bb_lower)
        features['bb_position'] = features['bb_position'].clip(0, 1)
        features['bb_width'] = (bb_upper - bb_lower) / bb_middle

        # Stochastic
        stoch_k, stoch_d = self._calculate_stochastic(high, low, close)
        features['stochastic_k'] = stoch_k
        features['stochastic_d'] = stoch_d

        # === PRICE ACTION FEATURES ===
        # Price changes at different periods
        for period in [1, 3, 5, 10, 20]:
            features[f'price_change_{period}'] = close.pct_change(period) * 100
            features[f'high_change_{period}'] = high.pct_change(period) * 100
            features[f'low_change_{period}'] = low.pct_change(period) * 100

        # Range and volatility
        features['high_low_range'] = (high - low) / close * 100
        features['body_size'] = abs(close - open_price) / close * 100
        features['upper_wick'] = (high - np.maximum(open_price, close)) / close * 100
        features['lower_wick'] = (np.minimum(open_price, close) - low) / close * 100

        # === TREND FEATURES ===
        # EMA slopes
        for span in [10, 20, 50]:
            ema = close.ewm(span=span, adjust=False).mean()
            features[f'ema_{span}_slope'] = ema.pct_change(5) * 100
            features[f'close_vs_ema_{span}'] = (close - ema) / ema * 100

        # === VOLUME FEATURES ===
        if volume.sum() > 0:  # Only if volume data exists
            vol_sma = volume.rolling(20).mean()
            features['volume_ratio'] = volume / vol_sma
            features['volume_change_5'] = volume.pct_change(5) * 100

        # === TIME-BASED FEATURES ===
        # Hour of day (for intraday patterns)
        if hasattr(df.index, 'hour'):
            features['hour_of_day'] = df.index.hour
            features['is_london_session'] = ((df.index.hour >= 8) & (df.index.hour <= 16)).astype(int)
            features['is_new_york_session'] = ((df.index.hour >= 13) & (df.index.hour <= 21)).astype(int)

        # === MOMENTUM FEATURES ===
        # Rate of change
        features['roc_5'] = (close - close.shift(5)) / close.shift(5) * 100
        features['roc_10'] = (close - close.shift(10)) / close.shift(10) * 100

        # Williams %R
        features['williams_r'] = self._calculate_williams_r(high, low, close)

        # === PATTERN RECOGNITION ===
        # Support/Resistance levels (simplified)
        features['distance_to_recent_high'] = (close - high.rolling(20).max()) / close * 100
        features['distance_to_recent_low'] = (close - low.rolling(20).min()) / close * 100

        # === STATISTICAL FEATURES ===
        # Z-score of price
        price_mean = close.rolling(20).mean()
        price_std = close.rolling(20).std()
        features['price_zscore'] = (close - price_mean) / price_std

        # Skewness and kurtosis of recent returns
        returns = close.pct_change()
        features['returns_skew_20'] = returns.rolling(20).skew()
        features['returns_kurtosis_20'] = returns.rolling(20).kurt()

        # Fill NaN values using backward and forward fill, then zeros (avoid deprecated method arg)
        features = features.bfill().ffill().fillna(0)

        # Remove any remaining infinite values
        features = features.replace([np.inf, -np.inf], 0)

        return features
    
    def create_training_data(self, df: pd.DataFrame,
                            stop_loss_pips: float = 50,
                            take_profit_pips: float = 100) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Create training data from historical prices with improved target labeling

        Args:
            df: OHLCV DataFrame
            stop_loss_pips: Stop loss in pips
            take_profit_pips: Take profit in pips

        Returns:
            Tuple of (features, target)
        """
        logger.info("Creating training data with improved labeling...")

        # Prepare features
        features = self.prepare_features(df)

        # Create target variable (multi-class: -1 sell, 0 hold, 1 buy)
        target = pd.Series(0, index=df.index)

        pip_value = 0.0001  # EUR/USD pip value
        sl_distance = stop_loss_pips * pip_value
        tp_distance = take_profit_pips * pip_value

        # Improved trade simulation with realistic entry/exit logic
        look_ahead_bars = min(20, len(df) // 20)  # Adaptive look-ahead, shorter for smaller datasets
        
        for i in range(len(df) - look_ahead_bars):
            entry_price = df['close'].iloc[i]
            entry_time = df.index[i]

            # Look forward for trade outcome
            forward_data = df.iloc[i+1:i+look_ahead_bars+1]

            if len(forward_data) < 5:  # Need minimum bars
                continue

            # Simulate both long and short trades
            long_outcome = self._simulate_trade_outcome(
                forward_data, entry_price, tp_distance, sl_distance, 'long'
            )
            short_outcome = self._simulate_trade_outcome(
                forward_data, entry_price, tp_distance, sl_distance, 'short'
            )

            # Choose the better performing direction or create samples for both
            if long_outcome['win'] and short_outcome['win']:
                # Both profitable - choose faster exit
                if long_outcome['bars_to_exit'] <= short_outcome['bars_to_exit']:
                    target.iloc[i] = 1
                else:
                    target.iloc[i] = -1
            elif long_outcome['win']:
                target.iloc[i] = 1  # Long signal
            elif short_outcome['win']:
                target.iloc[i] = -1  # Short signal
            # If neither wins, target remains 0 (hold/no signal)

        # For small datasets, use the original simplified logic
        if len(df) < 1000:
            logger.info("Small dataset detected, using hybrid labeling approach...")
            self._add_original_samples(df, target, stop_loss_pips, take_profit_pips)
        # Remove samples where we couldn't determine outcome
        valid_idx = target != 0  # Keep only clear signals
        features = features[valid_idx]
        target = target[valid_idx]

        # Balance classes (optional - helps with imbalanced data)
        features, target = self._balance_classes(features, target)

        logger.info(f"Created {len(features)} training samples")
        logger.info(f"Class distribution: {target.value_counts().to_dict()}")

        return features, target

    def _simulate_trade_outcome(self, forward_data: pd.DataFrame,
                               entry_price: float, tp_distance: float,
                               sl_distance: float, direction: str) -> Dict:
        """
        Simulate trade outcome with realistic price action

        Args:
            forward_data: Future price data
            entry_price: Entry price
            tp_distance: Take profit distance
            sl_distance: Stop loss distance
            direction: 'long' or 'short'

        Returns:
            Dict with outcome details
        """
        if direction == 'long':
            tp_price = entry_price + tp_distance
            sl_price = entry_price - sl_distance
            profitable_move = forward_data['high'].max() >= tp_price
            stop_loss_hit = forward_data['low'].min() <= sl_price
        else:  # short
            tp_price = entry_price - tp_distance
            sl_price = entry_price + sl_distance
            profitable_move = forward_data['low'].min() <= tp_price
            stop_loss_hit = forward_data['high'].max() >= sl_price

        # Find which condition is met first
        if profitable_move and stop_loss_hit:
            # Find the bar where each condition is first met
            if direction == 'long':
                tp_bar = (forward_data['high'] >= tp_price).idxmax()
                sl_bar = (forward_data['low'] <= sl_price).idxmax()
            else:
                tp_bar = (forward_data['low'] <= tp_price).idxmax()
                sl_bar = (forward_data['high'] >= sl_price).idxmax()

            # Convert to position in forward_data
            tp_idx = forward_data.index.get_loc(tp_bar) if tp_bar in forward_data.index else len(forward_data)
            sl_idx = forward_data.index.get_loc(sl_bar) if sl_bar in forward_data.index else len(forward_data)

            win = tp_idx <= sl_idx  # TP reached before SL
            bars_to_exit = min(tp_idx, sl_idx) + 1

        elif profitable_move:
            win = True
            bars_to_exit = len(forward_data)  # Didn't reach TP in look-ahead
        elif stop_loss_hit:
            win = False
            bars_to_exit = len(forward_data)  # Hit SL
        else:
            win = False  # Neither TP nor SL reached
            bars_to_exit = len(forward_data)

        return {
            'win': win,
            'bars_to_exit': bars_to_exit,
            'tp_reached': profitable_move,
            'sl_hit': stop_loss_hit
        }

    def _add_original_samples(self, df: pd.DataFrame, target: pd.Series, 
                             stop_loss_pips: float, take_profit_pips: float):
        """Add training samples using the original simplified logic"""
        pip_value = 0.0001
        sl_distance = stop_loss_pips * pip_value
        tp_distance = take_profit_pips * pip_value
        
        look_ahead = min(30, len(df) // 3)  # Even shorter look-ahead
        
        for i in range(len(df) - look_ahead):
            if target.iloc[i] != 0:  # Already has a label from improved logic
                continue
                
            entry_price = df['close'].iloc[i]
            forward_prices = df['close'].iloc[i+1:i+look_ahead+1]
            
            if len(forward_prices) == 0:
                continue
            
            # More aggressive simplified logic for small datasets
            max_price = forward_prices.max()
            min_price = forward_prices.min()
            
            # Long signals - be more lenient
            if max_price >= entry_price + (tp_distance * 0.3):  # 30% of TP
                target.iloc[i] = 1
            # Short signals - be more lenient
            elif min_price <= entry_price - (sl_distance * 0.3):  # 30% of SL
                target.iloc[i] = -1
            # Otherwise remains 0 (hold)

    def _balance_classes(self, features: pd.DataFrame, target: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Balance classes by undersampling majority class"""
        class_counts = target.value_counts()
        min_samples = class_counts.min()

        balanced_features = []
        balanced_target = []

        for class_val in class_counts.index:
            class_mask = target == class_val
            class_features = features[class_mask]
            class_target = target[class_mask]

            # Random undersampling
            if len(class_features) > min_samples:
                sampled_idx = np.random.choice(len(class_features), min_samples, replace=False)
                class_features = class_features.iloc[sampled_idx]
                class_target = class_target.iloc[sampled_idx]

            balanced_features.append(class_features)
            balanced_target.append(class_target)

        return pd.concat(balanced_features), pd.concat(balanced_target)
    
    def train(self, df: pd.DataFrame, test_size: float = 0.2, 
              use_cv: bool = True) -> Dict:
        """
        Train the ML model with cross-validation and hyperparameter tuning
        
        Args:
            df: Historical OHLCV data
            test_size: Test set proportion
            use_cv: Whether to use cross-validation
            
        Returns:
            Training metrics
        """
        logger.info("Training ML signal filter with advanced techniques...")
        
        # Create training data
        features, target = self.create_training_data(df)
        
        if len(features) < 100:
            logger.error("Not enough data for training")
            return {}
        
        # Ensure features are in the correct order (same as feature_columns)
        if hasattr(self, 'feature_columns') and self.feature_columns:
            features = features[self.feature_columns]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, target, test_size=test_size, random_state=42, stratify=target
        )
        
        logger.info(f"Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        if use_cv:
            # Hyperparameter tuning with cross-validation
            self.model = self._train_with_cv(X_train_scaled, y_train)
        else:
            # Simple training with fixed parameters
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
            self.model.fit(X_train_scaled, y_train)
        
        self.is_trained = True
        
        # Evaluate on test set
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)
        
        # Calculate metrics
        metrics = self._calculate_trading_metrics(y_test, y_pred, y_pred_proba)
        
        logger.info(f"Training complete. Test accuracy: {metrics['accuracy']:.2%}")
        logger.info(f"Precision: {metrics['precision']:.2%}, Recall: {metrics['recall']:.2%}")
        logger.info(f"F1 Score: {metrics['f1']:.2%}")
        
        # Save model
        self.save()
        
        return metrics
    
    def _train_with_cv(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train with cross-validation and hyperparameter optimization
        
        Args:
            X_train: Training features
            y_train: Training targets
            
        Returns:
            Best trained model
        """
        from sklearn.model_selection import GridSearchCV
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [5, 10, 15],
            'min_samples_leaf': [3, 5, 10],
            'max_features': ['sqrt', 'log2']
        }
        
        # Use Random Forest with grid search
        rf = RandomForestClassifier(
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        
        # 3-fold cross-validation
        grid_search = GridSearchCV(
            rf, param_grid, cv=3, scoring='f1_macro', n_jobs=-1, verbose=1
        )
        
        logger.info("Performing hyperparameter tuning with 3-fold CV...")
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.3f}")
        
        return grid_search.best_estimator_
    
    def _calculate_trading_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                  y_pred_proba: np.ndarray) -> Dict:
        """
        Calculate comprehensive trading-focused metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities
            
        Returns:
            Dict with metrics
        """
        from sklearn.metrics import classification_report
        
        # Standard ML metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Trading-specific metrics
        # Calculate expected value based on win probability
        win_probabilities = y_pred_proba.max(axis=1)  # Confidence in prediction
        
        # Simulate trading with different confidence thresholds
        thresholds = [0.5, 0.6, 0.7, 0.8]
        threshold_metrics = {}
        
        for threshold in thresholds:
            mask = win_probabilities >= threshold
            if mask.sum() > 0:
                thresh_accuracy = accuracy_score(y_true[mask], y_pred[mask])
                thresh_precision = precision_score(y_true[mask], y_pred[mask], 
                                                 average='macro', zero_division=0)
                coverage = mask.sum() / len(mask)  # % of predictions above threshold
                threshold_metrics[f'thresh_{int(threshold*100)}'] = {
                    'accuracy': thresh_accuracy,
                    'precision': thresh_precision,
                    'coverage': coverage
                }
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'train_size': len(y_true),
            'class_distribution': pd.Series(y_true).value_counts().to_dict(),
            'threshold_metrics': threshold_metrics,
            'classification_report': classification_report(y_true, y_pred, 
                                                         target_names=['sell', 'buy'],
                                                         zero_division=0)
        }
    
    def predict(self, df: pd.DataFrame) -> Dict:
        """
        Predict signal quality for current bar (multi-class: buy/hold/sell)
        
        Args:
            df: Current market data
            
        Returns:
            Dict with prediction and confidence
        """
        if not self.is_trained or self.model is None:
            # Try to load model
            self.load()
        
        if not self.is_trained:
            return {
                'win_probability': 0.5,
                'recommendation': 'hold',
                'confidence': 0.0,
                'signal': 0,
                'probabilities': {'sell': 0.33, 'hold': 0.34, 'buy': 0.33}
            }
        
        # Prepare features for last row
        features = self.prepare_features(df)
        last_features = features.iloc[[-1]]
        
        # Only use features that were used during training (important for feature selection)
        if hasattr(self, 'feature_columns') and self.feature_columns:
            # Filter to only the features used in training
            available_features = [col for col in self.feature_columns if col in last_features.columns]
            if len(available_features) != len(self.feature_columns):
                logger.warning(f"Missing {len(self.feature_columns) - len(available_features)} features used in training")
            last_features = last_features[self.feature_columns]  # This ensures correct order
        else:
            # Fallback to all features if feature_columns not set
            logger.warning("feature_columns not set, using all available features")
        
        # Scale
        last_features_scaled = self.scaler.transform(last_features)
        
        # Predict probabilities for all classes
        probabilities = self.model.predict_proba(last_features_scaled)[0]
        predicted_class = self.model.predict(last_features_scaled)[0]
        
        # Determine number of classes from probabilities length
        n_classes = len(probabilities)
        
        if n_classes == 2:
            # Binary classification (sell/buy only)
            class_names = ['sell', 'buy']
            class_to_signal = {'sell': -1, 'buy': 1}
        else:
            # Multi-class classification
            class_names = ['sell', 'hold', 'buy']
            class_to_signal = {'sell': -1, 'hold': 0, 'buy': 1}
        
        # Get prediction details
        predicted_name = class_names[predicted_class]
        predicted_signal = class_to_signal[predicted_name]
        confidence = probabilities.max()
        
        # Determine recommendation based on confidence
        if confidence >= 0.7:
            recommendation = f"strong_{predicted_name}"
        elif confidence >= 0.6:
            recommendation = predicted_name
        else:
            recommendation = 'hold'
        
        # Calculate win probability (for backward compatibility)
        # For buy signals, win prob is buy probability
        # For sell signals, win prob is sell probability  
        # For hold, it's the hold probability (if available)
        if predicted_signal == 1:
            win_probability = probabilities[-1]  # last probability (buy in both binary and multi-class)
        elif predicted_signal == -1:
            win_probability = probabilities[0]  # sell probability
        else:
            # Hold signal (only in multi-class)
            win_probability = probabilities[1] if n_classes > 2 else probabilities[0]
        
        # Build probabilities dict based on actual classes
        if n_classes == 2:
            prob_dict = {
                'sell': probabilities[0],
                'buy': probabilities[1]
            }
        else:
            prob_dict = {
                'sell': probabilities[0],
                'hold': probabilities[1], 
                'buy': probabilities[2]
            }
        
        return {
            'win_probability': win_probability,
            'recommendation': recommendation,
            'confidence': confidence,
            'signal': predicted_signal,
            'probabilities': prob_dict,
            'feature_importance': dict(zip(
                self.feature_columns,
                self.model.feature_importances_
            )) if self.model else {}
        }
    
    def should_take_trade(self, prediction: Dict, threshold: float = 0.55) -> bool:
        """
        Decide whether to take the trade based on ML prediction
        
        Args:
            prediction: ML prediction dict
            threshold: Minimum win probability
            
        Returns:
            True if trade should be taken
        """
        return prediction['win_probability'] >= threshold
    
    def save(self, filename: str = 'ml_signal_filter.pkl'):
        """Save model to disk"""
        if self.model is None:
            return

        # Handle both absolute paths and relative paths
        if os.path.isabs(filename):
            filepath = filename
        else:
            filepath = os.path.join(self.model_path, filename)
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filename: str = 'ml_signal_filter.pkl') -> bool:
        """Load model from disk"""
        filepath = os.path.join(self.model_path, filename)
        
        if not os.path.exists(filepath):
            logger.warning("No saved model found")
            return False
        
        try:
            data = joblib.load(filepath)
            self.model = data['model']
            self.scaler = data['scaler']
            self.feature_columns = data['feature_columns']
            self.is_trained = True
            logger.info(f"Model loaded from {filepath}")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    # Helper methods
    def _calculate_rsi(self, close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rs = rs.replace([np.inf, -np.inf], np.nan).fillna(0)
        return 100 - (100 / (1 + rs))
    
    def _calculate_macd(self, close: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        macd = ema_12 - ema_26
        signal = macd.ewm(span=9, adjust=False).mean()
        hist = macd - signal
        return macd, signal, hist
    
    def _calculate_adx(self, high: pd.Series, low: pd.Series, 
                       close: pd.Series, period: int = 14) -> pd.Series:
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()
        
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        dx = dx.replace([np.inf, -np.inf], np.nan).fillna(0)
        return dx.rolling(period).mean()
    
    def _calculate_atr(self, high: pd.Series, low: pd.Series, 
                       close: pd.Series, period: int = 14) -> pd.Series:
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(period).mean()
    
    def _calculate_bollinger_bands(self, close: pd.Series, period: int = 20, 
                                   std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        middle = close.rolling(period).mean()
        std = close.rolling(period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower
    
    def _calculate_stochastic(self, high: pd.Series, low: pd.Series, 
                              close: pd.Series, k_period: int = 14,
                              d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
        lowest_low = low.rolling(window=k_period).min()
        highest_high = high.rolling(window=k_period).max()
        k = 100 * (close - lowest_low) / (highest_high - lowest_low)
        k = k.replace([np.inf, -np.inf], np.nan).fillna(50)
        d = k.rolling(window=d_period).mean()
        return k, d
    
    def _calculate_williams_r(self, high: pd.Series, low: pd.Series, 
                              close: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Williams %R oscillator"""
        highest_high = high.rolling(window=period).max()
        lowest_low = low.rolling(window=period).min()
        williams_r = -100 * (highest_high - close) / (highest_high - lowest_low)
        williams_r = williams_r.replace([np.inf, -np.inf], np.nan).fillna(-50)
        return williams_r
