"""
Forex Trading Bot - Web Dashboard
Flask API Backend
"""

import os
import sys
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
import json
import sqlite3
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.csv_loader import CSVDataLoader
from src.intelligence.ml_filter import MLSignalFilter
from src.intelligence.regime_detector import RegimeDetector
from src.intelligence.bot_manager import IntelligentTradingBot
from src.backtester.engine import Backtester
from src.utils.indicators import add_indicators

app = Flask(__name__)
CORS(app)

# db setup
pending_states = {}

def init_rl_db():
    """Create SQLite database for Reinforcement Learning state tracking"""
    conn = sqlite3.connect('rl_experience.db')
    c = conn.cursor()
    c.execute('''
              CREATE TABLE IF NOT EXISTS experiences (
                  ticket INTEGER PRIMARY KEY,
                  symbol TEXT,
                  action INTEGER,
                  confidence REAL,
                  open_price REAL, 
                  close_price REAL,
                  reward REAL,
                  state_json TEXT,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
              )
              ''')
    conn.commit()
    conn.close()

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
MODELS_FOLDER = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max

# Global state
current_df = None
ml_filter = None
training_metrics = None


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'timestamp': datetime.now().isoformat()})


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Upload CSV file for training"""
    global current_df

    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'File must be CSV'}), 400

    # Save file
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Load and process data
    try:
        loader = CSVDataLoader(data_dir=app.config['UPLOAD_FOLDER'])

        # Load CSV - auto-detects format (tick or OHLCV)
        ohlcv_df = loader.load_and_convert(filename, timeframe='1h')

        if ohlcv_df.empty:
            return jsonify({'error': 'Failed to load CSV - file is empty'}), 400

        current_df = ohlcv_df

        # Get statistics
        stats = loader.get_statistics(ohlcv_df)

        return jsonify({
            'success': True,
            'filename': filename,
            'filepath': filepath,
            'statistics': {
                'total_candles': stats['total_candles'],
                'start_date': stats['start_date'],
                'end_date': stats['end_date'],
                'price_range': stats['price_range'],
                'avg_volume': float(stats['avg_volume']) if stats['avg_volume'] else 0
            },
            'message': f'Loaded {stats["total_candles"]} candles from {filename}'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/train', methods=['POST'])
def train_model():
    """Train ML model on uploaded data"""
    global current_df, ml_filter, training_metrics
    
    if current_df is None or current_df.empty:
        return jsonify({'error': 'No data loaded. Please upload a CSV first.'}), 400
    
    try:
        # Get parameters
        sl_pips = int(request.form.get('stop_loss_pips', 50))
        tp_pips = int(request.form.get('take_profit_pips', 100))
        test_size = float(request.form.get('test_size', 0.2))
        
        # Initialize and train
        ml_filter = MLSignalFilter(model_path=MODELS_FOLDER)
        training_metrics = ml_filter.train(current_df, test_size=test_size)
        
        # Get feature importance
        feature_importance = {}
        if ml_filter.model is not None:
            for feat, imp in zip(ml_filter.feature_columns, ml_filter.model.feature_importances_):
                feature_importance[feat] = float(imp)
        
        # Sort by importance
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        
        return jsonify({
            'success': True,
            'metrics': training_metrics,
            'feature_importance': feature_importance,
            'message': f'Model trained with {training_metrics["accuracy"]:.2%} accuracy'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/model/status', methods=['GET'])
def model_status():
    """Get current model status"""
    if ml_filter is None or not ml_filter.is_trained:
        return jsonify({
            'trained': False,
            'message': 'No model trained yet'
        })
    
    return jsonify({
        'trained': True,
        'metrics': training_metrics,
        'message': f'Model trained with {training_metrics["accuracy"]:.2%} accuracy'
    })


@app.route('/api/data/preview', methods=['GET'])
def data_preview():
    """Preview loaded data"""
    if current_df is None or current_df.empty:
        return jsonify({'error': 'No data loaded'}), 400
    
    # Get last 100 rows for preview
    preview_df = current_df.tail(100)
    
    return jsonify({
        'total_rows': len(current_df),
        'columns': list(current_df.columns),
        'preview': preview_df.to_dict('records'),
        'statistics': {
            'mean_close': float(current_df['close'].mean()),
            'std_close': float(current_df['close'].std()),
            'min_close': float(current_df['close'].min()),
            'max_close': float(current_df['close'].max()),
        }
    })


@app.route('/api/data/chart', methods=['GET'])
def get_chart_data():
    """Get candlestick chart data"""
    if current_df is None or current_df.empty:
        return jsonify({'error': 'No data loaded'}), 400
    
    # Get chart data (limit to 200 candles for performance)
    chart_df = current_df.tail(200).copy()
    chart_df.reset_index(inplace=True)
    
    return jsonify({
        'timestamp': chart_df['timestamp'].astype(str).tolist(),
        'open': chart_df['open'].tolist(),
        'high': chart_df['high'].tolist(),
        'low': chart_df['low'].tolist(),
        'close': chart_df['close'].tolist(),
        'volume': chart_df.get('volume', pd.Series([0]*len(chart_df))).tolist()
    })


@app.route('/api/indicators/chart', methods=['GET'])
def get_indicators_chart():
    """Get chart with technical indicators"""
    if current_df is None or current_df.empty:
        return jsonify({'error': 'No data loaded'}), 400
    
    try:
        # Add indicators
        df = add_indicators(current_df.tail(200).copy())
        df.reset_index(inplace=True)
        
        return jsonify({
            'timestamp': df['timestamp'].astype(str).tolist(),
            'close': df['close'].tolist(),
            'sma_20': df['sma_20'].tolist() if 'sma_20' in df.columns else [],
            'ema_20': df['ema_20'].tolist() if 'ema_20' in df.columns else [],
            'bb_upper': df['bb_upper'].tolist() if 'bb_upper' in df.columns else [],
            'bb_lower': df['bb_lower'].tolist() if 'bb_lower' in df.columns else [],
            'rsi': df['rsi_14'].tolist() if 'rsi_14' in df.columns else [],
            'macd': df['macd'].tolist() if 'macd' in df.columns else [],
            'macd_signal': df['macd_signal'].tolist() if 'macd_signal' in df.columns else []
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/backtest', methods=['POST'])
def run_backtest():
    """Run backtest on loaded data"""
    if current_df is None or current_df.empty:
        return jsonify({'error': 'No data loaded'}), 400
    
    try:
        # Get config
        config = {
            'risk': {
                'stop_loss_pips': int(request.form.get('stop_loss_pips', 50)),
                'take_profit_pips': int(request.form.get('take_profit_pips', 100)),
                'risk_percent': float(request.form.get('risk_percent', 1.0)),
            },
            'backtest': {
                'initial_capital': float(request.form.get('initial_capital', 10000)),
                'commission': float(request.form.get('commission', 0.0001)),
                'slippage': int(request.form.get('slippage', 1)),
            },
            'strategies': {
                'ma_crossover': {'enabled': True, 'weight': 0.25},
                'ema_pullback': {'enabled': True, 'weight': 0.25},
                'breakout': {'enabled': True, 'weight': 0.25},
                'donchian': {'enabled': True, 'weight': 0.25},
            }
        }
        
        # Run backtest
        backtester = Backtester(config)
        results = backtester.run(current_df.copy(), 'EUR/USD')
        
        # Process equity curve for chart
        equity_curve = results.get('equity_curve', [])
        equity_data = {
            'equity': [float(e) for e in equity_curve],
            'timestamps': list(range(len(equity_curve)))
        }
        
        return jsonify({
            'success': True,
            'results': {
                'total_trades': results.get('total_trades', 0),
                'win_rate': results.get('win_rate', 0),
                'total_pnl': results.get('total_pnl', 0),
                'total_pnl_percent': results.get('total_pnl_percent', 0),
                'profit_factor': results.get('profit_factor', 0),
                'max_drawdown': results.get('max_drawdown', 0),
                'sharpe_ratio': results.get('sharpe_ratio', 0),
                'initial_capital': results.get('initial_capital', 0),
                'final_capital': results.get('final_capital', 0),
            },
            'equity_curve': equity_data,
            'trades': results.get('trades', [])[:20]  # Last 20 trades
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/regime', methods=['GET'])
def detect_regime():
    """Detect current market regime"""
    if current_df is None or current_df.empty:
        return jsonify({'error': 'No data loaded'}), 400
    
    try:
        detector = RegimeDetector()
        regime_result = detector.detect(current_df)
        
        return jsonify({
            'regime': regime_result['regime'].value,
            'confidence': regime_result['confidence'],
            'metrics': regime_result['metrics'],
            'recommended_strategies': regime_result['recommended_strategies']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict', methods=['GET'])
def predict():
    """Get ML prediction on current data"""
    if current_df is None or current_df.empty:
        return jsonify({'error': 'No data loaded'}), 400
    
    if ml_filter is None or not ml_filter.is_trained:
        return jsonify({'error': 'Model not trained yet'}), 400
    
    try:
        prediction = ml_filter.predict(current_df)
        
        return jsonify({
            'win_probability': prediction['win_probability'],
            'recommendation': prediction['recommendation'],
            'confidence': prediction['confidence'],
            'feature_importance': prediction.get('feature_importance', {})
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/features', methods=['GET'])
def get_features():
    """Get feature importance data"""
    if ml_filter is None or not ml_filter.is_trained:
        return jsonify({'error': 'Model not trained'}), 400
    
    feature_importance = {}
    if ml_filter.model is not None:
        for feat, imp in zip(ml_filter.feature_columns, ml_filter.model.feature_importances_):
            feature_importance[feat] = float(imp)
    
    # Sort by importance
    sorted_features = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
    
    return jsonify({
        'features': sorted_features
    })


@app.route('/api/confusion_matrix', methods=['GET'])
def get_confusion_matrix():
    """Get confusion matrix data"""
    if training_metrics is None:
        return jsonify({'error': 'No training metrics available'}), 400
    
    # We need to recalculate to get confusion matrix
    if current_df is None or ml_filter is None:
        return jsonify({'error': 'Data or model not available'}), 400
    
    try:
        from sklearn.metrics import confusion_matrix, classification_report
        import numpy as np
        
        # Prepare test data
        features, target = ml_filter.create_training_data(current_df)
        
        if len(features) < 100:
            return jsonify({'error': 'Not enough data'}), 400
        
        # Split same as training
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            features, target, test_size=0.2, random_state=42, stratify=target
        )
        
        # Scale and predict
        X_test_scaled = ml_filter.scaler.transform(X_test)
        y_pred = ml_filter.model.predict(X_test_scaled)
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        return jsonify({
            'confusion_matrix': cm.tolist(),
            'labels': ['Loss (0)', 'Win (1)'],
            'report': classification_report(y_test, y_pred, output_dict=True)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/mql5/predict', methods=['POST'])
def mql5_predict():
    """Stateless Prediction: Evaluates a batch of candles sent directly from MT5"""
    global ml_filter, pending_states
   
    
    try:
        payload = request.get_json()
        
        # We now look for the 'data' array inside the payload
        if not payload or 'data' not in payload:
            return jsonify({'error': 'No data array provided. Check MQL5 bridge.'}), 400
            
        symbol = payload.get('symbol', 'EURUSD')
            
        # 1. Check if model is trained
        if ml_filter is None or not ml_filter.is_trained:
            # Try to load model
            ml_filter = MLSignalFilter(model_path=MODELS_FOLDER)
            ml_filter.load()
        
        if ml_filter is None or not ml_filter.is_trained:
            return jsonify({
                'signal': 0,
                'win_probability': 0.5,
                'recommendation': 'HOLD',
                'confidence': 0.0,
                'stop_loss': 0.0,
                'take_profit': 0.0,
                'message': 'Model not trained'
            })

        # 2. Build DataFrame directly from the MT5 payload batch
        current_df = pd.DataFrame(payload['data'])
        
        # Ensure price and volume columns are proper numbers
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col in current_df.columns:
                current_df[col] = current_df[col].astype(float)
            
        # 3. Setup default prediction
        prediction = {
            'signal': 0,
            'win_probability': 0.5,
            'recommendation': 'HOLD',
            'confidence': 0.0,
            'stop_loss': 0.0,
            'take_profit': 0.0
        }
        
        # 4. Generate actual prediction using the stateless batch
        if len(current_df) >= 20:
            pred = ml_filter.predict(current_df)
            prediction['win_probability'] = float(pred.get('win_probability', 0.5))
            prediction['recommendation'] = pred.get('recommendation', 'HOLD')
            prediction['confidence'] = float(pred.get('confidence', 0.0))
            
            # Determine signal directly from the ML model's text recommendation
            rec_string = prediction['recommendation'].lower()
            
            if 'buy' in rec_string:
                prediction['signal'] = 1   # BUY
            elif 'sell' in rec_string:
                prediction['signal'] = -1  # SELL
            else:
                prediction['signal'] = 0   # HOLD
            
            # Calculate SL/TP using the *newest* candle in our batch
            close_price = current_df['close'].iloc[-1]
            symbol_upper = symbol.upper()
            if 'XAU' in symbol_upper:
                pip_value = 0.01    # Gold uses the 2nd decimal place
            elif 'JPY' in symbol_upper:
                pip_value = 0.01    # Yen pairs also use the 2nd decimal place
            else:
                pip_value = 0.0001  # Standard Forex pairs use the 4th decimal place
            
            
            sl_pips = 50
            tp_pips = 100
            
            if prediction['signal'] > 0:
                prediction['stop_loss'] = close_price - (sl_pips * pip_value)
                prediction['take_profit'] = close_price + (tp_pips * pip_value)
            elif prediction['signal'] < 0:
                prediction['stop_loss'] = close_price + (sl_pips * pip_value)
                prediction['take_profit'] = close_price - (tp_pips * pip_value)
                
        pending_states[symbol] = {
            'state': current_df.to_json(orient='records'),
            'action': prediction['signal'],
            'confidence': prediction['confidence']
        }
                
        from datetime import datetime
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 📥 STATELESS PAYLOAD RECEIVED:")
        print(f"   Symbol: {symbol} | Candles Processed: {len(current_df)} | Latest Close: {current_df['close'].iloc[-1]}")
        print(f"   Prediction: {prediction}")
        return jsonify(prediction)
        
    except Exception as e:
        import traceback
        from datetime import datetime
        print(f"Prediction Error: {traceback.format_exc()}")
        return jsonify({
            'error': str(e),
            'signal': 0,
            'win_probability': 0.5,
            'recommendation': 'HOLD',
            'confidence': 0.0,
            'stop_loss': 0.0,
            'take_profit': 0.0
        }), 500
 
@app.route('/api/mql5/trade_opened', methods=['POST'])
def mql5_trade_opened():
    """MT5 calls this the millisecond a trade successfully opens"""
    try:
        data = request.get_json()
        ticket = data.get('ticket')
        symbol = data.get('symbol')
        open_price = float(data.get('open_price', 0.0))
        
        global pending_states
        if symbol in pending_states:
            state_data = pending_states[symbol]
            
            # Save permanently to SQLite
            conn = sqlite3.connect('rl_experience.db')
            c = conn.cursor()
            c.execute('''
                INSERT OR REPLACE INTO experiences 
                (ticket, symbol, action, confidence, open_price, state_json) 
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (ticket, symbol, state_data['action'], state_data['confidence'], open_price, state_data['state']))
            conn.commit()
            conn.close()
            
            print(f"💾 RL State Saved! Ticket #{ticket} locked into memory.")
            
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
           
        
@app.route('/api/mql5/reward', methods=['POST'])
def mql5_reward():
    """Receive trade results (Profit/Loss) from MQL5 EA to close the RL loop"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
            
        # Extract trade data
        ticket = data.get('ticket', 'Unknown')
        symbol = data.get('symbol', 'Unknown')
        trade_type = data.get('type', 'Unknown')
        profit = float(data.get('profit', 0.0))
        open_price = float(data.get('open_price', 0.0))
        close_price = float(data.get('close_price', 0.0))
        
        # 🚨 Print to terminal so we can verify the loop is closed
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 💰 REWARD RECEIVED FROM MT5:")
        print(f"   Ticket: {ticket} | Symbol: {symbol} | Type: {trade_type}")
        print(f"   Open: {open_price} | Close: {close_price}")
        
        # Highlight profit in green and loss in red (using terminal color codes)
        if profit >= 0:
            print(f"   Result: \033[92m+${profit:.2f} (WIN)\033[0m")
        else:
            print(f"   Result: \033[91m-${abs(profit):.2f} (LOSS)\033[0m")
            
        conn = sqlite3.connect('rl_experience.db')
        c = conn.cursor()
        c.execute("UPDATE experiences SET reward = ?, close_price = ? WHERE ticket = ?", 
                 (profit, close_price, ticket))
        conn.commit()
        conn.close()
        
        print(f"🔗 Loop Closed: Reward attached to Ticket #{ticket} in database.")

        return jsonify({'success': True, 'message': 'Reward received and logged'})
        
    except Exception as e:
        import traceback
        print(f"Reward Error: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500
        

        
        
if __name__ == '__main__':
    print("=" * 60)
    print("Forex Trading Bot - Web Dashboard API")
    print("=" * 60)
    
    # initialize the RL Database
    init_rl_db()
    print("Initialized RL experience database")
    print("Starting server at http://localhost:5000")
    print("Open dashboard at http://localhost:5001")
    print("=" * 60)
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000, threaded=True)
