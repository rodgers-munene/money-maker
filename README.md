# Forex Trading Bot - High Accuracy (Intelligent)

A professional **AI-powered** Forex trading bot implementing multiple strategies with ML filtering, adaptive strategy selection, and smart exit management.

## 🚀 Intelligent Features (10 Phases)

### Phase 1: Adaptive Strategy Selection
- **Market Regime Detection** using ADX, ATR, and Bollinger Bands
- Dynamically weights strategies based on market conditions
- Strong trends → MA Crossover + EMA Pullback
- Ranging markets → Donchian Channel

### Phase 2: Multi-Timeframe Analysis
- Analyzes confluence across 15m, 1h, 4h timeframes
- Higher timeframe trend filter
- Only takes trades when timeframes align

### Phase 3: ML Signal Filtering
- **Random Forest classifier** predicts trade win probability
- Trains on historical data automatically
- Filters out low-probability signals
- Target: >60% win probability for entry

### Phase 4: Dynamic Position Sizing
- Confidence-adjusted position sizing
- Higher confidence = larger position
- Kelly Criterion optimization
- Correlation-based size reduction

### Phase 5: Smart Exit Management
- **Trailing stops** that activate after profit
- **Partial closes** at multiple targets
- Auto-move to **breakeven**
- Time-based exits for stale trades

### Phase 6: Portfolio Optimization
- Correlation matrix analysis
- Risk budgeting across positions
- Currency exposure limits
- Maximum 5 concurrent positions

### Phase 7: Breakeven Protection
- Auto-moves SL to entry after X pips profit
- Protects winning trades

### Phase 8: Time-Based Exits
- Closes trades that don't profit within N bars
- Reduces opportunity cost

### Phase 9: Signal Reversal Exits
- Exits when strategies reverse
- Cuts losses quickly on wrong entries

### Phase 10: Continuous Learning
- ML model retrains on new data
- Adapts to changing market conditions

---

## Strategies Implemented

1. **Moving Average Crossover** - Golden/Death cross signals
2. **EMA Pullback** - Entry on pullback to EMA in trending market
3. **Breakout** - Break above/below previous high/low
4. **Donchian Channel Breakout** - 20-period high/low breakout

---

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 🌐 Web Dashboard (Recommended)

```bash
# Install dashboard dependencies
pip install -r requirements_dashboard.txt

# Start the dashboard
./start_dashboard.sh

# Open browser at http://localhost:5001
```

The web dashboard provides:
- 📁 Easy CSV file upload
- 🧠 Visual ML model training
- 📉 Interactive price charts
- 🎯 Model performance metrics
- 📊 Backtest results with equity curve
- 🔮 Real-time predictions

See [DASHBOARD_GUIDE.md](DASHBOARD_GUIDE.md) for detailed instructions.

---

### Command Line

#### Backtest with CSV Data
```bash
# Using your historical CSV file
python main.py --csv EURUSD-2026-01.csv --timeframe 1h

# Train ML model first
python train_ml.py --csv EURUSD-2026-01.csv --timeframe 1h

# Test all intelligence features
python test_intelligence.py
```

### Paper Trading
```bash
python main.py --mode paper --pairs EUR/USD,GBP/USD,USD/JPY
```

### Backtesting
```bash
python main.py --mode backtest --pairs EUR/USD --start-date 2024-01-01
```

### Live Trading (use with caution)
```bash
python main.py --mode live --pairs EUR/USD,GBP/USD --risk-percent 1
```

---

## Configuration

Edit `config.yaml` to customize:
- Risk management settings
- Strategy parameters
- Intelligence features (trailing stop, partial close, etc.)
- API credentials

### Intelligence Configuration
```yaml
intelligence:
  trailing_stop: true
  trailing_activation: 25      # Activate after 25 pips profit
  partial_close: true
  partial_close_pct: 50        # Close 50% at first target
  breakeven: true
  breakeven_activation: 25     # Move to BE after 25 pips
```

---

## Project Structure

```
money_maker_1.0/
├── main.py                    # Entry point
├── test_intelligence.py       # Intelligence test script
├── config.yaml                # Configuration file
├── requirements.txt           # Dependencies
├── README.md                  # Documentation
├── EURUSD-2026-01.csv         # Historical data
├── src/
│   ├── data/                  # Market data handlers
│   │   ├── data_handler.py
│   │   └── csv_loader.py      # CSV data loader
│   ├── strategies/            # Trading strategies
│   │   ├── ma_crossover.py
│   │   ├── ema_pullback.py
│   │   ├── breakout.py
│   │   ├── donchian.py
│   │   └── manager.py
│   ├── backtester/            # Backtesting engine
│   ├── execution/             # Order execution
│   ├── risk/                  # Risk management
│   ├── utils/                 # Technical indicators
│   └── intelligence/          # AI/ML modules ⭐
│       ├── regime_detector.py # Market regime detection
│       ├── mtf_analyzer.py    # Multi-timeframe analysis
│       ├── ml_filter.py       # ML signal filtering
│       ├── smart_exit.py      # Smart exit management
│       ├── portfolio_optimizer.py
│       └── bot_manager.py     # Main intelligent bot
├── logs/                      # Trading logs
├── data/                      # Historical data storage
├── models/                    # Trained ML models
└── results/                   # Backtest results
```

---

## Test Results

### ML Model Performance
- **Accuracy**: 68.63%
- **Precision**: 50.00%
- **Recall**: 62.50%
- **Top Features**: ADX, EMA Slope, ATR, Price Change

### Regime Detection
- Detects: Strong Trend, Weak Trend, Ranging, Volatile Breakout
- Adapts strategy weights automatically

### Smart Exit Demo
- Trailing stop activates at 25 pips
- Partial close at 50 pips (50% position)
- Final TP at 100 pips
- **Result**: Higher average win, protected profits

---

## CSV Data Format

The bot supports tick data CSV format:
```
EUR/USD,20260101 18:02:25.204,1.17286,1.17567
Pair, Timestamp, Bid, Ask
```

Automatically converts to OHLCV candles at any timeframe.

---

## Disclaimer

**Trading Forex involves substantial risk of loss and is not suitable for all investors.**
This bot is for educational purposes. Always test thoroughly before using real capital.

Past performance does not guarantee future results. The ML model is trained on historical data and may not predict future market behavior accurately.
