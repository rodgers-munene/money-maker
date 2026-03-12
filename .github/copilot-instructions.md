# AI Coding Agent Instructions - Forex Trading Bot

## Project Overview
This is an AI-powered Forex trading bot with ML signal filtering, adaptive strategy selection, and smart exit management. The bot implements multiple trading strategies (MA crossover, EMA pullback, breakout, Donchian) with intelligent features like market regime detection, multi-timeframe analysis, and portfolio optimization.

## Architecture Overview
- **Modular Design**: Core components in `src/` (strategies, intelligence, backtester, execution, risk, data, utils)
- **Entry Points**: `main.py` for CLI, `dashboard/app.py` for web interface
- **Data Flow**: CSV → DataHandler → StrategyManager → Intelligence modules → Backtester/ExecutionEngine
- **Integration**: MQL5 bridge for MetaTrader 5, Flask dashboard, Oanda API support

## Key Components & Patterns

### Configuration Management
- **File**: `config.yaml`
- **Pattern**: Hierarchical YAML with sections for risk, strategies, intelligence features
- **Example**: Strategy weights, risk percentages, ML parameters all configurable
- **Usage**: Load via `yaml.safe_load()`, access with `config.get('section', {}).get('key', default)`

### Strategy Implementation
- **Location**: `src/strategies/`
- **Pattern**: Each strategy inherits from base class, implements `generate_signals()` method
- **Example**: `MACrossover` class with `fast_period`, `slow_period`, and `weight` attributes
- **Integration**: `StrategyManager` combines signals using weighted voting

### Intelligence Modules
- **Location**: `src/intelligence/`
- **Pattern**: Specialized AI components (regime_detector, ml_filter, smart_exit, portfolio_optimizer)
- **Key Classes**: `MLSignalFilter` (Random Forest), `RegimeDetector` (ADX+ATR+Bollinger), `SmartExitManager`
- **Data Flow**: Strategies → Intelligence filtering → Risk management → Execution

### Backtesting Engine
- **File**: `src/backtester/engine.py`
- **Pattern**: `Backtester` class processes OHLCV data, simulates trades with commission/slippage
- **Trade Representation**: `Trade` dataclass with entry/exit times, P&L, metadata
- **Results**: Dictionary with win rate, total P&L, drawdown, trade statistics

### Data Handling
- **CSV Format**: `Pair,Timestamp,Bid,Ask` (tick data converted to OHLCV)
- **Loader**: `CSVDataLoader` handles format detection and timeframe conversion
- **Indicators**: `add_indicators()` function from `src/utils/indicators.py` adds TA-Lib calculations

## Critical Developer Workflows

### ML Model Training
```bash
# Train on historical CSV data
python train_ml.py --csv EURUSD-2026-01.csv --timeframe 1h

# Model saved to models/ directory as .pkl files
# Features: ADX, EMA slope, ATR, price change, volume
```

### Backtesting
```bash
# CSV backtest
python main.py --csv EURUSD-2026-01.csv --timeframe 1h

# Multi-pair backtest
python main.py --mode backtest --pairs EUR/USD,GBP/USD
```

### Web Dashboard
```bash
# Install dependencies
pip install -r requirements_dashboard.txt

# Start Flask app
./start_dashboard.sh

# Access at http://localhost:5001
```

### Live Trading Setup
```bash
# Requires API credentials in environment variables
export OANDA_API_KEY="your_key"
export OANDA_ACCOUNT_ID="your_account"

python main.py --mode live --pairs EUR/USD --risk-percent 1
```

## Project-Specific Conventions

### Logging
- **Library**: loguru (not standard logging)
- **Pattern**: `logger.info()`, `logger.error()`, `logger.warning()`
- **Configuration**: Console + file handlers, daily rotation
- **Setup**: `setup_logging(config)` in main.py

### Error Handling
- **Pattern**: Try/except blocks with logger.exception()
- **Data Validation**: Check for None/empty DataFrames early
- **API Errors**: Graceful fallback for network issues

### Code Organization
- **Imports**: Relative imports within src/ (`from ..strategies.manager import StrategyManager`)
- **Constants**: Magic numbers moved to config.yaml
- **Type Hints**: Extensive use of `typing` module (Dict, List, Optional, Tuple)

### Testing
- **Location**: `test_*.py` files in root
- **Pattern**: `test_intelligence.py` for integration testing
- **Focus**: End-to-end functionality, not unit tests

## Integration Points

### MetaTrader 5 (MQL5)
- **Files**: `mql5/ForexMLBot.mq5`, `mql5/PythonBridge.mqh`
- **Communication**: HTTP requests to localhost:5000
- **Setup**: Enable WebRequest in MT5 for localhost URLs

### External APIs
- **Oanda**: REST API for live trading
- **CCXT**: Unified crypto exchange interface (fallback option)
- **Configuration**: API keys via environment variables

### Web Dashboard
- **Framework**: Flask with CORS
- **Endpoints**: `/api/upload`, `/api/train`, `/api/backtest`, `/api/predict`
- **File Upload**: CSV files stored in `dashboard/uploads/`
- **Models**: ML models in `dashboard/models/`

## Common Patterns & Gotchas

### DataFrame Handling
- **Index**: DatetimeIndex for OHLCV data
- **Columns**: ['open', 'high', 'low', 'close', 'volume']
- **Missing Data**: Use `fillna()` or `dropna()` appropriately
- **Memory**: Large CSVs may need chunked processing

### Signal Generation
- **Format**: +1 (buy), -1 (sell), 0 (no signal)
- **Weighting**: Strategies have `weight` attribute for voting
- **Filtering**: ML model predicts signal probability (target >60%)

### Position Sizing
- **Risk-Based**: `risk_percent` of capital per trade
- **Kelly Criterion**: Optional optimization in portfolio_optimizer
- **Correlation**: Reduce size for correlated pairs

### Exit Management
- **Types**: Stop loss, take profit, trailing stop, partial close, breakeven
- **Configuration**: `ExitConfig` dataclass with pips thresholds
- **Logic**: `SmartExitManager.update_exits()` called on each bar

## File Structure Reference
```
src/
├── intelligence/     # AI/ML components
├── strategies/       # Trading strategies
├── backtester/       # Historical testing
├── execution/        # Live/paper trading
├── risk/            # Risk management
├── data/            # Data loading/conversion
└── utils/           # Technical indicators

dashboard/           # Flask web app
├── uploads/         # User CSV files
└── models/          # Trained ML models

mql5/               # MetaTrader integration
models/             # ML model storage
data/               # Historical data
logs/               # Trading logs
results/            # Backtest outputs
```</content>
<parameter name="filePath">/home/rodgers/Desktop/money_maker_1.0/.github/copilot-instructions.md