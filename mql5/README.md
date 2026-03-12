# MQL5 Expert Advisor - Forex ML Bot

## 📁 Files

- `ForexMLBot.mq5` - Main Expert Advisor
- `PythonBridge.mqh` - HTTP client library for Python API communication

---

## ⚙️ Installation

### Step 1: Copy Files to MT5

1. **Find your MetaTrader 5 installation folder:**
   - Default: `C:\Program Files\MetaTrader 5\`
   - Or check: MT5 → File → Open Data Folder

2. **Copy files:**
   ```
   Copy ForexMLBot.mq5 to:
   C:\Program Files\MetaTrader 5\MQL5\Experts\
   
   Copy PythonBridge.mqh to:
   C:\Program Files\MetaTrader 5\MQL5\Include\
   ```

3. **Restart MT5** or right-click Navigator → Refresh

---

### Step 2: Enable WebRequest

**CRITICAL:** MT5 blocks HTTP requests by default. You must allow localhost:

1. In MT5: **Tools** → **Options** (or press Ctrl+O)
2. Go to **Expert Advisors** tab
3. Check: ✅ **Allow WebRequest for listed URL:**
4. Click **Add** and enter:
   ```
   http://localhost:5000
   ```
5. Click **OK**

---

### Step 3: Compile EA

1. In MT5, press **F4** to open MetaEditor
2. Navigate to: `Experts` → `ForexMLBot.mq5`
3. Double-click to open
4. Click **Compile** button (or F7)
5. Check for "0 errors" in compilation log

---

## 🚀 Usage

### Start Python API

**Before running the EA**, start the Python API:

```bash
cd /home/rodgers/Desktop/money_maker_1.0
python dashboard/app.py
```

You should see:
```
Starting server at http://localhost:5000
```

### Attach EA to Chart

1. In MT5, open chart (e.g., EURUSD H1)
2. In Navigator → Expert Advisors → Find **ForexMLBot**
3. Drag to chart
4. In settings dialog:
   - ✅ Check "Allow Algo Trading"
   - ✅ Check "Allow DLL imports"
5. Click **OK**

### Verify It's Working

Look for these signs:
- 😊 Smiley face in top-right of chart
- Chart comment showing:
  ```
  ========== Forex ML Bot ==========
  Symbol: EURUSD
  Signal: 🟢 BUY
  Win Probability: 72.5%
  ```

---

## ⚙️ EA Settings

### Python API Settings
| Setting | Default | Description |
|---------|---------|-------------|
| PythonAPI_URL | http://localhost:5000 | Python API address |
| API_Timeout | 5000 | Request timeout (ms) |

### Trading Settings
| Setting | Default | Description |
|---------|---------|-------------|
| LotSize | 0.1 | Trade lot size |
| StopLossPips | 50 | Stop loss in pips |
| TakeProfitPips | 100 | Take profit in pips |
| MinWinProbability | 0.60 | Only trade if win prob ≥ 60% |

### Risk Management
| Setting | Default | Description |
|---------|---------|-------------|
| UseTrailingStop | true | Enable trailing stop |
| TrailingStartPips | 25 | Activate trailing after X pips profit |
| TrailingStopPips | 20 | Trailing distance |
| UseBreakEven | true | Move SL to breakeven |
| BreakEvenPips | 25 | BE activation point |

---

## 📊 How It Works

### Signal Flow

```
MT5 (MQL5)                    Python API
    │                              │
    │  1. Send OHLCV data          │
    ├─────────────────────────────>│
    │                              │ 2. Calculate features
    │                              │ 3. Run ML model
    │                              │ 4. Get prediction
    │  5. Return signal            │
    │<─────────────────────────────┤
    │                              │
    │  6. Execute trade            │
```

### Request/Response Example

**MQL5 sends:**
```json
{
    "symbol": "EURUSD",
    "timeframe": "H1",
    "open": 1.0850,
    "high": 1.0865,
    "low": 1.0845,
    "close": 1.0860,
    "volume": 1000
}
```

**Python returns:**
```json
{
    "signal": 1,
    "win_probability": 0.72,
    "recommendation": "BUY",
    "confidence": 0.65,
    "stop_loss": 1.0810,
    "take_profit": 1.0910
}
```

---

## 🧪 Testing

### On Demo Account (Recommended)

1. Open **Demo** account in MT5
2. Attach EA to EURUSD H1 chart
3. Monitor for 24-48 hours
4. Check trading history

### In Strategy Tester

**Note:** Backtesting requires historical data synchronization between MT5 and Python.

1. In MT5: View → Strategy Tester
2. Select: ForexMLBot
3. Symbol: EURUSD
4. Timeframe: H1
5. Date range: Last 3 months
6. ✅ Check "Optimization" (optional)
7. Click **Start**

---

## 🐛 Troubleshooting

### "WebRequest failed" or "Connection refused"

**Cause:** Python API not running or URL not allowed

**Solution:**
```bash
# 1. Start Python API
python dashboard/app.py

# 2. Verify URL is allowed in MT5
# Tools → Options → Expert Advisors → Allow WebRequest
# Add: http://localhost:5000
```

### "Cannot load model" or "Model not trained"

**Cause:** ML model not trained

**Solution:**
```bash
# Train model first
python train_ml.py --csv EURUSD-2026-01.csv --timeframe 1h

# Or use dashboard
./start_dashboard.sh
# Upload CSV → Train Model
```

### EA shows red X (not smiling)

**Cause:** Compilation error or EA not enabled

**Solution:**
1. Check MT5 top toolbar → "Algo Trading" is enabled (green)
2. Check Experts tab for errors
3. Recompile in MetaEditor

### No trades being opened

**Possible causes:**
- Win probability below MinWinProbability threshold
- No clear signal (HOLD)
- Already have open position
- API connection issue

**Check:**
- Chart comment shows current signal
- Experts log for messages
- Python API logs

---

## 📈 Performance Tips

### Optimize for Your Broker

Different brokers have different spreads. Adjust:

```mql5
input int Slippage = 3;  // Increase for high-spread brokers
input double MinWinProbability = 0.65;  // Higher = fewer but better trades
```

### Timeframe Selection

Best timeframes for this EA:
- **H1** (recommended) - Good balance
- **H4** - Fewer signals, higher accuracy
- **M15** - More signals, lower accuracy

### Symbol Selection

Works best on major pairs:
- EURUSD ✅
- GBPUSD ✅
- USDJPY ✅
- AUDUSD ✅

---

## 🔐 Security

⚠️ **Important Security Notes:**

1. **Only run on localhost** - Don't expose Python API to internet
2. **No authentication** - API assumes localhost trust
3. **Test on demo first** - Always test before live trading
4. **Monitor closely** - Check trades daily

---

## 📞 Support

### Logs Location

**MT5 Logs:**
- MT5 → Toolbox → Experts tab
- Or: `C:\Users\[YourName]\AppData\Roaming\MetaQuotes\Terminal\[ID]\logs\`

**Python Logs:**
- `logs/trading_[date].log`

### Common Error Codes

| Code | Meaning | Solution |
|------|---------|----------|
| 404 | Endpoint not found | Check API URL |
| 500 | Server error | Check Python logs |
| -1 | Connection failed | Start Python API |
| 10004 | Invalid trade | Check lot size |

---

## 🎯 Next Steps

1. ✅ Install files to MT5
2. ✅ Enable WebRequest
3. ✅ Start Python API
4. ✅ Train ML model
5. ✅ Test on demo account
6. ✅ Monitor performance
7. ⚠️ Go live (with caution!)

---

**Happy Trading! 🚀**
