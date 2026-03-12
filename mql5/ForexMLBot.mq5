//+------------------------------------------------------------------+
//| ForexMLBot.mq5                                                   |
//| ML-Powered Forex Trading Expert Advisor                          |
//| Uses Python API for signal generation                            |
//+------------------------------------------------------------------+
#property copyright "Forex Trading Bot"
#property link      "https://github.com/forex-ml-bot"
#property version   "1.00"
#property strict

//--- Include Python Bridge
#include <PythonBridge.mqh>

//--- Input Parameters
input group "=== Python API Settings ==="
input string   PythonAPI_URL       = "http://localhost:5000";  // Python API URL
input int      API_Timeout         = 5000;                     // Timeout (ms)

input group "=== Trading Settings ==="
input double   LotSize             = 0.1;                      // Lot Size
input int      StopLossPips        = 50;                       // Stop Loss (pips)
input int      TakeProfitPips      = 100;                      // Take Profit (pips)
input double   MinWinProbability   = 0.60;                     // Min Win Probability
input int      MagicNumber         = 202601;                   // Magic Number
input int      Slippage            = 3;                        // Slippage (pips)

input group "=== Risk Management ==="
input bool     UseTrailingStop     = true;                     // Use Trailing Stop
input int      TrailingStartPips   = 25;                       // Activate at (pips)
input int      TrailingStopPips    = 20;                       // Trailing distance (pips)
input bool     UseBreakEven        = true;                     // Move to BE
input int      BreakEvenPips       = 25;                       // BE activation (pips)

input group "=== Advanced ==="
input ENUM_TIMEFRAMES SignalTimeframe = PERIOD_H1;             // Signal Timeframe
input bool     ShowComments        = true;                     // Show chart comments
input bool     DebugMode           = false;                    // Debug logging

//--- Global Variables
PythonBridge pyBridge;
datetime lastBarTime = 0;
int currentSignal = 0;
double currentWinProb = 0.0;
double currentStopLoss = 0.0;
double currentTakeProfit = 0.0;

//+------------------------------------------------------------------+
//| Expert initialization function                                   |
//+------------------------------------------------------------------+
int OnInit()
{
    Print("=== Forex ML Bot Initializing ===");
    Print("Python API: ", PythonAPI_URL);
    Print("Symbol: ", _Symbol, " | Timeframe: ", EnumToString(Timeframe()));
    Print("Lot Size: ", LotSize, " | SL: ", StopLossPips, " | TP: ", TakeProfitPips);
    
    // Initialize Python Bridge
    pyBridge.SetTimeout(API_Timeout);
    pyBridge.SetBaseURL(PythonAPI_URL);
    
    // Check connection
    if(!pyBridge.CheckHealth())
    {
        Print("❌ WARNING: Cannot connect to Python API at ", PythonAPI_URL);
        Print("Please start the API: python dashboard/app.py");
        // Don't fail init, will retry on tick
    }
    else
    {
        Print("✅ Connected to Python API");
    }
    
    Print("=== Forex ML Bot Ready ===");
    return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                 |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
    Print("Forex ML Bot shutting down. Reason: ", reason);
    Comment("");
}

//+------------------------------------------------------------------+
//| Expert tick function                                             |
//+------------------------------------------------------------------+
void OnTick()
{
    // Check for new bar
    datetime currentBarTime = iTime(_Symbol, Timeframe(), 0);
    
    if(currentBarTime == lastBarTime)
        return;  // No new bar
    
    lastBarTime = currentBarTime;
    
    // Get latest candle data
    MqlTick tick;
    if(!SymbolInfoTick(_Symbol, tick))
    {
        Print("Error getting tick");
        return;
    }
    
    // Get OHLCV for last completed candle
    double open[], high[], low[], close[];
    long volume[];
    
    ArraySetAsSeries(open, true);
    ArraySetAsSeries(high, true);
    ArraySetAsSeries(low, true);
    ArraySetAsSeries(close, true);
    ArraySetAsSeries(volume, true);
    
    if(CopyOHLCV(_Symbol, Timeframe(), 1, 2, open, high, low, close) < 2)
    {
        Print("Error copying OHLCV");
        return;
    }
    
    if(CopyTickVolume(_Symbol, Timeframe(), 1, 1, volume) < 1)
    {
        Print("Error copying volume");
        return;
    }
    
    // Send to Python API for prediction
    SignalData signalData;
    signalData.symbol = _Symbol;
    signalData.timeframe = EnumToString(Timeframe());
    signalData.open = open[1];
    signalData.high = high[1];
    signalData.low = low[1];
    signalData.close = close[1];
    signalData.volume = (double)volume[0];
    
    SignalResponse response;
    if(pyBridge.GetPrediction(signalData, response))
    {
        currentSignal = response.signal;
        currentWinProb = response.win_probability;
        currentStopLoss = response.stop_loss;
        currentTakeProfit = response.take_profit;
        
        if(DebugMode)
        {
            Print("Signal: ", response.signal, 
                  " | Win Prob: ", response.win_probability,
                  " | Recommendation: ", response.recommendation);
        }
        
        // Execute trade if signal is strong enough
        if(MathAbs(response.signal) > 0 && response.win_probability >= MinWinProbability)
        {
            ExecuteTrade(response);
        }
    }
    else
    {
        Print("Failed to get prediction from Python API");
    }
    
    // Manage existing positions
    ManagePositions(tick.bid, tick.ask);
    
    // Update chart comment
    if(ShowComments)
    {
        UpdateChartComment(response);
    }
}

//+------------------------------------------------------------------+
//| Execute trade based on signal                                    |
//+------------------------------------------------------------------+
void ExecuteTrade(const SignalResponse &response)
{
    // Check if we already have a position
    if(PositionsTotal() > 0)
    {
        if(DebugMode)
            Print("Position already open, skipping");
        return;
    }
    
    // Calculate SL/TP
    double sl = 0, tp = 0;
    double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
    int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
    
    if(response.signal > 0)  // BUY
    {
        double price = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
        
        if(response.stop_loss > 0)
            sl = response.stop_loss;
        else
            sl = NormalizeDouble(price - StopLossPips * point, digits);
        
        if(response.take_profit > 0)
            tp = response.take_profit;
        else
            tp = NormalizeDouble(price + TakeProfitPips * point, digits);
        
        OpenPosition(ORDER_TYPE_BUY, price, sl, tp);
    }
    else if(response.signal < 0)  // SELL
    {
        double price = SymbolInfoDouble(_Symbol, SYMBOL_BID);
        
        if(response.stop_loss > 0)
            sl = response.stop_loss;
        else
            sl = NormalizeDouble(price + StopLossPips * point, digits);
        
        if(response.take_profit > 0)
            tp = response.take_profit;
        else
            tp = NormalizeDouble(price - TakeProfitPips * point, digits);
        
        OpenPosition(ORDER_TYPE_SELL, price, sl, tp);
    }
}

//+------------------------------------------------------------------+
//| Open a position                                                  |
//+------------------------------------------------------------------+
void OpenPosition(ENUM_ORDER_TYPE orderType, double price, double sl, double tp)
{
    MqlTradeRequest request = {};
    MqlTradeResult result = {};
    
    request.action = TRADE_ACTION_DEAL;
    request.symbol = _Symbol;
    request.volume = LotSize;
    request.type = orderType;
    request.price = price;
    request.sl = sl;
    request.tp = tp;
    request.deviation = Slippage;
    request.magic = MagicNumber;
    request.type_filling = ORDER_FILLING_IOC;
    
    if(DebugMode)
    {
        Print("Opening position: ", 
              orderType == ORDER_TYPE_BUY ? "BUY" : "SELL",
              " | Price: ", price,
              " | SL: ", sl,
              " | TP: ", tp);
    }
    
    if(!OrderSend(request, result))
    {
        Print("❌ Order failed: ", result.retcode, " - ", result.comment);
    }
    else
    {
        Print("✅ Order opened: ", result.order, " | Deal: ", result.deal);
    }
}

//+------------------------------------------------------------------+
//| Manage existing positions (trailing stop, breakeven)             |
//+------------------------------------------------------------------+
void ManagePositions(double bid, double ask)
{
    if(!UseTrailingStop && !UseBreakEven)
        return;
    
    for(int i = PositionsTotal() - 1; i >= 0; i--)
    {
        ulong ticket = PositionGetTicket(i);
        if(ticket <= 0) continue;
        
        if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
        if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
        
        double openPrice = PositionGetDouble(POSITION_PRICE_OPEN);
        double currentSL = PositionGetDouble(POSITION_SL);
        double currentTP = PositionGetDouble(POSITION_TP);
        ENUM_POSITION_TYPE posType = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
        
        double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
        int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
        
        // Calculate profit in pips
        double profitPips = 0;
        if(posType == POSITION_TYPE_BUY)
            profitPips = (bid - openPrice) / point;
        else
            profitPips = (openPrice - ask) / point;
        
        bool modified = false;
        double newSL = currentSL;
        
        // Breakeven
        if(UseBreakEven && profitPips >= BreakEvenPips && currentSL == 0)
        {
            if(posType == POSITION_TYPE_BUY)
                newSL = NormalizeDouble(openPrice + point, digits);
            else
                newSL = NormalizeDouble(openPrice - point, digits);
            modified = true;
            
            if(DebugMode)
                Print("Moving to breakeven");
        }
        
        // Trailing stop
        if(UseTrailingStop && profitPips >= TrailingStartPips)
        {
            if(posType == POSITION_TYPE_BUY)
            {
                double trailSL = NormalizeDouble(bid - TrailingStopPips * point, digits);
                if(trailSL > currentSL)
                {
                    newSL = trailSL;
                    modified = true;
                }
            }
            else
            {
                double trailSL = NormalizeDouble(ask + TrailingStopPips * point, digits);
                if(trailSL < currentSL || currentSL == 0)
                {
                    newSL = trailSL;
                    modified = true;
                }
            }
            
            if(modified && DebugMode)
                Print("Trailing stop updated");
        }
        
        // Modify position if needed
        if(modified && newSL != currentSL)
        {
            ModifyPosition(ticket, newSL, currentTP);
        }
    }
}

//+------------------------------------------------------------------+
//| Modify position SL/TP                                            |
//+------------------------------------------------------------------+
void ModifyPosition(ulong ticket, double sl, double tp)
{
    MqlTradeRequest request = {};
    MqlTradeResult result = {};
    
    request.action = TRADE_ACTION_SLTP;
    request.position = ticket;
    request.sl = sl;
    request.tp = tp;
    
    if(!OrderSend(request, result))
    {
        Print("❌ Modify failed: ", result.retcode);
    }
    else
    {
        Print("✅ Position modified | New SL: ", sl, " | New TP: ", tp);
    }
}

//+------------------------------------------------------------------+
//| Update chart comment                                             |
//+------------------------------------------------------------------+
void UpdateChartComment(const SignalResponse &response)
{
    string comment = "\n========== Forex ML Bot ==========\n";
    comment += "Symbol: " + _Symbol + "\n";
    comment += "Timeframe: " + EnumToString(Timeframe()) + "\n";
    comment += "--------------------------------\n";
    
    if(response.signal > 0)
        comment += "Signal: 🟢 BUY\n";
    else if(response.signal < 0)
        comment += "Signal: 🔴 SELL\n";
    else
        comment += "Signal: ⚪ HOLD\n";
    
    comment += StringFormat("Win Probability: %.1f%%\n", response.win_probability * 100);
    comment += StringFormat("Confidence: %.1f%%\n", response.confidence * 100);
    comment += "Recommendation: " + response.recommendation + "\n";
    comment += "--------------------------------\n";
    comment += StringFormat("Lot Size: %.2f\n", LotSize);
    comment += StringFormat("Stop Loss: %.5f\n", response.stop_loss);
    comment += StringFormat("Take Profit: %.5f\n", response.take_profit);
    comment += "--------------------------------\n";
    
    // Account info
    comment += StringFormat("Balance: $%.2f\n", AccountInfoDouble(ACCOUNT_BALANCE));
    comment += StringFormat("Equity: $%.2f\n", AccountInfoDouble(ACCOUNT_EQUITY));
    comment += StringFormat("Open Positions: %d\n", PositionsTotal());
    
    Comment(comment);
}

//+------------------------------------------------------------------+
//| Chart event handler                                              |
//+------------------------------------------------------------------+
void OnChartEvent(const int id, const long &lparam, const double &dparam, const string &sparam)
{
    // Handle manual refresh button
    if(id == CHARTEVENT_OBJECT_CLICK && sparam == "RefreshBtn")
    {
        Print("Manual refresh requested");
        ObjectSetInteger(0, "RefreshBtn", OBJPROP_STATE, false);
    }
}
