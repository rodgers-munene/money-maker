//+------------------------------------------------------------------+
//| PythonBridge.mqh                                                 |
//| HTTP Client for communicating with Python API                    |
//+------------------------------------------------------------------+
#property copyright "Forex Trading Bot"
#property version   "1.00"

//--- Enable WebRequest
#property script_show_inputs

//--- Allow WebRequest for specific URLs (user must add to MT5 options)
//--- Tools → Options → Expert Advisors → Allow WebRequest for: http://localhost:5000

//--- Signal Data Structure
struct SignalData
{
    string symbol;
    string timeframe;
    double open;
    double high;
    double low;
    double close;
    double volume;
};

//--- Signal Response Structure
struct SignalResponse
{
    int signal;              // 1=BUY, -1=SELL, 0=HOLD
    double win_probability;  // 0.0 to 1.0
    string recommendation;   // "BUY", "SELL", "HOLD", etc.
    double confidence;       // 0.0 to 1.0
    double stop_loss;        // Suggested SL
    double take_profit;      // Suggested TP
};

//--- Python Bridge Class
class PythonBridge
{
private:
    string baseURL;
    int timeout;
    int lastError;
    string lastErrorDesc;
    
public:
    // Constructor
    void PythonBridge()
    {
        baseURL = "http://localhost:5000";
        timeout = 5000;
        lastError = 0;
        lastErrorDesc = "";
        
        // Add URL to allowed WebRequest list
        string url = baseURL;
        if(!TerminalInfoString(TERMINAL_PATH).Find("MetaEditor"))
        {
            // Try to add to allowed URLs (requires user confirmation in MT5)
            // Note: User must manually add in MT5: Tools → Options → Expert Advisors
        }
    }
    
    // Set base URL
    void SetBaseURL(const string url)
    {
        baseURL = url;
    }
    
    // Set timeout
    void SetTimeout(const int ms)
    {
        timeout = ms;
    }
    
    // Get last error
    int GetLastError() const { return lastError; }
    string GetLastErrorDesc() const { return lastErrorDesc; }
    
    // Check API health
    bool CheckHealth()
    {
        string response;
        return SendRequest("/api/health", "GET", "", response);
    }
    
    // Get prediction from Python API
    bool GetPrediction(const SignalData &data, SignalResponse &response)
    {
        // Build JSON request
        string jsonRequest = BuildPredictionRequest(data);
        
        // Send POST request
        string jsonResponse;
        if(!SendRequest("/api/mql5/predict", "POST", jsonRequest, jsonResponse))
        {
            return false;
        }
        
        // Parse JSON response
        return ParsePredictionResponse(jsonResponse, response);
    }
    
private:
    // Build JSON request for prediction
    string BuildPredictionRequest(const SignalData &data)
    {
        string json = "{";
        json += "\"symbol\":\"" + data.symbol + "\",";
        json += "\"timeframe\":\"" + data.timeframe + "\",";
        json += StringFormat("\"open\":%.5f,", data.open);
        json += StringFormat("\"high\":%.5f,", data.high);
        json += StringFormat("\"low\":%.5f,", data.low);
        json += StringFormat("\"close\":%.5f,", data.close);
        json += StringFormat("\"volume\":%.0f", data.volume);
        json += "}";
        
        return json;
    }
    
    // Parse JSON response
    bool ParsePredictionResponse(const string json, SignalResponse &response)
    {
        // Simple JSON parsing (for production, use proper JSON library)
        response.signal = ExtractInt(json, "signal");
        response.win_probability = ExtractDouble(json, "win_probability");
        response.recommendation = ExtractString(json, "recommendation");
        response.confidence = ExtractDouble(json, "confidence");
        response.stop_loss = ExtractDouble(json, "stop_loss");
        response.take_profit = ExtractDouble(json, "take_profit");
        
        return (response.signal != 0 || MathAbs(response.win_probability - 0.5) > 0.01);
    }
    
    // Extract integer from JSON
    int ExtractInt(const string json, const string key)
    {
        string searchKey = "\"" + key + "\":";
        int pos = StringFind(json, searchKey);
        if(pos < 0) return 0;
        
        pos += StringLen(searchKey);
        string value = "";
        
        while(pos < StringLen(json))
        {
            uchar c = StringGetCharacter(json, pos);
            if(c >= '0' && c <= '9') || c == '-' || c == '+')
                value += StringSetCharacter(c, 0);
            else if(StringLen(value) > 0)
                break;
            pos++;
        }
        
        return (int)StringToInteger(value);
    }
    
    // Extract double from JSON
    double ExtractDouble(const string json, const string key)
    {
        string searchKey = "\"" + key + "\":";
        int pos = StringFind(json, searchKey);
        if(pos < 0) return 0.0;
        
        pos += StringLen(searchKey);
        string value = "";
        bool hasDot = false;
        
        while(pos < StringLen(json))
        {
            uchar c = StringGetCharacter(json, pos);
            if((c >= '0' && c <= '9') || c == '-' || c == '+' || (c == '.' && !hasDot))
            {
                value += StringSetCharacter(c, 0);
                if(c == '.') hasDot = true;
            }
            else if(StringLen(value) > 0)
                break;
            pos++;
        }
        
        return StringToDouble(value);
    }
    
    // Extract string from JSON
    string ExtractString(const string json, const string key)
    {
        string searchKey = "\"" + key + "\":";
        int pos = StringFind(json, searchKey);
        if(pos < 0) return "";
        
        pos += StringLen(searchKey);
        
        // Skip whitespace and find opening quote
        while(pos < StringLen(json) && StringGetCharacter(json, pos) != '"')
            pos++;
        
        if(pos >= StringLen(json)) return "";
        pos++;  // Skip opening quote
        
        string value = "";
        while(pos < StringLen(json))
        {
            uchar c = StringGetCharacter(json, pos);
            if(c == '"') break;
            value += StringSetCharacter(c, 0);
            pos++;
        }
        
        return value;
    }
    
    // Send HTTP request
    bool SendRequest(const string endpoint, const string method, 
                     const string postData, string &response)
    {
        string url = baseURL + endpoint;
        
        // Prepare request
        char postDataArray[];
        if(postData != "")
        {
            uchar utf8[];
            StringToUtf8(postData, utf8);
            ArrayResize(postDataArray, ArraySize(utf8));
            ArrayCopy(postDataArray, utf8);
        }
        
        // Set headers
        string headers = "Content-Type: application/json\r\n";
        
        // Send request
        int result = 0;
        
        if(method == "GET")
        {
            result = WebRequest("GET", url, headers, timeout, postDataArray, 
                               response, headers);
        }
        else if(method == "POST")
        {
            result = WebRequest("POST", url, headers, timeout, postDataArray, 
                               response, headers);
        }
        
        // Check result
        if(result < 0)
        {
            lastError = GetLastError();
            lastErrorDesc = "WebRequest failed with code: " + IntegerToString(result);
            Print("❌ WebRequest error: ", lastErrorDesc);
            return false;
        }
        
        if(result == 404)
        {
            lastError = 404;
            lastErrorDesc = "Endpoint not found: " + endpoint;
            Print("❌ 404: ", endpoint);
            return false;
        }
        
        if(result >= 400)
        {
            lastError = result;
            lastErrorDesc = "HTTP error: " + IntegerToString(result);
            Print("❌ HTTP error: ", result);
            return false;
        }
        
        return true;
    }
    
    // Convert string to UTF-8
    void StringToUtf8(const string str, uchar &utf8[])
    {
        uchar temp[];
        StringToShortArray(str, temp);
        
        ArrayResize(utf8, StringLen(str) * 3);
        int utf8Len = 0;
        
        for(int i = 0; i < ArraySize(temp); i++)
        {
            if(temp[i] < 0x80)
            {
                utf8[utf8Len++] = temp[i];
            }
            else if(temp[i] < 0x800)
            {
                utf8[utf8Len++] = 0xC0 | (temp[i] >> 6);
                utf8[utf8Len++] = 0x80 | (temp[i] & 0x3F);
            }
            else
            {
                utf8[utf8Len++] = 0xE0 | (temp[i] >> 12);
                utf8[utf8Len++] = 0x80 | ((temp[i] >> 6) & 0x3F);
                utf8[utf8Len++] = 0x80 | (temp[i] & 0x3F);
            }
        }
        
        ArrayResize(utf8, utf8Len);
    }
};

//+------------------------------------------------------------------+
//| Helper function: WebRequest wrapper                              |
//+------------------------------------------------------------------+
int WebRequest(const string method, const string url, const string headers,
               const int timeout, const char &postData[], string &result,
               string &responseHeaders)
{
    // Create HTTP request
    int requestHandle = InternetOpen("MetaTrader 5", INTERNET_OPEN_TYPE_PRECONFIG, "", "", 0);
    if(requestHandle == NULL)
    {
        Print("InternetOpen failed");
        return -1;
    }
    
    // For simplicity, use built-in WebRequest (requires MT5 configuration)
    // Note: User must add URL to allowed list in MT5 options
    
    char resultData[];
    int resultCode = -1;
    
    // Use terminal's WebRequest
    resultCode = WebRequest(method, url, NULL, headers, timeout, 
                           postData, resultData, responseHeaders);
    
    if(resultCode > 0)
    {
        result = CharArrayToString(resultData);
    }
    
    InternetCloseHandle(requestHandle);
    return resultCode;
}

//+------------------------------------------------------------------+
//| Win32 API constants for HTTP                                     |
//+------------------------------------------------------------------+
#define INTERNET_OPEN_TYPE_PRECONFIG  0
#define INTERNET_OPEN_TYPE_DIRECT     1
#define INTERNET_OPEN_TYPE_PROXY      3

//+------------------------------------------------------------------+
//| Win32 API imports                                                |
//+------------------------------------------------------------------+
#import "wininet.dll"
   int InternetOpenA(const string lpszAgent, int dwAccessType, 
                     const string lpszProxy, const string lpszProxyBypass, 
                     int dwFlags);
   void InternetCloseHandle(int hInternet);
#import
