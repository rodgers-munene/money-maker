#!/bin/bash
# Test Dashboard Upload

echo "============================================================"
echo "  Testing Dashboard Upload Functionality"
echo "============================================================"
echo ""

# Test 1: Check if API is running
echo "Test 1: Checking API health..."
response=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:5000/api/health)
if [ "$response" = "200" ]; then
    echo "✅ API is running"
else
    echo "❌ API is not running. Start it with: python dashboard/app.py"
    exit 1
fi

# Test 2: Upload CSV file
echo ""
echo "Test 2: Uploading test CSV..."
if [ -f "EURUSD-2026-01.csv" ]; then
    response=$(curl -s -X POST http://localhost:5000/api/upload \
        -F "file=@EURUSD-2026-01.csv" \
        -F "timeframe=1h")
    
    echo "Response: $response"
    
    if echo "$response" | grep -q '"success": true'; then
        echo "✅ Upload successful"
    else
        echo "❌ Upload failed"
        echo "Check dashboard/app.py for errors"
    fi
else
    echo "❌ EURUSD-2026-01.csv not found"
fi

echo ""
echo "============================================================"
echo "  Test Complete"
echo "============================================================"
