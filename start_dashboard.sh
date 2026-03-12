#!/bin/bash
# Forex Trading Bot - Dashboard Startup Script

echo "============================================================"
echo "  Forex Trading Bot - Web Dashboard"
echo "============================================================"
echo ""

# ── Kill by PORT, not by process name ────────────────────────────────────────
# pkill -f only kills processes by name — it misses zombie sockets.
# fuser -k kills whatever is holding the port at the OS level.
echo "🧹 Cleaning up ports 5000 and 5001..."

for PORT in 5000 5001; do
    PID=$(fuser ${PORT}/tcp 2>/dev/null)
    if [ -n "$PID" ]; then
        echo "   ⚠  Port ${PORT} held by PID ${PID} — releasing..."
        fuser -k ${PORT}/tcp 2>/dev/null
        sleep 0.5
    else
        echo "   ✓  Port ${PORT} is free"
    fi
done

sleep 1

# ── Dependencies ──────────────────────────────────────────────────────────────
echo ""
echo "📦 Checking dependencies..."
pip install -q flask flask-cors plotly dash dash-bootstrap-components pandas numpy scikit-learn requests 2>/dev/null

# ── Directories ───────────────────────────────────────────────────────────────
mkdir -p dashboard/uploads dashboard/models

echo ""
echo "🚀 Starting servers..."
echo ""
echo "============================================================"
echo "  API Server:   http://localhost:5000"
echo "  Dashboard:    http://localhost:5001"
echo "============================================================"
echo ""
echo "📖 Instructions:"
echo "  1. Open browser at http://localhost:5001"
echo "  2. Upload your CSV file"
echo "  3. Train the ML model"
echo ""
echo "⏹  Press Ctrl+C to stop both servers"
echo "============================================================"
echo ""

# ── Start API in background ───────────────────────────────────────────────────
python dashboard/app.py > api_log.txt 2>&1 &
API_PID=$!

# ── Trap Ctrl+C — kill by PORT so the socket is released immediately ─────────
cleanup() {
    echo ""
    echo "🛑 Shutting down..."

    # Kill the background API process
    kill $API_PID 2>/dev/null

    # Belt-and-suspenders: also release the ports directly
    fuser -k 5000/tcp 2>/dev/null
    fuser -k 5001/tcp 2>/dev/null

    echo "   ✓  Ports 5000 and 5001 released"
    echo "   ✓  Done"
    exit 0
}
trap cleanup INT TERM

# ── Wait for API to be actually ready (not just started) ─────────────────────
echo "⏳ Waiting for API to be ready..."
for i in $(seq 1 15); do
    if curl -s http://localhost:5000/api/status > /dev/null 2>&1; then
        echo "   ✓  API is up"
        break
    fi
    if [ $i -eq 15 ]; then
        echo "   ⚠  API didn't respond after 15s — check api_log.txt for errors"
    fi
    sleep 1
done

echo ""

# ── Start dashboard in foreground ────────────────────────────────────────────
python dashboard/dashboard.py
