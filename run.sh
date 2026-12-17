#!/usr/bin/env bash
# NeuroLab AI Startup Script
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

if command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
else
    PYTHON="python"
fi

echo "=================================================================="
echo "🧠 NeuroLab AI: Neural Network & Activation Functions Playground"
echo "=================================================================="

# Check if port 8060 is in use
if lsof -Pi :8060 -sTCP:LISTEN -t >/dev/null ; then
    echo "⚠️ Port 8060 is already running."
    echo "Access the dashboard at: http://localhost:8060"
else
    echo "🚀 Starting NeuroLab AI server on http://localhost:8060..."
    $PYTHON app.py
fi
