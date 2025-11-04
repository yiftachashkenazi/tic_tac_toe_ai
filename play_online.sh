#!/bin/bash
# Tic-Tac-Toe AI Web Server Launcher

echo "🎮 Starting Tic-Tac-Toe AI Web Server..."
echo ""

# Check if virtual environment exists
if [ -d "venv" ]; then
    echo "📦 Activating virtual environment..."
    source venv/bin/activate
fi

# Check if dependencies are installed
if ! python3 -c "import flask" 2>/dev/null; then
    echo "📥 Installing dependencies..."
    pip install -r requirements.txt
fi

# Start the server
echo ""
python3 play_online.py
