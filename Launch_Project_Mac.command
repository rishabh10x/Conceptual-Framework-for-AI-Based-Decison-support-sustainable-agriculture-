#!/bin/bash
echo "Starting EcoAgri Decision Support System (Mac Edition)..."

# This magical command finds the exact folder the script is sitting in on the Mac
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

# Activate the Mac virtual environment (Macs use /bin/ instead of \Scripts\)
source .venv/bin/activate

# Start the FastAPI backend in the background
echo "Booting FastAPI Backend (backend_api.py)..."
uvicorn backend_api:app --reload --port 8000 &
BACKEND_PID=$!

sleep 4

# Start the Streamlit frontend
echo "Booting Streamlit Frontend (app_ui.py)..."
streamlit run app_ui.py

# When the user closes Streamlit (Ctrl+C), this automatically kills the hidden backend too
kill $BACKEND_PID