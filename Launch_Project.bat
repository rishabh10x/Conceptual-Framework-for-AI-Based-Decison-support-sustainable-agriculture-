@echo off
echo Starting EcoAgri Decision Support System...

:: This magical command tells the script to run in whatever folder it is currently sitting in!
cd /d "%~dp0"

:: Start the FastAPI backend
echo Booting FastAPI Backend (backend_api.py)...
start cmd /k "call .venv\Scripts\activate && uvicorn backend_api:app --reload --port 8000"

:: Wait for 4 seconds to let the backend fully load
timeout /t 4 /nobreak > NUL

:: Start the Streamlit frontend
echo Booting Streamlit Frontend (app_ui.py)...
start cmd /k "call .venv\Scripts\activate && streamlit run app_ui.py"

echo System successfully launched! Good luck with your presentation!
exit