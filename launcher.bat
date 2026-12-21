@echo off
TITLE equalizer - Streamlit Launcher

set "PROJECT_DIR=C:\Users\Lolo\OneDrive\Documents\GitHub\equalizer"
set "VENV_PY=%PROJECT_DIR%\equalizerenv\Scripts\python.exe"

cd /d "%PROJECT_DIR%"

echo Using Python:
"%VENV_PY%" -c "import sys; print(sys.executable)"

timeout /t 2 /nobreak >nul

start msedge http://127.0.0.1:8501/

"%VENV_PY%" -m streamlit run streamlit_app.py

pause