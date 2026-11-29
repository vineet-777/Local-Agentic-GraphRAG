@echo off
setlocal

REM Resolve repository root (one level up from scripts\)
for %%I in ("%~dp0..") do set "PROJECT_DIR=%%~fI\"

if not exist "%PROJECT_DIR%.venv\Scripts\activate.bat" (
    echo ERROR: Could not find .venv\Scripts\activate.bat in %PROJECT_DIR%
    echo Create the virtual environment first: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting GraphRAG API and Streamlit UI...

start "GraphRAG API - port 8000" /D "%PROJECT_DIR%" cmd /k "call .venv\Scripts\activate.bat && python -m uvicorn api.server:app --host 127.0.0.1 --port 8000"

timeout /t 2 /nobreak >nul

start "GraphRAG Streamlit UI" /D "%PROJECT_DIR%" cmd /k "call .venv\Scripts\activate.bat && streamlit run ui/app.py"

endlocal
