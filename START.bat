@echo off
title NetGuard AI - Network Anomaly Detection
color 0A

echo.
echo  ============================================
echo   NetGuard AI - Real-Time Anomaly Detection
echo  ============================================
echo.

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  [ERROR] Python not found. Install from https://python.org
    pause
    exit /b
)

:: Install dependencies
echo  [1/3] Installing dependencies...
pip install torch numpy pandas scikit-learn scipy tqdm fastapi uvicorn websockets --quiet
if %errorlevel% neq 0 (
    echo  [ERROR] Failed to install packages.
    pause
    exit /b
)

:: Create folders
echo  [2/3] Setting up folders...
if not exist "data\cicids"          mkdir "data\cicids"
if not exist "models\checkpoints"   mkdir "models\checkpoints"
if not exist "logs"                 mkdir "logs"
if not exist "src"                  mkdir "src"

:: Check dataset
if not exist "data\cicids\*.csv" (
    echo.
    echo  [WARNING] No CSV files found in data\cicids\
    echo  Please copy your CICIDS2017 CSV files there.
    echo.
)

:: Start server
echo  [3/3] Starting server...
echo.
echo  ============================================
echo   Open your browser at: http://localhost:8000
echo   Then click "Train Model" to begin!
echo  ============================================
echo.

:: Open browser after 2 seconds
start /b cmd /c "timeout /t 2 >nul && start http://localhost:8000"

:: Run server
python server.py

pause
