@echo off
setlocal enabledelayedexpansion

echo ===================================================
echo   Speed Tracker Application - Environment Setup
echo ===================================================

:: Check if .venv directory exists
if not exist ".venv" (
    echo [INFO] Creating virtual environment .venv using Python 3.14...
    py -m venv .venv
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [INFO] Virtual environment created successfully.
) else (
    echo [INFO] Virtual environment already exists.
)

:: Activate the virtual environment
echo [INFO] Activating virtual environment...
call .venv\Scripts\activate.bat
if !errorlevel! neq 0 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)

:: Install dependencies
echo [INFO] Installing/Verifying dependencies...
echo [INFO] Uninstalling standard opencv-python to prevent conflicts with opencv-contrib-python...
pip uninstall -y opencv-python
pip uninstall -y opencv-python-headless
pip install -r requirements.txt
if !errorlevel! neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo [INFO] Starting Speed Tracker Application...
python app.py
if !errorlevel! neq 0 (
    echo [WARNING] Application exited with non-zero code !errorlevel!.
)

echo ===================================================
echo   Application Closed.
echo ===================================================
pause
