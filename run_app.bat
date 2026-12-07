@echo off
cd /d "%~dp0"
title Autonomous Market Trend Research Agent - FYP Launcher

echo ============================================================
echo   Setting up Autonomous Market Trend Research Agent...
echo ============================================================

where python >nul 2>nul
if errorlevel 1 goto :no_python

if exist ".venv\Scripts\python.exe" goto :install_deps

echo [1/3] Creating isolated virtual environment (.venv)...
python -m venv .venv
if errorlevel 1 goto :venv_error

:install_deps
echo [2/3] Installing required packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :pip_error

if not exist ".env" echo [WARNING] .env file not found. Enter your API keys in the app sidebar.

if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    echo [general]> "%USERPROFILE%\.streamlit\credentials.toml"
    echo email = "">> "%USERPROFILE%\.streamlit\credentials.toml"
)

echo [3/3] Launching Streamlit Web Dashboard at http://localhost:8501 ...
start "" cmd /c "timeout /t 4 /nobreak >nul && start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless false
goto :end

:no_python
echo [ERROR] Python is not installed or not in PATH.
echo Please install Python 3.10 - 3.12 from https://www.python.org/
goto :end

:venv_error
echo [ERROR] Failed to create virtual environment.
goto :end

:pip_error
echo [ERROR] Failed to install dependencies from requirements.txt.
goto :end

:end
echo.
echo [INFO] Process finished. Press any key to close this window.
pause