@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

set "VENV_PY=%SCRIPT_DIR%.venv\Scripts\python.exe"
set "APP_PATH=%SCRIPT_DIR%app\foramcalcipy_app.py"

if not exist "%VENV_PY%" (
    echo ERROR: Virtual environment not found at:
    echo   %VENV_PY%
    echo.
    echo Please run INSTALL_FORAMCALCIPY.bat first to set up ForamCalcipy.
    echo.
    pause
    exit /b 1
)

if not exist "%APP_PATH%" (
    echo ERROR: ForamCalcipy application file not found at:
    echo   %APP_PATH%
    echo.
    echo The installation appears incomplete, or the folder structure has
    echo changed. Please re-download/extract ForamCalcipy and reinstall.
    echo.
    pause
    exit /b 1
)

echo Starting ForamCalcipy...
echo Streamlit will open your browser automatically.
echo Close this window, or press Ctrl+C in it, to stop the application.
echo.

"%VENV_PY%" -m streamlit run "%APP_PATH%" --server.headless false
set "EXITCODE=%ERRORLEVEL%"

if not "%EXITCODE%"=="0" (
    echo.
    echo ForamCalcipy exited with an error (code %EXITCODE%).
    pause
)

exit /b %EXITCODE%
