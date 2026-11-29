@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "INSTALLER_PS1=%SCRIPT_DIR%installer\install_foramcalcipy.ps1"

echo ============================================================
echo  ForamCalcipy - Windows Installer
echo ============================================================
echo.
echo This will install ForamCalcipy and the optional Streamlit
echo frontend into a local virtual environment (.venv) inside this
echo folder, and create a "ForamCalcipy" shortcut on your Desktop.
echo.
echo Requirements: Windows 10/11, Python 3.10+, internet connection.
echo.

if not exist "%INSTALLER_PS1%" (
    echo ERROR: Could not find the installer script:
    echo   %INSTALLER_PS1%
    echo.
    echo Make sure the complete ForamCalcipy folder was extracted and
    echo that this file was not moved out of the project root.
    echo.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%INSTALLER_PS1%"
set "EXITCODE=%ERRORLEVEL%"

echo.
if not "%EXITCODE%"=="0" (
    echo ============================================================
    echo  Installation did not complete successfully.
    echo  Exit code: %EXITCODE%
    echo  Please review the messages above.
    echo ============================================================
    echo.
    pause
    exit /b %EXITCODE%
)

echo ============================================================
echo  Installation finished. See the summary above for details.
echo  Use the "ForamCalcipy" Desktop shortcut to launch the app.
echo ============================================================
echo.
pause
exit /b 0
