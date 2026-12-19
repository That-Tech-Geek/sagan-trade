@echo off
setlocal
echo ========================================================
echo Sagan Research Trading Daemon Scheduler
echo ========================================================

net session >nul 2>&1
if not %errorLevel% == 0 (
    echo ERROR: run this script as Administrator.
    pause
    exit /b 1
)

set "SCRIPT_PATH=%~dp0..\infinite_trading_daemon.py"
for %%I in ("%SCRIPT_PATH%") do set "SCRIPT_PATH=%%~fI"
set "TASK_NAME=SaganResearchDaemon"

echo Registering daily task:
echo   %SCRIPT_PATH%

schtasks /Create /TN "%TASK_NAME%" /TR "python "%SCRIPT_PATH%"" /SC DAILY /ST 22:00 /RL HIGHEST /F
if not %errorLevel% == 0 (
    echo ERROR: task registration failed.
    pause
    exit /b 1
)

echo Scheduled successfully.
pause
