@echo off
setlocal
set "SCRIPT_PATH=%~dp0..\infinite_trading_daemon.py"
for %%I in ("%SCRIPT_PATH%") do set "SCRIPT_PATH=%%~fI"
python "%SCRIPT_PATH%"
exit /b %ERRORLEVEL%
