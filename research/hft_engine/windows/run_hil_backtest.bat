@echo off
setlocal
title Sagan HFT Research Backtest

set "ENGINE_DIR=%~dp0.."
pushd "%ENGINE_DIR%" || exit /b 1

echo ================================================================
echo Running the Sagan HFT research backtest
echo ================================================================
python run.py
set "EXIT_CODE=%ERRORLEVEL%"

popd
echo ================================================================
echo Finished with exit code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
