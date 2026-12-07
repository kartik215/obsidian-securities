@echo off
echo ========================================
echo   Obsidian Trading Engine
echo ========================================
echo.
echo Select trading mode:
echo   1. Day Trading only (fast scalping)
echo   2. Auto Trading only (swing trading)
echo   3. Both modes
echo   4. View logs
echo.
set /p choice="Enter choice (1-4): "

if "%choice%"=="1" (
    echo Starting Day Trading...
    python obsidian_engine.py --day-trade
) else if "%choice%"=="2" (
    echo Starting Auto Trading...
    python obsidian_engine.py --auto-trade
) else if "%choice%"=="3" (
    echo Starting Both Trading Modes...
    python obsidian_engine.py --both
) else if "%choice%"=="4" (
    type obsidian_trades.log
) else (
    echo Invalid choice
)

pause
