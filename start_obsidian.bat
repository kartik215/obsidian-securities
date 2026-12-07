@echo off
echo ========================================
echo   Obsidian Securities - Control Panel
echo ========================================
echo.
echo Starting Control Panel...
echo The Control Panel will:
echo   - Let you choose trading mode (Day/Auto/Both)
echo   - Start/Stop the engine
echo   - Open the Dashboard
echo.
echo A browser window will open at http://localhost:8501
echo.
pause

start "Obsidian Control Panel" cmd /k "cd /d %~dp0 && streamlit run obsidian_control_panel.py --server.port 8502"

echo.
echo Control Panel starting at http://localhost:8502
echo.
pause
