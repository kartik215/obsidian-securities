@echo off
echo ========================================
echo   OTV3 - Portfolio ^& Trading Analyzer
echo ========================================
echo.
echo Starting Streamlit app...
echo A browser window will open at http://localhost:8501
echo.
cd /d %~dp0
venv\Scripts\python.exe -m streamlit run OTV3.py --server.port 8501

pause
