@echo off
cd /d "%~dp0"
echo Starting Accident Severity Prediction...
echo Keep this window open while you use the app.
python -c "from app import app; import threading, webbrowser; timer = threading.Timer(1.5, webbrowser.open, args=['http://127.0.0.1:5000/']); timer.daemon = True; timer.start(); app.run()"
echo.
pause
