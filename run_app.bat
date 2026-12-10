@echo off
cd /d "%~dp0"
if exist "C:\Users\praka\AppData\Local\Programs\Python\Python314\python.exe" (
    "C:\Users\praka\AppData\Local\Programs\Python\Python314\python.exe" app.py
) else (
    python app.py
)
