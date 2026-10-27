@echo off
rem MeYouTalk Talk: an idle video + its mouth pack + a WAV and its words -> a lip-synced MP4 (Poppy to start).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
".venv\Scripts\python.exe" talk_app.py
if errorlevel 1 pause
