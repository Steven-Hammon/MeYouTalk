@echo off
rem MeYouTalk Make Mouth Pack: a mouth pack for your own idle video (needs Download Mouth Model.bat first).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
".venv\Scripts\python.exe" make_pack.py
if errorlevel 1 pause
