@echo off
rem MeYouTalk's streaming worker on port 8767 (or the port you give: Engine.bat 9000), with Poppy loaded by default.
rem Your app connects with a WebSocket: see docs\Worker_Protocol.md. Close this window to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run setup.bat first. & pause & exit /b 1)
set "PORT=8767"
if not "%~1"=="" set "PORT=%~1"
".venv\Scripts\python.exe" lipsync_worker.py --port %PORT% --library "%~dp0examples\poppy\mouth-pack" --quality transitions
if errorlevel 1 pause
