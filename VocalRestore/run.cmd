@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Run setup.cmd first & pause & exit /b 1)
python restore.py %*
set result=%errorlevel%
pause
exit /b %result%
