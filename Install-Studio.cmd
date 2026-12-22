@echo off
cd /d "%~dp0"
where python >nul 2>&1 || (echo Install Python 3.11 from python.org first. & pause & exit /b 1)
if not exist .venv\Scripts\python.exe python -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Installation completed.
exit /b 0
:fail
echo Installation failed. Review the output.
pause
exit /b 1
