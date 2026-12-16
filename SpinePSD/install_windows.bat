@echo off
REM SpinePSD setup on Windows: double-click this file.
REM Installs Python 3.13 if missing (this user only), creates .\env and installs the packages.
REM For the optional 3D renders run:  install_windows.bat -Render
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_windows.ps1" %*
pause
