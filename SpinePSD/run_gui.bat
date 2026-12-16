@echo off
REM SpinePSD GUI on Windows: double-click this file.
cd /d "%~dp0"
if exist env\Scripts\python.exe (
  env\Scripts\python.exe spinepsd\gui.py
) else (
  python spinepsd\gui.py
)
REM keep the window open only if SpinePSD stopped with an error
if errorlevel 1 pause
