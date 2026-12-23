@echo off
rem NIMS Neuro uninstaller: double-click it. A window lists everything install_nims.bat and NIMS Neuro put on this PC
rem (Python environment, program files, shortcut, settings, Miniforge / Miniconda, ...): tick what to remove.
rem Nothing is removed before you confirm. See docs\SETUP.md.
rem The window (uninstall_nims.ps1) runs from a copy in %TEMP%, because this folder can be removed too.
set "NIMS_UNINSTALL_HOME=%~dp0"
copy /y "%~dp0uninstall_nims.ps1" "%TEMP%\nims_uninstall.ps1" >nul
if errorlevel 1 (
    echo uninstall_nims.ps1 was not found next to this file.
    pause
    exit /b 1
)
start "" /d "%TEMP%" powershell -NoProfile -STA -ExecutionPolicy Bypass -WindowStyle Hidden -File "%TEMP%\nims_uninstall.ps1"
