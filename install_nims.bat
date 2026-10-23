@echo off
rem NIMS Neuro installer: put the NimsNeuro folder anywhere on this PC and double-click this file (needs internet).
rem When conda is missing it offers to install Miniforge (conda from conda-forge, no admin rights needed).
rem Creates the conda environment "nimsneuro" (Python 3.12 from conda-forge), installs NIMS Neuro and its
rem libraries, and puts a "NimsNeuro" shortcut on the desktop. Running it again keeps the environment and only
rem brings the libraries in line (after a new NimsNeuro folder or update_nims.bat). See docs/SETUP.md.
rem   NIMS_ENV=<name>        use another environment name (run_nims.bat must then use the same ENV_NAME)
rem   NIMS_NO_SHORTCUT=1     do not make the desktop shortcut
setlocal
set "ENV_NAME=nimsneuro"
if defined NIMS_ENV set "ENV_NAME=%NIMS_ENV%"
set "PY_VERSION=3.12"
set "MINIFORGE_URL=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe"
cd /d "%~dp0"

echo ============================================================
echo  NIMS Neuro setup  (environment: %ENV_NAME%)
echo ============================================================

rem Smart App Control (Windows 11) blocks programs without a publisher signature; conda's Python has none
set "SAC="
for /f "tokens=3" %%V in ('reg query "HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy" /v VerifiedAndReputablePolicyState 2^>nul') do set "SAC=%%V"
if "%SAC%"=="0x1" (
    echo.
    echo Smart App Control is ON. It blocks programs that have no publisher signature, and the Python that
    echo NIMS Neuro runs on has none, so NIMS Neuro cannot be installed or run while it is on.
    echo Turn it off, then double-click this file again:
    echo     Windows Security ^> App ^& browser control ^> Smart App Control settings ^> Off
    echo See docs\SETUP.md, step 2.
    pause
    exit /b 1
)
if "%SAC%"=="0x2" (
    echo.
    echo Note: Smart App Control is in evaluation mode and may turn itself on later, which would block
    echo NIMS Neuro. To be safe, turn it off: Windows Security ^> App ^& browser control ^> Smart App Control.
    echo.
)

rem find conda (Miniforge / Miniconda / Anaconda in the usual places, else on PATH) - same search as run_nims.bat
set "CONDA_BAT="
for %%D in ("%USERPROFILE%\miniforge3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniforge3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3" "C:\miniforge3" "C:\miniconda3" "C:\anaconda3") do (
    if not defined CONDA_BAT if exist "%%~D\condabin\conda.bat" set "CONDA_BAT=%%~D\condabin\conda.bat"
)
if not defined CONDA_BAT (
    for /f "delims=" %%C in ('where conda.bat 2^>nul') do if not defined CONDA_BAT set "CONDA_BAT=%%C"
)
if not defined CONDA_BAT (
    echo.
    echo Conda ^(the Python manager NIMS Neuro runs on^) is not installed on this PC.
    choice /c YN /m "Download and install Miniforge now (about 100 MB, into %USERPROFILE%\miniforge3)"
    if errorlevel 2 (
        echo Not installed. Install Miniforge or Miniconda yourself, then double-click this file again.
        pause
        exit /b 1
    )
    echo Downloading Miniforge...
    curl.exe -L --fail -o "%TEMP%\Miniforge3-Windows-x86_64.exe" "%MINIFORGE_URL%"
    if errorlevel 1 goto :failed
    echo Installing Miniforge ^(a few minutes^)...
    start "" /wait "%TEMP%\Miniforge3-Windows-x86_64.exe" /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=%USERPROFILE%\miniforge3
    if not exist "%USERPROFILE%\miniforge3\condabin\conda.bat" goto :failed
    set "CONDA_BAT=%USERPROFILE%\miniforge3\condabin\conda.bat"
)
echo Conda: %CONDA_BAT%

rem 1. environment (created once; conda-forge only, so no terms-of-service prompt)
call "%CONDA_BAT%" activate %ENV_NAME% >nul 2>&1
if errorlevel 1 (
    echo.
    echo [1/4] Creating the environment "%ENV_NAME%" ^(Python %PY_VERSION%^)...
    call "%CONDA_BAT%" create -n %ENV_NAME% python=%PY_VERSION% -y --override-channels -c conda-forge
    if errorlevel 1 goto :failed
    call "%CONDA_BAT%" activate %ENV_NAME%
    if errorlevel 1 goto :failed
) else (
    echo [1/4] The environment "%ENV_NAME%" already exists: updating it.
)

rem 2. NIMS Neuro and the required libraries
echo.
echo [2/4] Installing NIMS Neuro and the required libraries ^(a few minutes^)...
rem the tested versions (requirements-lock.txt, made by tools/lock_versions.py); newest ones when they do not fit
set "PIN="
if exist "requirements-lock.txt" set "PIN=-c requirements-lock.txt"
python -m pip install --upgrade pip
python -m pip install -e . %PIN%
if errorlevel 1 (
    if not defined PIN goto :failed
    echo.
    echo     The tested library versions do not fit this PC: installing the newest versions instead.
    set "PIN="
    python -m pip install -e .
    if errorlevel 1 goto :failed
)

rem 3. optional features, one by one: a feature that cannot be installed is skipped, not fatal
echo.
echo [3/4] Optional features...
set "SKIPPED="
for %%F in (iclabel isosplit fast spatial3d) do (
    python -m pip install -e ".[%%F]" %PIN%
    if errorlevel 1 (
        echo     - %%F could not be installed: skipped
        call set "SKIPPED=%%SKIPPED%% %%F"
    )
)

rem 4. check that it starts, then the desktop shortcut
echo.
echo [4/4] Checking...
python -c "import nims.core, nims.gui; from nims.core import load_plugins; load_plugins(); import nims; print('    NIMS Neuro ' + nims.__version__ + ' is ready.')"
if errorlevel 1 goto :failed
if not "%NIMS_NO_SHORTCUT%"=="1" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=[Environment]::GetFolderPath('Desktop'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'NimsNeuro.lnk')); $s.TargetPath='%~dp0run_nims.bat'; $s.WorkingDirectory='%~dp0'; $s.WindowStyle=7; $s.Save()" && echo     Desktop shortcut "NimsNeuro" made.
)

echo.
echo ============================================================
echo  Done. Start NIMS Neuro with the desktop shortcut or run_nims.bat.
if defined SKIPPED echo  Skipped optional features:%SKIPPED% ^(the rest works without them^)
echo ============================================================
pause
exit /b 0

:failed
echo.
echo Setup stopped because of the error above. Check the internet connection and try again;
echo if it fails again, send a photo of this window to the person who gave you NIMS Neuro.
pause
exit /b 1
