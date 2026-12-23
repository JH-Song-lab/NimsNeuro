@echo off
rem NIMS Neuro installer (needs internet). Double-click it:
rem   - in a NimsNeuro folder on this PC: installs it there
rem   - on a USB stick / USB disk: asks for a folder on this PC, copies NimsNeuro into it (a NimsNeuro folder there
rem     already is replaced cleanly: an update), then installs that copy
rem When conda is missing it offers to install Miniforge (conda from conda-forge, no admin rights needed).
rem Creates the conda environment "nimsneuro" (Python 3.12 from conda-forge), installs NIMS Neuro and its
rem libraries, and puts a "NimsNeuro" shortcut on the desktop. Running it again keeps the environment and only
rem brings the libraries in line. See docs/SETUP.md.
rem   NIMS_ENV=<name>         use another environment name (run_nims.bat must then use the same ENV_NAME)
rem   NIMS_NO_SHORTCUT=1      do not make the desktop shortcut
rem   NIMS_INSTALL_TO=<dir>   copy NimsNeuro into <dir> and install there, without asking (also off USB)
rem   NIMS_UPDATE_FOLDER=<dir>  bring the NimsNeuro folder <dir> itself (any name) to this version: update_nims.bat
setlocal
set "ENV_NAME=nimsneuro"
if defined NIMS_ENV set "ENV_NAME=%NIMS_ENV%"
set "PY_VERSION=3.12"
set "MINIFORGE_URL=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe"
set "HOME_DIR=%~dp0"
set "HOME_DIR=%HOME_DIR:~0,-1%"
cd /d "%~dp0"

rem clicking in this window must not pause the setup (console QuickEdit mode is turned off for this window)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$k=Add-Type -Name C -Namespace QuickEdit -PassThru -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern System.IntPtr GetStdHandle(int h); [DllImport(\"kernel32.dll\")] public static extern bool GetConsoleMode(System.IntPtr h, out int m); [DllImport(\"kernel32.dll\")] public static extern bool SetConsoleMode(System.IntPtr h, int m);'; $h=$k::GetStdHandle(-10); $m=0; if ($k::GetConsoleMode($h, [ref]$m)) { [void]$k::SetConsoleMode($h, ($m -bor 0x80) -band (-bnot 0x40)) }" >nul 2>&1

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

rem --- run from a USB drive (or NIMS_INSTALL_TO): copy to a folder on this PC and install that copy ---------
if defined NIMS_UPDATE_FOLDER (
    set "TARGET=%NIMS_UPDATE_FOLDER%"
    goto :copy_go
)
set "PARENT=%NIMS_INSTALL_TO%"
set "ON_USB="
if not defined PARENT (
    for /f "usebackq delims=" %%U in (`powershell -NoProfile -Command "try { $p = Get-Partition -DriveLetter '%~d0'.TrimEnd(':') -ErrorAction Stop; if ((Get-Disk -Number $p.DiskNumber).BusType -eq 'USB' -or (Get-Volume -DriveLetter '%~d0'.TrimEnd(':')).DriveType -eq 'Removable') { 'usb' } } catch {}"`) do set "ON_USB=%%U"
)
if not defined PARENT if "%ON_USB%"=="usb" (
    echo.
    echo NIMS Neuro is on a USB drive. Choose the folder on this PC to put it in
    echo ^(a NimsNeuro folder is made inside it; your user folder or e.g. C:\Tools is fine^).
    for /f "usebackq delims=" %%P in (`powershell -NoProfile -STA -Command "Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.FolderBrowserDialog; $f.Description = 'Folder to put NimsNeuro in (a NimsNeuro folder is made inside it)'; $f.SelectedPath = $env:USERPROFILE; if ($f.ShowDialog() -eq 'OK') { $f.SelectedPath }"`) do set "PARENT=%%P"
    if not defined PARENT (
        echo No folder chosen: nothing was installed.
        pause
        exit /b 1
    )
)
if defined PARENT goto :copy_install
goto :install

:copy_install
if "%PARENT:~-1%"=="\" set "PARENT=%PARENT:~0,-1%"
set "TARGET=%PARENT%\NimsNeuro"
if /i "%TARGET%"=="%HOME_DIR%" goto :install
if /i "%PARENT:~0,2%"=="%~d0" if "%ON_USB%"=="usb" (
    echo That folder is on the USB drive itself. Run this again and choose a folder on this PC.
    pause
    exit /b 1
)
if defined OneDrive (
    echo.%PARENT%| findstr /b /i /l /c:"%OneDrive%" >nul && goto :onedrive
)
goto :copy_go
:onedrive
echo.
echo Note: that folder is synced by OneDrive. Thousands of program files would be uploaded and may be
echo kept online only. A folder outside OneDrive ^(e.g. C:\Tools^) is better.
choice /c YN /m "Install there anyway"
if errorlevel 2 exit /b 1
:copy_go
if exist "%TARGET%\" if not exist "%TARGET%\run_nims.bat" (
    echo "%TARGET%" exists but is not a NimsNeuro installation. Choose another folder or rename it.
    pause
    exit /b 1
)
if exist "%TARGET%\run_nims.bat" (
    echo Updating "%TARGET%" ...
) else (
    echo Copying NimsNeuro to "%TARGET%" ...
)
mkdir "%TARGET%" 2>nul
copy /y nul "%TARGET%\.write_test" >nul 2>&1 || (
    echo Cannot write to "%TARGET%". Choose a folder you own ^(e.g. in your user folder or C:\Tools^).
    pause
    exit /b 1
)
del "%TARGET%\.write_test"
rem the code folders are mirrored (a module removed in the new version must go); single files are copied
robocopy "%~dp0app\nims" "%TARGET%\app\nims" /MIR /XD __pycache__ /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :failed
robocopy "%~dp0docs" "%TARGET%\docs" /MIR /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :failed
rem the examples that come with NIMS one by one: those the user saved (Save as example) stay
for /d %%E in ("%~dp0app\examples\*") do (
    robocopy "%%E" "%TARGET%\app\examples\%%~nxE" /MIR /NFL /NDL /NJH /NJS /NP >nul
    if errorlevel 8 goto :failed
)
if exist "%~dp0app\examples" robocopy "%~dp0app\examples" "%TARGET%\app\examples" /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :failed
robocopy "%~dp0app" "%TARGET%\app" /XF release.json /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :failed
robocopy "%~dp0." "%TARGET%" /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 goto :failed
rem last: it says which release the folder is, so an update stopped halfway is not taken for a finished one
if exist "%~dp0app\release.json" copy /y "%~dp0app\release.json" "%TARGET%\app\release.json" >nul || goto :failed
echo Copied. Installing from %TARGET% ...
echo.
set "NIMS_INSTALL_TO="
set "NIMS_UPDATE_FOLDER="
call "%TARGET%\install_nims.bat"
exit /b

:install
rem the program and its Python files are in app\
cd /d "%HOME_DIR%\app"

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

rem a folder from before the program moved into app\: move the user's examples, remove what is left of it
python -I old_layout.py "%HOME_DIR%"

rem the environment's Python, and where it ran NIMS Neuro from until now (python -I: not this folder's nims).
rem Python keeps that folder in a file: a path printed into this script would lose non-ASCII letters when
rem the console and Python use different code pages.
set "ENV_PY="
set "OLD_HOME_FILE=%TEMP%\nims_old_home.txt"
del "%OLD_HOME_FILE%" 2>nul
for /f "usebackq delims=" %%V in (`python -I -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"`) do set "ENV_PY=%%V"
python -I -c "import os, sys, nims; o = os.path.dirname(os.path.dirname(os.path.abspath(nims.__file__))); p = os.path.dirname(o); o = p if os.path.isfile(os.path.join(p, 'run_nims.bat')) else o; n = os.path.abspath(sys.argv[1]); open(sys.argv[2], 'w', encoding='utf-8').write(o if os.path.normcase(o) != os.path.normcase(n) and os.path.isdir(o) else '')" "%HOME_DIR%" "%OLD_HOME_FILE%" >nul 2>&1
if not "%ENV_PY%"=="%PY_VERSION%" (
    echo.
    echo Note: the environment "%ENV_NAME%" uses Python %ENV_PY%; NIMS Neuro is tested with Python %PY_VERSION%.
    echo To switch, remove it ^(conda env remove -n %ENV_NAME%^) and run this again. Continuing with it.
)

rem 2. NIMS Neuro and the required libraries
echo.
echo [2/4] Installing NIMS Neuro and the required libraries ^(a few minutes^)...
rem the tested versions (app/requirements-lock.txt, made by dev/tools/lock_versions.py); newest ones when they do not fit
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
python -c "import nims.framework.core, nims.framework.gui; from nims.framework.core import load_plugins; load_plugins(); import nims; print('    NIMS Neuro ' + nims.__version__ + ' is ready.')"
if errorlevel 1 goto :failed
if not "%NIMS_NO_SHORTCUT%"=="1" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=[Environment]::GetFolderPath('Desktop'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'NimsNeuro.lnk')); $s.TargetPath='%HOME_DIR%\run_nims.bat'; $s.WorkingDirectory='%HOME_DIR%'; $s.WindowStyle=7; $s.Save()" && echo     Desktop shortcut "NimsNeuro" made.
)

echo.
echo ============================================================
echo  Done. Start NIMS Neuro with the desktop shortcut or run_nims.bat.
if defined SKIPPED echo  Skipped optional features:%SKIPPED% ^(the rest works without them^)
if exist "%OLD_HOME_FILE%" python -I -c "import sys; o = open(sys.argv[1], encoding='utf-8').read(); o and print(f' NIMS Neuro now runs from {sys.argv[2]}.', f' The old copy in {o} is no longer used: you may delete it', ' (keep any projects you saved inside it).', sep=chr(10))" "%OLD_HOME_FILE%" "%HOME_DIR%"
del "%OLD_HOME_FILE%" 2>nul
echo ============================================================
pause
exit /b 0

:failed
echo.
echo Setup stopped because of the error above. Check the internet connection and try again;
echo if it fails again, send a photo of this window to the person who gave you NIMS Neuro.
pause
exit /b 1
