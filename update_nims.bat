@echo off
rem NIMS Neuro updater: double-click it to get the newest version from GitHub; then install_nims.bat brings the
rem libraries in line (the environment is kept).
rem   - a folder made with git clone: git pull
rem   - any other folder (ZIP, USB): the new version is downloaded into %TEMP% as a ZIP and checked, then its
rem     install_nims.bat puts the program files into this folder. What the user made stays.
rem An update replaces this file too, so it runs from a copy in %TEMP%.
rem   NIMS_UPDATE_ZIP=<address>   another ZIP (tests)
if /i not "%~1"=="--from-temp" (
    copy /y "%~f0" "%TEMP%\nims_update_run.bat" >nul
    "%TEMP%\nims_update_run.bat" --from-temp "%~dp0"
)
setlocal
set "HERE=%~2"
cd /d "%HERE%"

rem clicking in this window must not pause it (console QuickEdit mode off for this window)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$k=Add-Type -Name C -Namespace QuickEdit -PassThru -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern System.IntPtr GetStdHandle(int h); [DllImport(\"kernel32.dll\")] public static extern bool GetConsoleMode(System.IntPtr h, out int m); [DllImport(\"kernel32.dll\")] public static extern bool SetConsoleMode(System.IntPtr h, int m);'; $h=$k::GetStdHandle(-10); $m=0; if ($k::GetConsoleMode($h, [ref]$m)) { [void]$k::SetConsoleMode($h, ($m -bor 0x80) -band (-bnot 0x40)) }" >nul 2>&1

echo ============================================================
echo  NIMS Neuro update
echo ============================================================

if not exist ".git" goto :zip
where git >nul 2>&1
if errorlevel 1 (
    echo git was not found: install Git for Windows ^(https://git-scm.com/download/win^) and run this again.
    goto :stop
)
echo Getting the new version from GitHub...
for /f "delims=" %%B in ('git rev-parse --abbrev-ref HEAD') do set "BRANCH=%%B"
for /f "delims=" %%H in ('git rev-parse --short HEAD') do set "BEFORE=%%H"
git pull --ff-only
if errorlevel 1 (
    echo.
    echo The new version could not be downloaded. Either there is no internet / GitHub login, or files in this
    echo folder were changed by hand ^(git status lists them^). Nothing was changed; ask the person who gave
    echo you NIMS Neuro.
    goto :stop
)
for /f "delims=" %%H in ('git rev-parse --short HEAD') do set "AFTER=%%H"
if "%BEFORE%"=="%AFTER%" (
    echo Already the newest version ^(%BRANCH% %AFTER%^).
) else (
    echo Updated %BRANCH%: %BEFORE% -^> %AFTER%. Changes:
    git log --oneline %BEFORE%..%AFTER%
)
echo.
echo Updating the libraries...
call "%HERE%install_nims.bat"
exit /b

rem --- a folder without git ------------------------------------------------------------------------------------
:zip
if not exist "run_nims.bat" goto :not_nims
if not exist "app\nims\__init__.py" goto :not_nims
if not defined NIMS_UPDATE_ZIP set "NIMS_UPDATE_ZIP=https://github.com/JH-Song-lab/NimsNeuro/archive/refs/heads/main.zip"
set "NEW=%TEMP%\nims_update"
rd /s /q "%NEW%" 2>nul
mkdir "%NEW%\files"
echo Getting the new version from GitHub...
curl.exe -L --fail --silent --show-error -o "%NEW%\new.zip" "%NIMS_UPDATE_ZIP%"
if errorlevel 1 goto :no_download
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; try { Expand-Archive -LiteralPath (Join-Path $env:NEW 'new.zip') -DestinationPath (Join-Path $env:NEW 'files') -ErrorAction Stop } catch { exit 1 }"
if errorlevel 1 goto :no_download
set "FRESH="
for /d %%D in ("%NEW%\files\*") do set "FRESH=%%D"
for %%F in (install_nims.bat run_nims.bat update_nims.bat app\nims\__init__.py app\pyproject.toml app\release.json) do if not exist "%FRESH%\%%F" goto :no_download
fc /b "%FRESH%\app\release.json" "app\release.json" >nul 2>&1
if not errorlevel 1 (
    rd /s /q "%NEW%" 2>nul
    echo Already the newest version. Checking the libraries...
    call "%HERE%install_nims.bat"
    exit /b
)
rem from here on files change; stopped halfway, running this file again completes it
set "NIMS_UPDATE_FOLDER=%HERE%"
if "%NIMS_UPDATE_FOLDER:~-1%"=="\" set "NIMS_UPDATE_FOLDER=%NIMS_UPDATE_FOLDER:~0,-1%"
call "%FRESH%\install_nims.bat"
cd /d "%HERE%"
rd /s /q "%NEW%" 2>nul
exit /b

:not_nims
echo This is not a NimsNeuro folder: nothing was changed.
goto :stop

:no_download
rd /s /q "%NEW%" 2>nul
echo.
echo The new version could not be downloaded. Nothing was changed: NIMS Neuro works as before.
echo Check the internet connection and try again, or update from a USB stick ^(docs\SETUP.md^).
goto :stop

:stop
pause
exit /b
