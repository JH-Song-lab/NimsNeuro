@echo off
rem NIMS Neuro updater for a copy made with git clone: double-click it to get the newest version from GitHub
rem (git pull), then install_nims.bat brings the libraries in line (the environment is kept).
rem A folder handed over on USB is updated by replacing the folder and running install_nims.bat (docs/SETUP.md).
rem git pull may replace this file too, so it runs from a copy in %TEMP%.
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

if not exist ".git" (
    echo This folder was not made with git clone, so it cannot download new code by itself.
    echo To update it: replace this folder with the new NimsNeuro folder, then run install_nims.bat.
    goto :stop
)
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

:stop
pause
exit /b
