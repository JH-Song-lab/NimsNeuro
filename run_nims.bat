@echo off
rem NIMS Neuro launcher: double-click it, or drop a .nimsws workspace file (or its project folder) onto it.
rem Uses the conda environment below (made once by install_nims.bat, see docs\SETUP.md).
setlocal
set "ENV_NAME=nimsneuro"
cd /d "%~dp0app"

rem clicking in this window must not pause it (console QuickEdit mode off for this window)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$k=Add-Type -Name C -Namespace QuickEdit -PassThru -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern System.IntPtr GetStdHandle(int h); [DllImport(\"kernel32.dll\")] public static extern bool GetConsoleMode(System.IntPtr h, out int m); [DllImport(\"kernel32.dll\")] public static extern bool SetConsoleMode(System.IntPtr h, int m);'; $h=$k::GetStdHandle(-10); $m=0; if ($k::GetConsoleMode($h, [ref]$m)) { [void]$k::SetConsoleMode($h, ($m -bor 0x80) -band (-bnot 0x40)) }" >nul 2>&1

rem find conda (Miniforge / Miniconda / Anaconda in the usual places, else on PATH)
set "CONDA_BAT="
for %%D in ("%USERPROFILE%\miniforge3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniforge3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3" "C:\miniforge3" "C:\miniconda3" "C:\anaconda3") do (
    if not defined CONDA_BAT if exist "%%~D\condabin\conda.bat" set "CONDA_BAT=%%~D\condabin\conda.bat"
)
if not defined CONDA_BAT (
    for /f "delims=" %%C in ('where conda.bat 2^>nul') do if not defined CONDA_BAT set "CONDA_BAT=%%C"
)
if not defined CONDA_BAT (
    echo Conda was not found. Double-click install_nims.bat in this folder first ^(see docs\SETUP.md^).
    pause
    exit /b 1
)

call "%CONDA_BAT%" activate %ENV_NAME%
if errorlevel 1 (
    echo The conda environment "%ENV_NAME%" does not exist.
    echo Double-click install_nims.bat in this folder once ^(see docs\SETUP.md^).
    pause
    exit /b 1
)

python -m nims %*
if errorlevel 1 pause
