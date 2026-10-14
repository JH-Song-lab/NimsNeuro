@echo off
rem NIMS Neuro launcher: double-click it, or drop a .nimsws workspace file (or its project folder) onto it.
rem Uses the conda environment below (create it once: see README, install section).
setlocal
set "ENV_NAME=nimsneuro"
cd /d "%~dp0"

rem find conda (Anaconda / Miniconda in the usual places, else on PATH)
set "CONDA_BAT="
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3" "C:\miniconda3" "C:\anaconda3") do (
    if not defined CONDA_BAT if exist "%%~D\condabin\conda.bat" set "CONDA_BAT=%%~D\condabin\conda.bat"
)
if not defined CONDA_BAT (
    for /f "delims=" %%C in ('where conda.bat 2^>nul') do if not defined CONDA_BAT set "CONDA_BAT=%%C"
)
if not defined CONDA_BAT (
    echo Conda was not found. Install Miniconda / Anaconda, or edit CONDA_BAT in this file.
    pause
    exit /b 1
)

call "%CONDA_BAT%" activate %ENV_NAME%
if errorlevel 1 (
    echo The conda environment "%ENV_NAME%" does not exist. Create it once in Anaconda Prompt:
    echo     conda create -n %ENV_NAME% python=3.12 -y
    echo     conda activate %ENV_NAME%
    echo     pip install -e ".[iclabel]"
    pause
    exit /b 1
)

python -m nims %*
if errorlevel 1 pause
