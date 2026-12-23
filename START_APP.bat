@echo off
rem Double-click to open the app. The first start sets things up and takes a few minutes.
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
  if not exist "%USERPROFILE%\.local\bin\uv.exe" (
    echo First start: getting the installer tool uv from astral.sh ...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  )
)
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
if not exist ".venv\ready" (
  echo Setting up Python 3.12 and the packages. This happens once.
  call uv venv --allow-existing --python 3.12 .venv || goto :fail
  call uv pip install --python .venv\Scripts\python.exe --torch-backend cpu -r requirements.txt -e . || goto :fail
  echo ok> .venv\ready
)
echo Opening OceanEmbed. Keep this window open while you use the app; close it to stop.
.venv\Scripts\python.exe -m streamlit run app\main.py --server.address localhost
goto :eof
:fail
echo.
echo Setup did not finish. Check the internet connection and double-click this file again.
pause
