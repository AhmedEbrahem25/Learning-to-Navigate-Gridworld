@echo off
rem One click: set up Python, check the code runs, then open every deliverable.
rem   OPEN_DELIVERABLES.bat        tests + demo replays + open everything
rem   OPEN_DELIVERABLES.bat full   also re-trains all agents (experiment.py, sensitivity.py)
setlocal
cd /d "%~dp0"
title Gridworld deliverables

echo === 1/4  Python environment ===
if exist ".venv\Scripts\python.exe" goto venv_ready
echo Creating .venv ...
py -3.13 -m venv .venv 2>nul || python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto no_python
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
if errorlevel 1 goto failed
:venv_ready
set "PY=.venv\Scripts\python.exe"

echo.
echo === 2/4  Unit tests ===
"%PY%" -m unittest -v
if errorlevel 1 goto failed

if /i not "%~1"=="full" goto demos
echo.
echo === Full run: training, evaluation, bonus, sensitivity ===
"%PY%" experiment.py
if errorlevel 1 goto failed
"%PY%" sensitivity.py
if errorlevel 1 goto failed

:demos
echo.
echo === 3/4  Learned-policy replays (GIFs in results\) ===
"%PY%" demo.py --method "Value Iteration"
"%PY%" demo.py --method "Q-learning"
"%PY%" demo.py --method "REINFORCE"
"%PY%" demo.py --method "REINFORCE" --condition "New starts" --seed 0 --episode 9
"%PY%" demo.py --method "REINFORCE" --condition "New starts" --seed 0 --episode 39

echo.
echo === 4/4  Opening the deliverables ===
start "" "deliverables.html"
start "" "REPORT.pdf"
if exist "DISCUSSION.pdf" start "" "DISCUSSION.pdf"
start "" "https://github.com/AhmedEbrahem25/Learning-to-Navigate-Gridworld"
start "" "%~dp0results"
echo Done.
pause
exit /b 0

:no_python
echo Python 3.13 was not found. Install it from python.org and tick "Add to PATH".
pause
exit /b 1

:failed
echo Something failed. Read the messages above.
pause
exit /b 1
