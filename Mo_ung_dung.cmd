@echo off
setlocal
pushd "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py
) else if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" main.py
) else if exist "%ProgramFiles%\Python313\python.exe" (
    "%ProgramFiles%\Python313\python.exe" main.py
) else (
    py -3 main.py
)
set "PHUCCHE_EXIT=%ERRORLEVEL%"
if not "%PHUCCHE_EXIT%"=="0" (
    echo.
    echo Khong mo duoc ung dung. Xem README.md de cai dung Python va thu vien.
    pause
)
popd
exit /b %PHUCCHE_EXIT%
