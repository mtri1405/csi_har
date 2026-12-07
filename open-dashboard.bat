@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "HAR_PYTHON="
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
    if not errorlevel 1 set HAR_PYTHON=".venv\Scripts\python.exe"
)
if not defined HAR_PYTHON (
    python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
    if not errorlevel 1 set "HAR_PYTHON=python"
)
if not defined HAR_PYTHON (
    py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
    if not errorlevel 1 set "HAR_PYTHON=py -3"
)
if not defined HAR_PYTHON (
    echo Python 3.10 or newer is required.
    popd
    pause
    exit /b 1
)

%HAR_PYTHON% -m har web --lan --open-browser %*
set "HAR_EXIT_CODE=%errorlevel%"
popd
if not "%HAR_EXIT_CODE%"=="0" pause
exit /b %HAR_EXIT_CODE%
