@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Probe interpreters, not E0: never retry a failed setup with another Python.
for %%P in (python.exe python3.exe py.exe) do (
    if not "%%~$PATH:P"=="" (
        set "python=%%~$PATH:P"
        set "options="
        if "%%P"=="py.exe" set "options=-3"
        call :probe
        if not errorlevel 1 goto run
    )
)
echo E0 needs Python 3.11+ on PATH. Install Python or activate an existing environment. 1>&2
exit /b 2

:probe
"%python%" %options% -I -B -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
exit /b %errorlevel%

:run
"%python%" %options% -I -B -X utf8 "%~dp0e0_bootstrap.py" %*
exit /b %errorlevel%
