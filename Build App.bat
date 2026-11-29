@echo off
setlocal EnableExtensions
rem ======================================================================
rem  Builds DreamAirEyeTracking.exe on this PC. Just double-click it.
rem  Result: App\DreamAirEyeTracking.exe   (recordings stay in App\data)
rem  Everything it downloads stays in the build-tools folder next to this file.
rem ======================================================================
cd /d "%~dp0"
set "ROOT=%~dp0"
set "TOOLS=%ROOT%build-tools"
set "LOG=%ROOT%build_log.txt"
set "PYVER=3.12.10"
set "PRIVPY=%TOOLS%\python\python.exe"
set "VENV=%TOOLS%\venv"
set "VPY=%VENV%\Scripts\python.exe"

title Building Dream Air Eye Tracking
echo.
echo  Building Dream Air Eye Tracking. First time takes about 5-10 minutes.
echo  Details are written to build_log.txt
echo.
if not exist "%TOOLS%" mkdir "%TOOLS%"
echo Build started %date% %time% > "%LOG%"

rem ---------------------------------------------------------------- 1. Python
if exist "%VPY%" goto have_venv
echo  [1/4] Getting the build tools (Python %PYVER%)...
if exist "%PRIVPY%" goto make_venv
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/%PYVER%/python-%PYVER%-amd64.exe' -OutFile '%TOOLS%\python-installer.exe'" >> "%LOG%" 2>&1
if not exist "%TOOLS%\python-installer.exe" (
    echo  Could not download Python. Check your internet connection.
    goto failed
)
start "" /wait "%TOOLS%\python-installer.exe" /quiet InstallAllUsers=0 TargetDir="%TOOLS%\python" Include_launcher=0 Include_test=0 Include_doc=0 Shortcuts=0 AssociateFiles=0 PrependPath=0 >> "%LOG%" 2>&1

:make_venv
set "BASEPY="
if exist "%PRIVPY%" set "BASEPY=%PRIVPY%"
if not defined BASEPY (
    rem Python 3.12 was already installed elsewhere on this PC; use that one.
    for /f "delims=" %%P in ('py -3.12 -c "import sys;print(sys.executable)" 2^>nul') do set "BASEPY=%%P"
)
if not defined BASEPY (
    for /f "delims=" %%P in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "BASEPY=%%P"
)
if not defined BASEPY (
    echo  Python could not be set up. See build_log.txt
    goto failed
)
echo Using base Python: %BASEPY% >> "%LOG%"
"%BASEPY%" -m venv "%VENV%" >> "%LOG%" 2>&1
if not exist "%VPY%" (
    echo  Could not create the build environment. See build_log.txt
    goto failed
)

:have_venv
"%VPY%" -c "import tkinter" >> "%LOG%" 2>&1
if errorlevel 1 (
    echo  The Python found on this PC is missing tkinter. See build_log.txt
    goto failed
)

rem ---------------------------------------------------------------- 2. libraries
echo  [2/4] Installing libraries...
"%VPY%" -m pip install --upgrade pip >> "%LOG%" 2>&1
"%VPY%" -m pip install -r "%ROOT%requirements.txt" pyinstaller >> "%LOG%" 2>&1
if errorlevel 1 (
    echo  Installing libraries failed. See build_log.txt
    goto failed
)

rem ---------------------------------------------------------------- 3. build
echo  [3/4] Building the app...
if exist "%TOOLS%\dist" rmdir /s /q "%TOOLS%\dist"
"%VPY%" -m PyInstaller --noconfirm --windowed --name DreamAirEyeTracking --collect-all openvr --hidden-import PIL._tkinter_finder --distpath "%TOOLS%\dist" --workpath "%TOOLS%\work" --specpath "%TOOLS%" "%ROOT%app.py" >> "%LOG%" 2>&1
if not exist "%TOOLS%\dist\DreamAirEyeTracking\DreamAirEyeTracking.exe" (
    echo  The build failed. See build_log.txt
    goto failed
)

rem ---------------------------------------------------------------- 4. self-test
echo  [4/4] Testing the app (a window opens for about 15 seconds)...
set "BUILT=%TOOLS%\dist\DreamAirEyeTracking"
if exist "%BUILT%\selftest_result.txt" del "%BUILT%\selftest_result.txt"
start "" /wait "%BUILT%\DreamAirEyeTracking.exe" --selftest
if exist "%BUILT%\selftest_result.txt" (
    type "%BUILT%\selftest_result.txt" >> "%LOG%"
    findstr /b "PASS" "%BUILT%\selftest_result.txt" >nul
    if errorlevel 1 (
        echo  Self-test FAILED. See build_log.txt
        type "%BUILT%\selftest_result.txt"
        goto failed
    )
    del "%BUILT%\selftest_result.txt"
) else (
    echo  Self-test did not finish. Windows security may have blocked the app. See build_log.txt
    goto failed
)

rem ---------------------------------------------------------------- install into App\
robocopy "%BUILT%" "%ROOT%App" /E /NFL /NDL /NJH /NJS /NP >> "%LOG%" 2>&1
if errorlevel 8 (
    echo  Could not copy the app into the App folder. Is the app still open?
    goto failed
)
echo Build finished %date% %time% >> "%LOG%"
echo.
echo  ============================================================
echo   Done!  Your app is:  App\DreamAirEyeTracking.exe
echo  ============================================================
echo.
explorer "%ROOT%App"
pause
exit /b 0

:failed
echo.
echo  Build stopped. Send build_log.txt to Claude to look at.
echo Build FAILED %date% %time% >> "%LOG%"
pause
exit /b 1
