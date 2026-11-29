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
echo  Building Dream Air Eye Tracking. First time takes about 10-20 minutes
echo  (it downloads about 3 GB of GPU training tools once).
echo  Details are written to build_log.txt
echo.
if not exist "%TOOLS%" mkdir "%TOOLS%"
echo Build started %date% %time% > "%LOG%"

rem ---------------------------------------------------------------- 1. Python
if exist "%VPY%" goto have_venv
echo  [1/6] Getting the build tools (Python %PYVER%)...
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
echo  [2/6] Installing libraries...
"%VPY%" -m pip install --upgrade pip >> "%LOG%" 2>&1
"%VPY%" -m pip install -r "%ROOT%requirements.txt" pyinstaller >> "%LOG%" 2>&1
if errorlevel 1 (
    echo  Installing libraries failed. See build_log.txt
    goto failed
)

rem ---------------------------------------------------------------- 3. training tools (GPU)
echo  [3/6] Installing the training tools (PyTorch for your NVIDIA GPU)...
"%VPY%" -c "import torch, onnx; assert torch.cuda.is_available()" >> "%LOG%" 2>&1
if not errorlevel 1 goto have_torch
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128 >> "%LOG%" 2>&1
"%VPY%" -m pip install onnx >> "%LOG%" 2>&1
:have_torch
set "TRAIN_OK=no"
"%VPY%" -m eyetrack.selftest_train >> "%LOG%" 2>&1
if not errorlevel 1 set "TRAIN_OK=yes"
if "%TRAIN_OK%"=="no" echo  Note: the training test failed (the app still works). Send build_log.txt to Claude.

rem ---------------------------------------------------------------- 4. build
echo  [4/6] Building the app...
if exist "%TOOLS%\dist" rmdir /s /q "%TOOLS%\dist"
"%VPY%" -m PyInstaller --noconfirm --windowed --name DreamAirEyeTracking --collect-all openvr --collect-all onnxruntime --hidden-import PIL._tkinter_finder --exclude-module torch --exclude-module onnx --distpath "%TOOLS%\dist" --workpath "%TOOLS%\work" --specpath "%TOOLS%" "%ROOT%app.py" >> "%LOG%" 2>&1
if not exist "%TOOLS%\dist\DreamAirEyeTracking\DreamAirEyeTracking.exe" (
    echo  The build failed. See build_log.txt
    goto failed
)

rem ---------------------------------------------------------------- 5. self-test
echo  [5/6] Testing the app (a window opens for about 15 seconds)...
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

rem ---------------------------------------------------------------- 6. VRCFT module
echo  [6/6] Building the VRCFaceTracking module (close VRCFaceTracking first)...
set "MODULE_OK=no"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%vrcft-module\build_module.ps1" -Root "%ROOT:~0,-1%" -Tools "%TOOLS%" >> "%LOG%" 2>&1
if not errorlevel 1 set "MODULE_OK=yes"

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
if "%TRAIN_OK%"=="yes" echo   Training tools: OK
if "%TRAIN_OK%"=="no"  echo   Training tools: NOT working - send build_log.txt to Claude
if "%MODULE_OK%"=="yes" echo   VRCFT module: installed (restart VRCFaceTracking)
if "%MODULE_OK%"=="no"  echo   VRCFT module: NOT built - tell Claude (build_log.txt)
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
