@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "DEMO_STEP=%~1"
if not defined DEMO_STEP set "DEMO_STEP=5"
python -u tools\live_stage3_bench.py --reviewed --step "%DEMO_STEP%" --out runs\stage3_unified_demo\live
set "DEMO_EXIT=%ERRORLEVEL%"
popd
if not "%DEMO_EXIT%"=="0" pause
exit /b %DEMO_EXIT%
