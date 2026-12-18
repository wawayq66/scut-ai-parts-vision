@echo off
cd /d "%~dp0.."
if not exist calib\step12\profiles.json (
 echo Run python tools\calibrate_step12.py first
 pause
 exit /b 1
)
python -u tools\live_stage3_bench.py --reviewed --step 12 --height-profiles calib/step12/profiles.json --out runs/step12_live
if errorlevel 1 pause
