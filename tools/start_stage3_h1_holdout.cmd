@echo off
setlocal
pushd "%~dp0.." || exit /b 1
python -u tools\collect_dataset.py --calibration calib/stage3_steps/height_profiles.json --step 5 --out data/stage3/test/h1_holdout --plan data/scene_plan_stage3_h1_holdout.csv --split test --rig-setting H1 --paired-round --exposure-us 1900 --gain-db 0
set "CAPTURE_EXIT=%ERRORLEVEL%"
popd
if not "%CAPTURE_EXIT%"=="0" pause
exit /b %CAPTURE_EXIT%
