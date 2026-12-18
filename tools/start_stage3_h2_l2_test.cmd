@echo off
setlocal
pushd "%~dp0.." || exit /b 1
python -u tools\collect_dataset.py --calibration calib/stage3_steps/height_profiles.json --step 7 --out data/stage3/test/h2_l2_paired --plan data/scene_plan_stage3_h2_l2.csv --split test --rig-setting H2 --test-round --reference-images data/stage3/test/h2_l1_selected/images --exposure-us 1900 --gain-db 0
set "CAPTURE_EXIT=%ERRORLEVEL%"
popd
if not "%CAPTURE_EXIT%"=="0" pause
exit /b %CAPTURE_EXIT%
