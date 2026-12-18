@echo off
setlocal
pushd "%~dp0.." || exit /b 1
python -u tools\collect_dataset.py --calibration calib/card_session_20261210/measurements.json --step 3 --out data/raw/stage2_redo_h0/non_catalogue_followup --plan data/scene_plan_stage2_non_catalogue_followup.csv --split train --rig-setting H0 --noncat-round --with-standard-mix --roi-x 320 1040 --roi-y 335 925 --exposure-us 1900 --gain-db 0
set "CAPTURE_EXIT=%ERRORLEVEL%"
popd
if not "%CAPTURE_EXIT%"=="0" pause
exit /b %CAPTURE_EXIT%
