@echo off
setlocal

REM Run training with system Python
py -3 train_action_model.py --profile fast --device cuda --pin_memory --data_dir "%~dp0videos" --output_dir "%~dp0models"

endlocal
