@echo off
REM Evaluation script

cd /d "%~dp0..\.."

echo ========================================
echo D-MoLE RML2016a Evaluation Script
echo ========================================
echo.

REM Check if model exists
if not exist "output\rml2016a_rtx4060\best_model.pt" (
    echo Model not found, please train first!
    pause
    exit /b 1
)

REM Run evaluation
echo Starting evaluation...
python scripts\train\train_rml2016a_rtx4060.py ^
    --data_dir data\rml2016a\processed ^
    --output_dir output\rml2016a_rtx4060 ^
    --modalities iq,constellation,spectrogram ^
    --num_classes 11 ^
    --batch_size 16 ^
    --eval_only

echo.
echo Evaluation completed!
pause
