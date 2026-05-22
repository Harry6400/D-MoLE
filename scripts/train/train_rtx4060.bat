@echo off
REM RTX 4060 training script - single GPU, suitable for quick validation

cd /d "%~dp0..\.."

echo ========================================
echo D-MoLE RTX 4060 Training Script
echo ========================================
echo.

REM Check if data exists
if not exist "data\rml2016a\processed\X_iq_train.npy" (
    echo Data not preprocessed, running preprocessing first...
    call scripts\preprocess\preprocess_rml2016a.bat
)

REM Set training parameters (optimized for RTX 4060)
set MODEL_NAME=pretrained/InternVL2-2B
set OUTPUT_DIR=output\rml2016a_rtx4060
set DATA_DIR=data\rml2016a\processed
set MODALITIES=iq,constellation,spectrogram
set NUM_CLASSES=11
set EPOCHS=100
set BATCH_SIZE=16
set LEARNING_RATE=1e-4
set WARMUP_EPOCHS=5
set EARLY_STOPPING_PATIENCE=10

REM Create output directory
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

echo Training configuration:
echo - Model: %MODEL_NAME%
echo - Batch size: %BATCH_SIZE% (optimized for RTX 4060 8GB VRAM)
echo - Learning rate: %LEARNING_RATE% (dynamic cosine annealing)
echo - Early stopping patience: %EARLY_STOPPING_PATIENCE% epochs
echo - Data: 9900 samples (SNR>0, 100 per group)
echo.

REM Run training
echo Starting training...
python scripts\train\train_rml2016a_rtx4060.py ^
    --model_name_or_path "%MODEL_NAME%" ^
    --output_dir "%OUTPUT_DIR%" ^
    --data_dir "%DATA_DIR%" ^
    --modalities "%MODALITIES%" ^
    --num_classes %NUM_CLASSES% ^
    --num_train_epochs %EPOCHS% ^
    --batch_size %BATCH_SIZE% ^
    --learning_rate %LEARNING_RATE% ^
    --warmup_epochs %WARMUP_EPOCHS% ^
    --early_stopping_patience %EARLY_STOPPING_PATIENCE%

echo.
echo Training completed!
pause
