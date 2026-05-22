@echo off
REM 训练脚本

REM 设置工作目录
cd /d "%~dp0..\.."

REM 检查数据是否处理
if not exist "data\rml2016a\processed\X_iq_train.npy" (
    echo Data not processed, running preprocessing...
    call scripts\preprocess\preprocess_rml2016a.bat
)

REM 训练参数
set MODEL_NAME=internvl2_5_2b
set OUTPUT_DIR=output\rml2016a_%MODEL_NAME%
set DATA_DIR=data\rml2016a\processed
set MODALITIES=iq,constellation,spectrogram
set NUM_CLASSES=11
set EPOCHS=100
set BATCH_SIZE=32
set LEARNING_RATE=1e-4

REM 创建输出目录
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

REM 训练命令
echo Starting training...

REM 使用DeepSpeed进行分布式训练
deepspeed --num_gpus 4 --master_port 29500 scripts\train\train_rml2016a.py ^
    --model_name_or_path "%MODEL_NAME%" ^
    --output_dir "%OUTPUT_DIR%" ^
    --data_dir "%DATA_DIR%" ^
    --modalities "%MODALITIES%" ^
    --num_classes "%NUM_CLASSES%" ^
    --num_train_epochs "%EPOCHS%" ^
    --per_device_train_batch_size "%BATCH_SIZE%" ^
    --per_device_eval_batch_size "%BATCH_SIZE%" ^
    --learning_rate "%LEARNING_RATE%" ^
    --warmup_ratio 0.1 ^
    --weight_decay 0.01 ^
    --deepspeed_config "zero_stage3_config_4gpu.json" ^
    --save_strategy "epoch" ^
    --evaluation_strategy "epoch" ^
    --load_best_model_at_end true ^
    --metric_for_best_model "accuracy" ^
    --greater_is_better true ^
    --logging_steps 10 ^
    --run_name "rml2016a_training"

echo Training completed!
pause