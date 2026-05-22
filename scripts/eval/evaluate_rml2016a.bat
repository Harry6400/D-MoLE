@echo off
REM 评估脚本

REM 设置工作目录
cd /d "%~dp0..\.."

REM 检查模型是否存在
if not exist "output\rml2016a_internvl2_5_2b" (
    echo Model not found, please run training first!
    pause
    exit /b 1
)

REM 评估参数
set MODEL_NAME=internvl2_5_2b
set OUTPUT_DIR=output\rml2016a_%MODEL_NAME%
set DATA_DIR=data\rml2016a\processed
set MODALITIES=iq,constellation,spectrogram
set NUM_CLASSES=11

REM 评估命令
echo Starting evaluation...

python scripts\eval\evaluate_rml2016a.py ^
    --model_name_or_path "%OUTPUT_DIR%" ^
    --data_dir "%DATA_DIR%" ^
    --modalities "%MODALITIES%" ^
    --num_classes "%NUM_CLASSES%" ^
    --output_dir "%OUTPUT_DIR%\evaluation"

echo Evaluation completed!
pause