@echo off
REM 可视化时频谱图脚本

REM 设置工作目录
cd /d "%~dp0..\.."

REM 创建输出目录
if not exist "visualize_data" mkdir "visualize_data"

REM 可视化命令
echo Visualizing spectrograms...
python scripts\preprocess\visualize_spectrograms.py

echo Visualization completed!
pause