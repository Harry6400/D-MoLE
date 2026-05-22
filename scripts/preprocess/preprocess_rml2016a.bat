@echo off
REM Data preprocessing script

REM Set working directory
cd /d "%~dp0..\.."

REM Create output directory
if not exist "data\rml2016a\processed" mkdir "data\rml2016a\processed"

REM Process RML2016a dataset
echo Processing RML2016a dataset...
python scripts\preprocess\process_rml2016a.py

echo Preprocessing completed!
pause
