@echo off
setlocal enabledelayedexpansion

echo ========================================
echo    D-MoLE RML2016a Project Runner
echo ========================================
echo.
echo Select operation:
echo 1. Data Preprocessing
echo 2. Training (RTX 4060)
echo 3. Evaluation
echo 4. Full Pipeline (Preprocess + Train + Evaluate)
echo 5. Exit
echo.

set /p choice=Enter option (1-5): 

if "%choice%"=="1" goto option1
if "%choice%"=="2" goto option2
if "%choice%"=="3" goto option3
if "%choice%"=="4" goto option4
if "%choice%"=="5" goto option5
goto invalid

:option1
echo.
echo Running data preprocessing...
call scripts\preprocess\preprocess_rml2016a.bat
echo.
echo Preprocessing completed!
pause
goto end

:option2
echo.
echo Running training (RTX 4060)...
call scripts\train\train_rtx4060.bat
echo.
echo Training completed!
pause
goto end

:option3
echo.
echo Running evaluation...
call scripts\evaluate\evaluate_rml2016a.bat
echo.
echo Evaluation completed!
pause
goto end

:option4
echo.
echo Running full pipeline...
echo.
echo Step 1: Data Preprocessing...
call scripts\preprocess\preprocess_rml2016a.bat
echo.
echo Step 2: Training (RTX 4060)...
call scripts\train\train_rtx4060.bat
echo.
echo Step 3: Evaluation...
call scripts\evaluate\evaluate_rml2016a.bat
echo.
echo Full pipeline completed!
pause
goto end

:option5
echo.
echo Exiting...
goto end

:invalid
echo.
echo Invalid option!
pause

:end
endlocal
