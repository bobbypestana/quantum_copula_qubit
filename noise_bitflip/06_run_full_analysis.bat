@echo off
echo ================================================================================
echo QUANTUM COPULA FULL ANALYSIS PIPELINE
echo ================================================================================
echo.

REM Activate conda environment
echo [1/5] Activating conda environment...
call conda activate copula_py312
if %errorlevel% neq 0 (
    echo ERROR: Failed to activate conda environment 'copula_py312'
    echo Please ensure the environment exists and conda is properly installed.
    pause
    exit /b 1
)
echo ✓ Environment activated successfully
echo.

REM Step 1: Run optimization
echo [2/5] Running quantum copula optimization...
echo ================================================================================
python 01_run_optimization_only.py
if %errorlevel% neq 0 (
    echo ERROR: Optimization failed
    pause
    exit /b 1
)
echo ✓ Optimization completed successfully
echo.

REM Step 2: Generate p-values
echo [3/5] Generating p-values with KS tests...
echo ================================================================================
python 02_run_custom_pvalues.py
if %errorlevel% neq 0 (
    echo ERROR: P-value generation failed
    pause
    exit /b 1
)
echo ✓ P-value generation completed successfully
echo.

REM Step 3: Create plots
echo [4/5] Creating visualization plots...
echo ================================================================================
python 03_create_plots.py
if %errorlevel% neq 0 (
    echo ERROR: Plot creation failed
    pause
    exit /b 1
)
echo ✓ Plot creation completed successfully
echo.

REM Step 4: Analyze copula predictions
echo [5/5] Analyzing copula predictions...
echo ================================================================================
python 04_analyze_copula_predictions.py
if %errorlevel% neq 0 (
    echo ERROR: Copula analysis failed
    pause
    exit /b 1
)
echo ✓ Copula analysis completed successfully
echo.

REM Final summary
echo ================================================================================
echo FULL ANALYSIS PIPELINE COMPLETED SUCCESSFULLY
echo ================================================================================
echo.
echo Results saved in:
echo - Optimization data: optimization_data\
echo - Figures: optimization_figures\
echo - Logs: logs\
echo.
echo You can now view the generated plots and analyze the results.
echo.
pause
