@echo off
REM ============================================
REM Sync Main src to Colab src_package
REM ============================================

echo.
echo ========================================
echo  Syncing src to Colab src_package
echo ========================================
echo.

set MAIN_SRC=src
set COLAB_SRC=exp_real\colab_bge_experiment_FIXED\src_package\src

echo Source: %MAIN_SRC%
echo Target: %COLAB_SRC%
echo.

REM Core algorithm files
echo [1/9] Syncing FL Greedy files...
copy /Y "%MAIN_SRC%\fl_greedy.py" "%COLAB_SRC%\fl_greedy.py" >nul
copy /Y "%MAIN_SRC%\fl_greedy_improved.py" "%COLAB_SRC%\fl_greedy_improved.py" >nul
copy /Y "%MAIN_SRC%\fl_greedy_rigorous.py" "%COLAB_SRC%\fl_greedy_rigorous.py" >nul
echo   - fl_greedy.py
echo   - fl_greedy_improved.py
echo   - fl_greedy_rigorous.py

REM Unified optimizer
echo [2/9] Syncing Unified Optimizer...
copy /Y "%MAIN_SRC%\unified_optimizer.py" "%COLAB_SRC%\unified_optimizer.py" >nul
echo   - unified_optimizer.py

REM IRI extractor
echo [3/9] Syncing IRI Extractor...
copy /Y "%MAIN_SRC%\iri_extractor_2025.py" "%COLAB_SRC%\iri_extractor_2025.py" >nul
echo   - iri_extractor_2025.py

REM Config
echo [4/9] Syncing Config...
copy /Y "%MAIN_SRC%\config.py" "%COLAB_SRC%\config.py" >nul
echo   - config.py

REM Data structures
echo [5/9] Syncing Data Structures...
copy /Y "%MAIN_SRC%\data_structures.py" "%COLAB_SRC%\data_structures.py" >nul
echo   - data_structures.py

REM Objective function
echo [6/9] Syncing Objective Function...
copy /Y "%MAIN_SRC%\objective_function_v2.py" "%COLAB_SRC%\objective_function_v2.py" >nul
echo   - objective_function_v2.py

REM Answer generator
echo [7/9] Syncing Answer Generator...
copy /Y "%MAIN_SRC%\answer_generator_gpt.py" "%COLAB_SRC%\answer_generator_gpt.py" >nul
echo   - answer_generator_gpt.py

REM Corpus manager
echo [8/9] Syncing Corpus Manager...
copy /Y "%MAIN_SRC%\corpus_manager.py" "%COLAB_SRC%\corpus_manager.py" >nul
echo   - corpus_manager.py

REM BM25 searcher
echo [9/9] Syncing BM25 Searcher...
copy /Y "%MAIN_SRC%\bm25_searcher_fast.py" "%COLAB_SRC%\bm25_searcher_fast.py" >nul
echo   - bm25_searcher_fast.py

echo.
echo ========================================
echo  Sync Completed Successfully!
echo ========================================
echo.

REM Verification
echo Verifying imports...
python -c "from src.fl_greedy_improved import ImprovedFLGreedy; from src.unified_optimizer import UnifiedOptimizer; print('Import test: OK')" 2>nul
if %ERRORLEVEL% EQU 0 (
    echo   Import test: PASSED
) else (
    echo   Import test: FAILED ^(check syntax^)
)

echo.
pause
