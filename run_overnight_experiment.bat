@echo off
REM =====================================================
REM Overnight Experiment Runner
REM SetSelection MultiModal RAG - Final Experiments
REM =====================================================

cd /d "C:\Users\jihoo\Desktop\jihoon_work_forder\MultiModalRag\SetSelection_MultiModal_RAG"

REM Generate timestamp for output directory
for /f "tokens=2 delims==" %%I in ('wmic os get localdatetime /format:list') do set datetime=%%I
set TIMESTAMP=%datetime:~0,8%_%datetime:~8,6%

echo =====================================================
echo Starting Experiment at %TIMESTAMP%
echo Output: results/experiment_%TIMESTAMP%
echo =====================================================

REM Create output directory
if not exist "results\experiment_%TIMESTAMP%" mkdir "results\experiment_%TIMESTAMP%"

REM Run main experiment
REM - 100 samples per dataset
REM - 3 datasets: hotpotqa, musique, multihop_rag
REM - 3 k values: 5, 10, 15
REM - 4 methods: top_k, top_k_rerank, fl_greedy, simple_icas
REM - Checkpoints saved automatically every dataset/k combination

py experiment_generalization.py ^
    --samples 100 ^
    --k-values 5 10 15 ^
    --methods top_k top_k_rerank fl_greedy simple_icas ^
    --output "results/experiment_%TIMESTAMP%"

echo =====================================================
echo Experiment Completed!
echo Results saved to: results/experiment_%TIMESTAMP%
echo =====================================================

pause
