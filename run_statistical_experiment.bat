@echo off
echo ============================================
echo Statistical Experiment for Set Selection
echo ============================================
echo.
echo Start Time: %date% %time%
echo.
echo Configuration:
echo   - Samples: 1000 per dataset
echo   - Datasets: HotpotQA, MuSiQue, MultiHop-RAG
echo   - K values: 5, 10, 15
echo   - Methods: top_k, fl_greedy, simple_icas
echo   - Features: p-value, Cohen's d, Bootstrap CI
echo.
echo Estimated time: 3-4 hours
echo ============================================
echo.

cd /d "C:\Users\jihoo\Desktop\jihoon_work_forder\MultiModalRag\SetSelection_MultiModal_RAG"

py experiment_with_statistics.py --samples 1000 --k-values 5 10 15 --methods top_k fl_greedy simple_icas --output "results/statistical_1000samples"

echo.
echo ============================================
echo Experiment Complete!
echo End Time: %date% %time%
echo Results: results/statistical_1000samples/
echo ============================================
pause
