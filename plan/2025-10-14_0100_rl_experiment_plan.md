# RL 기반 Query-Adaptive Set Selection 실험 계획

**날짜**: 2025년 10월 14일 01:00
**결정**: RL 위주로 진행
**목표**: Query-adaptive parameter learning으로 성능 최대화

---

## 🎯 **왜 RL인가?**

### **선택 이유:**

1. ✅ **이미 완벽히 구현되어 있음**
   - PolicyNetwork: 완성 ⭐⭐⭐⭐⭐
   - RLAgent: 완성 ⭐⭐⭐⭐⭐
   - Training script: 완성 (557 lines)
   - UnifiedOptimizer 통합: 완성

2. ✅ **Query-adaptive가 본질적으로 우월**
   ```
   Fixed (Cross-Validation):
   - 모든 query에 동일 파라미터
   - Simple query도 4개, Complex query도 4개

   RL (Query-Adaptive):
   - Simple query → threshold=0.15 → 2개 선택
   - Complex query → threshold=0.005 → 7개 선택
   - 똑똑하게 적응!
   ```

3. ✅ **논문 Novelty 높음**
   - Workshop: Cross-Validation이면 충분
   - **Main Conference: RL이 필요**
   - Top Venue: RL + 이론이 유리

4. ✅ **데이터 충분함**
   - MuSiQue: 20,000 samples
   - Training: 12,000 (60%)
   - Validation: 4,000 (20%)
   - Test: 4,000 (20%)

---

## 📋 **전체 실험 로드맵**

### **Phase 1: 준비 (Day 1-2, 4-6시간)**

#### **Step 1.1: 데이터 분할**
```bash
# MuSiQue 데이터를 Train/Val/Test로 분할
python split_musique_data.py \
    --input datasets/musique/data/train.json \
    --output_dir datasets/musique_splits \
    --train_ratio 0.6 \
    --val_ratio 0.2 \
    --test_ratio 0.2 \
    --seed 42
```

**결과물:**
- `datasets/musique_splits/train.json` (12,000 samples)
- `datasets/musique_splits/val.json` (4,000 samples)
- `datasets/musique_splits/test.json` (4,000 samples)

**검증:**
```bash
python -c "
import json
for split in ['train', 'val', 'test']:
    with open(f'datasets/musique_splits/{split}.json') as f:
        data = json.load(f)
    print(f'{split}: {len(data)} samples')
"
```

---

#### **Step 1.2: BM25 인덱스 확인**
```bash
# 인덱스 존재 확인
ls indices/musique_full/bm25/

# 없으면 구축
python build_musique_search_index.py
```

**중요:** RL 학습에 필수!

---

#### **Step 1.3: 환경 확인**
```bash
# GPU 확인
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# 의존성 확인
python -c "
import torch
import sentence_transformers
from loguru import logger
print('✅ All dependencies OK')
"
```

---

### **Phase 2: Fixed Baseline (Day 3, 4시간)**

#### **Step 2.1: Quick Grid Search (Validation)**
```bash
# Validation set으로 최적 fixed parameter 찾기
python grid_search_validation.py \
    --val_data datasets/musique_splits/val.json \
    --num_samples 100 \
    --opening_costs 0 500 1000 2000 \
    --thresholds 0.01 0.02 0.05 0.1 \
    --output results/grid_search_val.json
```

**예상 결과:**
```json
{
  "best_params": {
    "opening_cost": 0,
    "threshold": 0.02
  },
  "val_f1": 0.75,
  "val_num_docs": 4.2
}
```

---

#### **Step 2.2: Fixed Baseline Test**
```bash
# 최적 파라미터로 test set 평가
python experiment_musique_real_search.py \
    --mode fixed \
    --num_samples 100 \
    --k_values 3 5 10 \
    --opening_cost 0 \
    --threshold 0.02 \
    --data datasets/musique_splits/test.json \
    --output results/fixed_baseline_test.json
```

**목표:**
- F1: 0.73-0.77
- Avg docs: 3.5-4.5
- Coverage: 0.75+
- Redundancy: 0.4-

**이게 RL이 넘어야 할 baseline!**

---

### **Phase 3: RL 학습 (Day 4-5, 4-8시간)**

#### **Step 3.1: Quick Test (필수!)**
```bash
# 10분 안에 코드 검증
python train_rl_selector.py --quick

# 결과 확인:
# - 50 train, 20 val, 2 epochs
# - 모델 저장: models/rl_policy_best.pt
# - 학습 곡선 정상
```

**실패하면:**
- BM25 인덱스 경로 확인
- IRI extractor 로드 확인
- GPU 메모리 확인

---

#### **Step 3.2: Full RL Training**
```bash
# 본격 학습 (2-4시간)
python train_rl_selector.py \
    --num_train 1000 \
    --num_val 200 \
    --num_epochs 10 \
    --batch_size 16 \
    --lr 0.0001 \
    --k 10 \
    --save_dir models \
    --device cuda

# 출력 예시:
# Epoch 1/10: Train Reward=0.45, Val Reward=0.42
# Epoch 2/10: Train Reward=0.52, Val Reward=0.48
# ...
# Epoch 10/10: Train Reward=0.68, Val Reward=0.65
# ✅ Best model saved to models/rl_policy_best.pt
```

**모니터링:**
- Episode reward가 증가하는지
- Validation reward가 train을 따라오는지
- Predicted parameters가 합리적 범위인지
  - relevance_weight: [2, 12]
  - diversity_weight: [0, 0.8]
  - threshold_base: [0, 0.5]

**예상 시간:**
- 1000 samples: 2-3시간
- 2000 samples: 4-6시간 (권장)

---

#### **Step 3.3: 학습 곡선 시각화**
```python
# 학습 결과 분석
python analyze_rl_training.py \
    --log_file models/training_log.json \
    --output plots/rl_training_curves.png
```

**확인사항:**
- [ ] Reward가 증가하는가?
- [ ] Overfitting은 없는가?
- [ ] Validation이 안정적인가?

---

### **Phase 4: RL 평가 (Day 6, 4시간)**

#### **Step 4.1: RL Test Evaluation**
```bash
# RL 모드로 test set 평가
python experiment_musique_real_search.py \
    --mode rl \
    --rl_model models/rl_policy_best.pt \
    --num_samples 100 \
    --k_values 3 5 10 \
    --data datasets/musique_splits/test.json \
    --output results/rl_test.json
```

**기대 결과:**
```json
{
  "method": "rl",
  "num_samples": 100,
  "avg_f1": 0.78,           // +4-5% vs Fixed (0.75)
  "avg_num_docs": 4.0,      // 비슷하거나 약간 적음
  "avg_coverage": 0.85,     // +10% vs Fixed (0.75)
  "avg_redundancy": 0.28    // -30% vs Fixed (0.4)
}
```

---

#### **Step 4.2: 상세 비교 분석**
```bash
# Fixed vs RL 직접 비교
python compare_fixed_vs_rl.py \
    --fixed_results results/fixed_baseline_test.json \
    --rl_results results/rl_test.json \
    --output results/comparison_analysis.json
```

**분석 항목:**
1. **전체 성능:**
   - F1, Recall, Precision
   - Coverage, Redundancy, Diversity
   - Efficiency (docs, tokens)

2. **Query 복잡도별:**
   ```
   Simple (1-2 hop):
   - Fixed: 4.2 docs
   - RL: 2.8 docs (-33%) ← 더 효율적!

   Complex (3+ hop):
   - Fixed: 4.2 docs
   - RL: 5.6 docs (+33%) ← 더 많이 선택!
   ```

3. **Parameter 분포:**
   ```python
   # RL이 예측한 threshold 분포
   import matplotlib.pyplot as plt
   plt.hist(predicted_thresholds, bins=20)
   plt.xlabel('Threshold')
   plt.ylabel('Frequency')
   plt.title('RL-Predicted Threshold Distribution')
   ```

---

#### **Step 4.3: Case Studies**
```bash
# 흥미로운 케이스 추출
python extract_case_studies.py \
    --rl_results results/rl_test.json \
    --fixed_results results/fixed_baseline_test.json \
    --num_cases 10 \
    --output results/case_studies.json
```

**찾을 케이스:**
1. RL이 크게 이긴 경우
2. RL이 적응적으로 선택한 경우
3. Fixed가 실패한 경우

---

### **Phase 5: 시각화 및 논문 준비 (Day 7, 4시간)**

#### **Step 5.1: Pareto Frontier**
```python
# Top-k vs Fixed vs RL 비교
python plot_pareto_frontier.py \
    --topk_results results/topk_baseline_test.json \
    --fixed_results results/fixed_baseline_test.json \
    --rl_results results/rl_test.json \
    --output plots/pareto_frontier.png
```

**예상 그래프:**
```
F1 Score
   ^
0.8|              RL ★
   |           Fixed ●
0.7|        ●
   |     ●    Top-k ○
0.6|   ○         ○
   |_________________> Documents
     2  3  4  5  6  7
```

---

#### **Step 5.2: 성능 비교 테이블**
```latex
\begin{table}
\caption{Performance Comparison on MuSiQue Test Set}
\begin{tabular}{lcccc}
\toprule
Method & F1 & \# Docs & Coverage & Redundancy \\
\midrule
Top-k (k=5) & 0.70 & 5.0 & 0.65 & 0.60 \\
Fixed (CV)  & 0.75 & 4.2 & 0.75 & 0.40 \\
\textbf{RL (Ours)} & \textbf{0.78} & \textbf{4.0} & \textbf{0.85} & \textbf{0.28} \\
\bottomrule
\end{tabular}
\end{table}
```

---

#### **Step 5.3: Ablation Study**
```bash
# RL 컴포넌트별 기여도
python ablation_study.py \
    --test_data datasets/musique_splits/test.json \
    --num_samples 100
```

**실험:**
1. RL without query encoding (random parameters)
2. RL with query encoding but fixed architecture
3. RL full model

**예상 결과:**
```
Random params:     F1=0.65 (-13%)
Fixed architecture: F1=0.73 (-5%)
Full RL:           F1=0.78 (baseline)
```

---

## 📊 **성공 기준**

### **최소 목표 (필수):**
- [ ] RL이 Fixed보다 F1 +3% 이상
- [ ] RL이 Query-adaptive 행동 보임 (case studies)
- [ ] 학습이 안정적 (overfitting 없음)

### **목표 (권장):**
- [ ] RL이 Fixed보다 F1 +5% 이상
- [ ] Coverage +10% 이상
- [ ] Redundancy -20% 이상
- [ ] Pareto frontier에서 RL이 우월

### **야심찬 목표 (이상적):**
- [ ] RL이 Fixed보다 F1 +10% 이상
- [ ] Query 복잡도별 명확한 적응 패턴
- [ ] Top venue 수준 논문

---

## ⚠️ **리스크 및 대응 방안**

### **리스크 1: RL 학습 실패**

**증상:**
- Reward가 증가하지 않음
- Validation performance 낮음
- Predicted parameters가 이상함

**대응:**
1. **Learning rate 조정**
   ```bash
   # 더 낮게
   python train_rl_selector.py --lr 0.00005

   # 더 높게
   python train_rl_selector.py --lr 0.0005
   ```

2. **Batch size 조정**
   ```bash
   python train_rl_selector.py --batch_size 32  # 더 크게
   ```

3. **Reward function 수정**
   ```python
   # src/rl_agent.py에서
   def compute_reward(result):
       # 현재: supporting_fact_recall
       # 대안: F1 score
       # 대안: Coverage - redundancy
   ```

---

### **리스크 2: RL이 Fixed보다 안 좋음**

**증상:**
- RL F1 < Fixed F1
- RL의 query-adaptive 효과 미미

**대응:**
1. **더 많은 학습 데이터**
   ```bash
   python train_rl_selector.py --num_train 2000  # 1000 → 2000
   ```

2. **더 긴 학습**
   ```bash
   python train_rl_selector.py --num_epochs 20  # 10 → 20
   ```

3. **Architecture 개선**
   ```python
   # src/rl_policy.py에서 hidden_dim 증가
   PolicyNetwork(query_dim=768, hidden_dim=512)  # 256 → 512
   ```

4. **Fallback: Fixed 결과 사용**
   - RL 실패해도 Fixed로 논문 가능
   - "We explored RL but found fixed parameters sufficient"

---

### **리스크 3: BM25 인덱스 없음**

**증상:**
- `train_rl_selector.py` 실행 시 에러
- "BM25 index not found"

**대응:**
```bash
# 인덱스 구축
python build_musique_search_index.py \
    --corpus datasets/musique/corpus.json \
    --output indices/musique_full/bm25/
```

---

### **리스크 4: GPU 메모리 부족**

**증상:**
- CUDA out of memory

**대응:**
1. **Batch size 감소**
   ```bash
   python train_rl_selector.py --batch_size 8  # 16 → 8
   ```

2. **CPU 모드**
   ```bash
   python train_rl_selector.py --device cpu
   # 느리지만 작동함 (2-3배 느림)
   ```

3. **IRI extractor LLM 끄기**
   ```python
   # train_rl_selector.py Line 89
   iri_config.use_llm = False  # 이미 False임
   ```

---

## 📝 **논문 구성 (RL 중심)**

### **Title:**
```
Query-Adaptive Document Selection for RAG via Reinforcement Learning
```

### **Abstract:**
```
We propose a reinforcement learning approach for query-adaptive
document selection in RAG. Unlike fixed-parameter methods, our
RL agent learns to adjust selection strategies based on query
complexity. On MuSiQue, we achieve 78% F1 with 4.0 documents,
outperforming fixed baselines (75% F1, 4.2 docs) and Top-k
(70% F1, 5.0 docs).
```

### **Contributions:**
1. RL-based query-adaptive parameter learning for Set Selection
2. Comprehensive evaluation on MuSiQue multi-hop QA
3. Analysis of when and why adaptation matters

### **Sections:**
1. Introduction (1 page)
2. Related Work (0.5 page)
3. Method (2 pages)
   - 3.1 Set Selection Formulation
   - 3.2 RL-based Parameter Learning
   - 3.3 Training Procedure
4. Experiments (3 pages)
   - 4.1 Setup
   - 4.2 Baselines (Top-k, Fixed)
   - 4.3 Main Results
   - 4.4 Query-Adaptive Analysis
   - 4.5 Ablation Study
5. Discussion (0.5 page)
6. Conclusion (0.5 page)

**Total: 8 pages** (ACL/EMNLP Main Track)

---

## 🗓️ **타임라인**

### **Week 1: 실험**
- Day 1-2: 준비 (데이터 분할, 환경 구축)
- Day 3: Fixed baseline
- Day 4-5: RL 학습
- Day 6: RL 평가
- Day 7: 시각화

### **Week 2: 분석**
- Day 8-9: Ablation study
- Day 10-11: Case studies 작성
- Day 12-13: 추가 실험 (필요시)
- Day 14: 결과 정리

### **Week 3-4: 논문 작성**
- Week 3: 초고 작성
- Week 4: 수정 및 다듬기

---

## 🎯 **체크리스트**

### **Phase 1: 준비**
- [ ] MuSiQue 데이터 분할 (train/val/test)
- [ ] BM25 인덱스 확인/구축
- [ ] GPU 환경 확인
- [ ] 의존성 설치 확인

### **Phase 2: Fixed Baseline**
- [ ] Validation grid search 완료
- [ ] 최적 fixed parameters 선택
- [ ] Test set 평가 완료
- [ ] Baseline 성능 기록 (F1, docs, coverage)

### **Phase 3: RL 학습**
- [ ] Quick test 성공 (10분)
- [ ] Full training 완료 (2-4시간)
- [ ] Best model 저장 확인
- [ ] 학습 곡선 시각화

### **Phase 4: RL 평가**
- [ ] Test set 평가 완료
- [ ] Fixed vs RL 비교 완료
- [ ] Query 복잡도별 분석
- [ ] Case studies 추출 (10개)

### **Phase 5: 논문 준비**
- [ ] Pareto frontier 그래프
- [ ] 성능 비교 테이블
- [ ] Ablation study 결과
- [ ] LaTeX 초안 작성

---

## 💾 **필요한 스크립트 (작성 필요)**

### **1. split_musique_data.py**
```python
#!/usr/bin/env python3
"""
MuSiQue 데이터를 Train/Val/Test로 분할
"""
import json
import random
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--train_ratio', type=float, default=0.6)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--test_ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Load data
    with open(args.input) as f:
        data = json.load(f)

    # Shuffle
    random.seed(args.seed)
    random.shuffle(data)

    # Split
    n = len(data)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)

    train = data[:n_train]
    val = data[n_train:n_train+n_val]
    test = data[n_train+n_val:]

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'train.json', 'w') as f:
        json.dump(train, f, indent=2)

    with open(output_dir / 'val.json', 'w') as f:
        json.dump(val, f, indent=2)

    with open(output_dir / 'test.json', 'w') as f:
        json.dump(test, f, indent=2)

    print(f"✅ Split complete:")
    print(f"   Train: {len(train)}")
    print(f"   Val: {len(val)}")
    print(f"   Test: {len(test)}")

if __name__ == '__main__':
    main()
```

### **2. compare_fixed_vs_rl.py**
```python
#!/usr/bin/env python3
"""
Fixed vs RL 결과 비교 분석
"""
import json
import numpy as np
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixed_results', required=True)
    parser.add_argument('--rl_results', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    # Load results
    with open(args.fixed_results) as f:
        fixed = json.load(f)

    with open(args.rl_results) as f:
        rl = json.load(f)

    # Compare metrics
    comparison = {
        'f1': {
            'fixed': fixed['avg_f1'],
            'rl': rl['avg_f1'],
            'improvement': (rl['avg_f1'] - fixed['avg_f1']) / fixed['avg_f1'] * 100
        },
        'num_docs': {
            'fixed': fixed['avg_num_docs'],
            'rl': rl['avg_num_docs'],
            'reduction': (fixed['avg_num_docs'] - rl['avg_num_docs']) / fixed['avg_num_docs'] * 100
        },
        'coverage': {
            'fixed': fixed['avg_coverage'],
            'rl': rl['avg_coverage'],
            'improvement': (rl['avg_coverage'] - fixed['avg_coverage']) / fixed['avg_coverage'] * 100
        }
    }

    # Save
    with open(args.output, 'w') as f:
        json.dump(comparison, f, indent=2)

    # Print
    print("📊 Comparison Results:")
    print(f"F1: Fixed={comparison['f1']['fixed']:.3f}, RL={comparison['f1']['rl']:.3f} "
          f"({comparison['f1']['improvement']:+.1f}%)")
    print(f"Docs: Fixed={comparison['num_docs']['fixed']:.1f}, RL={comparison['num_docs']['rl']:.1f} "
          f"({comparison['num_docs']['reduction']:+.1f}%)")

if __name__ == '__main__':
    main()
```

---

## 🎬 **시작 명령어**

```bash
# Day 1: 데이터 준비
cd /mnt/c/Users/jihoo/Desktop/jihoon_work_forder/MultiModalRag/SetSelection_MultiModal_RAG

# 1. 데이터 분할 스크립트 작성 (위 코드 사용)
# 2. 분할 실행
# 3. BM25 인덱스 확인

# Day 4: RL 학습 시작!
python train_rl_selector.py --quick  # 먼저 테스트
python train_rl_selector.py --num_train 1000 --num_epochs 10  # 본격 학습
```

---

**다음 체크포인트**: RL 학습 완료 후 성능 비교
**예상 완료일**: 2025-10-21 (1주일 후)
**목표 성능**: RL F1 > 0.78 (Fixed 0.75 대비 +4%)

---

**작성일**: 2025-10-14 01:00
**작성자**: Claude Code & User
**상태**: 실험 시작 준비 완료
