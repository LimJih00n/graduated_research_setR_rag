# Recall-Optimized FL Greedy 사용 가이드

## 🎯 개요

**RecallOptimizedFLGreedy**는 Two-Stage Selection 알고리즘을 사용하여 SF Recall을 개선하는 최신 document selection 방법입니다.

### 주요 개선사항
- ✅ **Two-Stage Selection**: Warm start + Coverage optimization
- ✅ **Top-k Guarantee**: Top-3 중 최소 1개 보장
- ✅ **Enhanced SF Prediction**: Answer entity matching 추가
- ✅ **Adaptive Weights**: Stage별 동적 weight 조정

## 📊 예상 성능 개선

```
현재 (ImprovedFL):
- SF Recall: 0.715
- Answer EM: 0.36
- Token: 332.54

목표 (RecallOptimizedFL):
- SF Recall: 0.76~0.80 (+6~8%)
- Answer EM: 0.40~0.42 (+4~6%)
- Token: ~340 (약간 증가)
```

## 🚀 사용 방법

### 방법 1: 자동 선택 (권장)

```python
from src.unified_optimizer import UnifiedOptimizer
from src.config import OptimizationConfig

# 1. 초기화 (자동으로 recall_optimized가 선택됨)
config = OptimizationConfig()
optimizer = UnifiedOptimizer(config, mode='fixed')

# 2. 최적화 실행
result = optimizer.optimize(
    candidates=candidates,  # 검색된 문서들
    iri=iri,                # Information Requirements
    k=5,                    # 선택할 문서 수 (3-10이면 자동으로 recall_optimized 사용)
    query=query             # 원본 쿼리
)

print(f"Selected: {len(result.selected_documents)} docs")
print(f"Method: {result.optimization_method}")  # 'fl_recall_optimized'
```

### 방법 2: 명시적 선택

```python
# 명시적으로 recall_optimized 지정
result = optimizer.optimize(
    candidates=candidates,
    iri=iri,
    k=5,
    method='fl_recall_optimized',  # 명시적 지정
    query=query
)
```

### 방법 3: 직접 사용

```python
from src.fl_greedy_recall_fix import RecallOptimizedFLGreedy
from src.config import OptimizationConfig

# 1. 직접 초기화
config = OptimizationConfig()
solver = RecallOptimizedFLGreedy(config)

# 2. Solve
selected_docs, stats = solver.solve(
    candidates,
    iri,
    k=5,
    history=None,
    query=query
)

print(f"Selected {len(selected_docs)} documents")
print(f"Stage 1: {stats['stage1_size']} docs")
print(f"Stage 2: {stats['stage2_size']} docs")
```

## 📋 실험 스크립트 수정

### experiment_hotpotqa_bge.py 수정

```python
# ===== BEFORE =====
optimizer = UnifiedOptimizer(config)
result = optimizer.optimize(candidates, iri, k=5)

# ===== AFTER (Option 1: 자동) =====
optimizer = UnifiedOptimizer(config)
result = optimizer.optimize(
    candidates, iri, k=5,
    query=row['question']  # query 추가!
)

# ===== AFTER (Option 2: 명시적) =====
optimizer = UnifiedOptimizer(config)
result = optimizer.optimize(
    candidates, iri, k=5,
    method='fl_recall_optimized',  # 명시적 지정
    query=row['question']
)
```

## 🔧 파라미터 튜닝

### Stage 1 (Warm Start) 파라미터

```python
# fl_greedy_recall_fix.py 수정

# 현재 설정 (기본값)
self.stage1_size = 1           # Top-k에서 1개 선택
self.top_k_window = 3          # Top-3 고려

self.stage1_relevance_weight = 1.5  # 높음
self.stage1_sf_weight = 1.0         # 높음
self.stage1_coverage_weight = 0.5   # 낮음

# 더 보수적인 설정 (Recall 최대화)
self.stage1_size = 2           # Top-k에서 2개 선택
self.top_k_window = 5          # Top-5 고려

# 더 공격적인 설정 (Token 절약)
self.stage1_size = 1           # 1개만 선택
self.top_k_window = 2          # Top-2만 고려
```

### Stage 2 (Coverage) 파라미터

```python
# 현재 설정 (기본값)
self.stage2_relevance_weight = 0.5   # 낮음
self.stage2_sf_weight = 0.6          # 중간
self.stage2_coverage_weight = 1.2    # 높음
```

## 📈 성능 모니터링

### 상세 로그 활성화

```python
import os
os.environ['LOGURU_LEVEL'] = 'DEBUG'

from loguru import logger
logger.add("recall_optimized.log", level="DEBUG")

# 실행하면 상세 로그 확인 가능
result = optimizer.optimize(candidates, iri, k=5, query=query)
```

### Stats 확인

```python
result = optimizer.optimize(candidates, iri, k=5, method='fl_recall_optimized', query=query)

# Stage별 정보
print(result.metadata['stage1_size'])      # Stage 1에서 선택된 수
print(result.metadata['stage2_size'])      # Stage 2에서 선택된 수
print(result.metadata['stage1_docs'])      # Stage 1 문서 ID들
print(result.metadata['stage2_docs'])      # Stage 2 문서 ID들

# SF Prediction 상세 정보
print(result.metadata.get('warm_start_scores'))     # Warm start 점수들
print(result.metadata.get('warm_start_sf'))         # SF prediction 점수들
```

## 🧪 실험 가이드

### Step 1: Baseline 실험

```bash
# 현재 방법(ImprovedFL)으로 실험
python experiment_hotpotqa_bge.py --k 5 --method fl_improved

# 결과 확인
# SF Recall: 0.715, Answer EM: 0.36
```

### Step 2: Recall-Optimized 실험

```bash
# 새로운 방법(RecallOptimizedFL)으로 실험
python experiment_hotpotqa_bge.py --k 5 --method fl_recall_optimized

# 또는 자동 선택 (k=3-10이면 자동으로 recall_optimized 사용)
python experiment_hotpotqa_bge.py --k 5
```

### Step 3: 결과 비교

```python
# compare_results.py

import json

with open('results_improved.json') as f:
    baseline = json.load(f)

with open('results_recall_optimized.json') as f:
    new = json.load(f)

print(f"SF Recall: {baseline['setr']['sf_recall']:.3f} → {new['setr']['sf_recall']:.3f}")
print(f"Answer EM: {baseline['setr']['answer_em']:.3f} → {new['setr']['answer_em']:.3f}")
print(f"Avg tokens: {baseline['setr']['avg_tokens']:.1f} → {new['setr']['avg_tokens']:.1f}")
```

## ⚠️ 주의사항

### 1. Query 파라미터 필수

```python
# ❌ 잘못된 사용 (SF prediction 약화)
result = optimizer.optimize(candidates, iri, k=5)

# ✅ 올바른 사용
result = optimizer.optimize(candidates, iri, k=5, query=row['question'])
```

### 2. k 값 범위

- **권장**: k=3~10 (Two-stage가 효과적)
- **가능**: k=1~2 (자동으로 single-stage로 fallback)
- **가능**: k>10 (stage1_size 자동 조정 고려)

### 3. IRI에 question_data 포함

```python
# question_decomposition이 있으면 bridge score 계산 향상
iri = IRI(
    entities=entities,
    attributes=attributes,
    operations=operations,
    constraints={
        'question_data': {
            'type': 'bridge',
            'question': original_question,
            'question_decomposition': [
                {'question': 'sub1', 'answer': 'ans1'},
                {'question': 'sub2', 'answer': 'ans2'}
            ]
        }
    }
)
```

## 🐛 트러블슈팅

### 문제 1: SF Recall이 개선되지 않음

**원인**: Query가 전달되지 않음
**해결**: `query=row['question']` 추가

### 문제 2: Top-1 문서가 선택되지 않음

**원인**: stage1_size=1, top_k_window=3인데 Top-1이 아닌 Top-2/3가 선택됨
**원인 분석**: SF prediction 점수가 더 높을 수 있음
**해결**: stage1_relevance_weight 증가 (1.5 → 2.0)

### 문제 3: Token이 너무 증가함

**원인**: stage1_size=2, min_doc_ratio=1.0
**해결**: stage1_size=1로 감소

## 📚 다음 단계

### Phase 2 개선 (2-3일)
1. Adaptive weight scheduling (step별 동적 조정)
2. Answer entity exact matching 강화
3. Question type별 전략 고도화

### Phase 3 고급 기능 (3-5일)
4. Entity importance learning (통계 기반)
5. RL-based parameter tuning
6. Multi-modal fusion 강화
