# SetR Recall 개선 계획

## 문제 요약
- **SF Recall**: 0.815 → 0.715 (10% 하락)
- **Answer EM**: 0.44 → 0.36 (8% 하락)
- **핵심 문서 누락**: Top-1~5 문서 중 SF를 놓치는 경우 발생

## 근본 원인

### 1. Initial Selection Bias
- 첫 번째 문서가 coverage 중심으로만 선택됨
- Query 9: "Laurie Metcalf" (topk_rank=1)를 놓치고 "Scream 2"부터 선택

### 2. Relevance Under-weighting
```python
# 현재
relevance_weight = 0.6   # 너무 낮음
coverage_weight = 1.2    # 너무 높음
```

### 3. No Top-k Guarantee
- Top-3 문서 중 최소 1개는 보장해야 하는데 현재는 없음

## 개선 전략

### Strategy 1: Two-Stage Selection (권장)
```
Stage 1 (Warm Start):
- Top-3에서 최소 1~2개 선택
- Relevance + SF prediction 중심

Stage 2 (Coverage Optimization):
- 나머지는 coverage-driven selection
- Redundancy control
```

**예상 효과**: SF Recall +5~7%, Answer EM +3~5%

### Strategy 2: Adaptive Weight Scheduling
```
Step 0-1 (Early):
  relevance_weight = 1.2  (HIGH)
  coverage_weight = 0.8
  sf_weight = 0.8

Step 2-3 (Middle):
  relevance_weight = 0.8
  coverage_weight = 1.2  (HIGH)
  sf_weight = 0.6

Step 4+ (Late):
  relevance_weight = 0.5
  coverage_weight = 1.0
  diversity_weight = 0.8  (HIGH)
```

**예상 효과**: SF Recall +3~5%, 점진적 개선

### Strategy 3: SF Prediction Enhancement
```
개선 항목:
1. Answer entity matching (현재 미구현)
2. Title exact match boost (현재 부분 구현)
3. Question type별 전략 강화
4. Multi-entity co-occurrence
```

**예상 효과**: SF Recall +2~3%

### Strategy 4: Minimum Selection Guarantee
```python
# 현재
min_doc_ratio = 0.8  # k=5 → 4개 선택

# 개선
min_doc_ratio = 1.0  # k=5 → 5개 선택
# 또는 adaptive: 초기 성능이 좋으면 조기 종료
```

**예상 효과**: Edge case 개선

## 구현 우선순위

### Phase 1: Quick Wins (1-2일)
1. ✅ **Two-Stage Selection** (가장 효과적)
2. ✅ **Initial Relevance Boost**
3. ✅ **Min Selection = k**

### Phase 2: Refinement (2-3일)
4. Adaptive Weight Scheduling
5. SF Prediction Enhancement
6. Answer Entity Matching

### Phase 3: Advanced (3-5일)
7. Query Type 분석 고도화
8. Entity Importance Learning
9. RL-based parameter tuning

## 예상 성능 개선

```
목표:
- SF Recall: 0.715 → 0.78~0.80 (+6.5~8.5%)
- Answer EM: 0.36 → 0.40~0.42 (+4~6%)
- Token: 332.54 유지 (효율성 유지)

Phase 1 구현 후:
- SF Recall: ~0.76 (+4.5%)
- Answer EM: ~0.39 (+3%)

Phase 2 구현 후:
- SF Recall: ~0.79 (+7.5%)
- Answer EM: ~0.41 (+5%)
```

## 다음 단계

1. **Two-Stage Selection 구현** (최우선)
2. 실험 및 검증
3. 결과 분석 후 Phase 2 진행
