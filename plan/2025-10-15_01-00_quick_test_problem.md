# Quick Test 문제 발견: FL Greedy 선택 오류

**날짜**: 2025-10-15
**시간**: 01:00
**상태**: ❌ **심각한 문제 - Set Selection 실패**

---

## 🚨 문제 요약

Quick Test (10 samples) 완료했으나 **FL Greedy Set Selection이 제대로 작동하지 않음**:

```
K=5:
  Top-k:         5개 문서, Recall 35%
  Set Selection: 1개 문서, Recall 0%  ← 문제!

K=10:
  Top-k:         10개 문서, Recall 50%
  Set Selection: 1개 문서, Recall 0%  ← 문제!
```

**기대한 결과**:
- Set Selection이 3-5개 문서 선택 (k=5)
- Set Selection이 7-9개 문서 선택 (k=10)
- Recall 유지 또는 향상

**실제 결과**:
- Set Selection이 **1개 문서만 선택**
- Recall이 **0%로 폭락**
- 선택된 문서가 **완전히 관계없는 문서** ("Sabicu wood")

---

## 📊 상세 결과

### K=5 결과:
```
Supporting Fact Recall:
  Top-k:         35.0%
  Set Selection: 0.0% (-100.0%) ← 폭락!

Document Count:
  Top-k:         5.0
  Set Selection: 1.0 ← k=5인데 1개만!

Token Usage:
  Top-k:         325
  Set Selection: 174 (-46.6%)

Answer F1:
  Top-k:         0.011
  Set Selection: 0.000 ← 답변 생성 불가
```

### K=10 결과:
```
Supporting Fact Recall:
  Top-k:         50.0%
  Set Selection: 0.0% (-100.0%) ← 폭락!

Document Count:
  Top-k:         10.0
  Set Selection: 1.0 ← k=10인데 1개만!

Token Usage:
  Top-k:         702
  Set Selection: 174 (-75.3%)

Answer F1:
  Top-k:         0.000
  Set Selection: 0.000 ← 답변 생성 불가
```

---

## 🔍 샘플 분석

### 예시: Query 1 (k=5)
```
Query: "Were Scott Derrickson and Ed Wood of the same nationality?"
Gold docs: ['Scott Derrickson', 'Ed Wood']

Top-k (5 docs):
  - Selected: ['Ed Wood (film)', 'Ed Wood', 'Nationality',
               'Venezuelan nationality law', 'Conrad Brooks']
  - Gold found: 'Ed Wood' (1/2)
  - Recall: 50%

Set Selection (1 doc):
  - Selected: ['Sabicu wood']  ← 완전히 관계없는 문서!
  - Gold found: None (0/2)
  - Recall: 0%

IRI Entities: ['Scott Derrickson', 'Ed Wood', 'nationality']  ← 제대로 추출됨
```

---

## 🔍 FL Greedy 로그 분석

로그를 보면 FL Greedy가 실행되었지만 **positive gain을 찾지 못함**:

```
[FL Greedy Lazy Evaluation]
Skipped Ed Wood: gain=0.023, evaluated 1/100
Skipped Ed Wood (film): gain=0.022, evaluated 2/100
Skipped Nationality: gain=0.022, evaluated 3/100
...
Skipped Scott Derrickson: gain=0.011, evaluated 14/100
...
[After 98 evaluations]
No positive gains found, selecting best available: Sabicu wood, gain=0.006
```

**관찰**:
1. "Ed Wood" (gold doc): gain=0.023 → **Skipped!**
2. "Scott Derrickson" (gold doc): gain=0.011 → **Skipped!**
3. 모든 문서를 skip한 후 마지막에 "Sabicu wood" 선택 (gain=0.006)

**문제**: FL Greedy가 positive gain threshold를 너무 높게 설정했거나, 첫 문서 선택 후 추가 문서를 선택하지 않음

---

## 💡 가능한 원인

### 1. k 값 전달 문제
```python
# experiment_hotpotqa_complete.py
opt_result = self.optimizer.optimize(
    candidates=candidates,
    iri=iri,
    k=k,  # k=5 또는 k=10
    method="fl_greedy",
    query=query_text
)
```

**확인 필요**: `k`가 FL Greedy에 제대로 전달되었는가?

### 2. Objective Function Weights
```python
opt_config.objective_weights = {
    'coverage': 0.4,   # IRI coverage
    'redundancy': 0.2,  # 중복 최소화
    'history': 0.1,
    'modality': 0.05,
    'cost': 0.25       # Token 효율성
}
```

**문제 가능성**:
- `cost` weight (0.25)가 너무 높아서 1개 문서만 선택?
- `coverage` weight (0.4)가 제대로 작동하지 않음?

### 3. FL Greedy Lazy Evaluation 로직
```python
# fl_greedy.py
def _fl_greedy_lazy(...):
    # Gain threshold가 너무 높게 설정?
    # First document 선택 후 추가 문서를 선택하지 않음?
```

### 4. IRI Coverage 계산 문제
- IRI entities: ['Scott Derrickson', 'Ed Wood', 'nationality']
- Coverage가 제대로 계산되지 않아서 관련 문서의 gain이 낮게 나옴?

---

## 🔧 해결 방안

### Option 1: Objective Weights 조정
```python
opt_config.objective_weights = {
    'coverage': 0.6,   # ↑ IRI coverage 비중 증가
    'redundancy': 0.1,  # ↓ 중복 최소화 비중 감소
    'history': 0.05,
    'modality': 0.05,
    'cost': 0.2       # ↓ Token 효율성 비중 감소
}
```

### Option 2: FL Greedy 파라미터 조정
- Lazy evaluation threshold 낮추기
- 최소 선택 문서 수 강제 (min_k)

### Option 3: 다른 Selection 방법 시도
- `method="fl_greedy_rigorous"` 시도
- `method="top_k"` baseline만 사용

### Option 4: IRI Coverage 개선
- IRI entities에서 더 많은 키워드 추출
- Coverage 계산 방식 개선

---

## 📊 Top-k Baseline 성능

Set Selection이 망가졌지만 Top-k baseline 결과:

```
K=5:  Recall 35%, Tokens 325
K=10: Recall 50%, Tokens 702
```

**분석**:
- Top-k도 예상보다 낮은 recall (35-50%)
- Phase 1에서는 90% recall이었는데?

**원인 추정**:
1. Phase 1은 단일 하이브리드 검색만 테스트 (recall 계산만)
2. 지금은 답변 생성까지 포함된 full pipeline
3. 10 samples 평균이라 variance가 클 수 있음

---

## ⚠️ 리스크 평가

### Critical Risk: Set Selection이 작동하지 않음
**영향**:
- 논문 기여도 상실
- Set Selection의 효과를 입증할 수 없음
- Token reduction만으로는 부족 (recall 0%면 무의미)

**대응**:
1. **즉시 수정 필요**: FL Greedy 디버깅
2. **대안 준비**: Top-k baseline만으로 논문 작성?
3. **다른 방법 시도**: Rigorous FL Greedy, MMR 등

---

## 🎯 다음 단계 (우선순위)

### 1. ✅ 문제 기록 완료
- [x] Quick test 결과 분석
- [x] 문제 원인 추정
- [x] 해결 방안 나열

### 2. 🔄 FL Greedy 디버깅 (지금 해야 함!)
- [ ] k 값 전달 확인
- [ ] Objective weights 조정 실험
- [ ] FL Greedy 로직 검토
- [ ] IRI coverage 계산 확인

### 3. ⏳ 수정 후 재테스트
- [ ] Quick test 재실행 (10 samples)
- [ ] 결과 확인 (Recall > 30%, 선택 문서 수 > 3)

### 4. ⏳ Medium experiment (조건: 수정 성공 후)
- [ ] 100 samples 실험
- [ ] 논문 작성

---

## 📝 교훈

### 1. 항상 결과를 즉시 검증하라
- 실험이 완료되었다고 끝이 아님
- 결과가 말이 되는지 확인 필수

### 2. Baseline과 비교하라
- Set Selection이 Top-k보다 나빠서는 안됨
- Recall 유지가 최소 조건

### 3. 로그를 자세히 보라
- "No positive gains found" → 명백한 문제
- FL Greedy가 gold docs를 skip → weights 문제

### 4. Edge case를 테스트하라
- k=1일 때 어떻게 되는가?
- k가 너무 작거나 클 때?

---

## 🔍 추가 분석 필요

### Top-k Recall이 낮은 이유
- Phase 1: 90% recall (단일 쿼리 테스트)
- Phase 2: 35-50% recall (10 samples 평균)

**확인 필요**:
1. 10 samples가 특별히 어려운 질문들인가?
2. Multi-stage retrieval이 제대로 작동했는가?
3. Gold doc 매핑이 정확한가?

### Answer F1이 0.000인 이유
```
Answer F1:
  Top-k:         0.011 (k=5), 0.000 (k=10)
  Set Selection: 0.000
```

**문제**: 답변 품질이 극도로 낮음
**원인 추정**:
- GPT-5-nano 모델 문제?
- 프롬프트 문제?
- Gold answer 형식 문제?

---

## 📊 현재 상태 요약

```
✅ Phase 1: Multi-stage retrieval 검증 (90% recall)
✅ Phase 2: 전체 스크립트 작성
✅ Phase 2: Quick test 실행
❌ Phase 2: Set Selection 실패 (0% recall, 1 doc only)
⏸️  Phase 3: Medium experiment (대기 중)
```

**병목**: FL Greedy Set Selection이 작동하지 않음

**우선순위**:
1. FL Greedy 디버깅 및 수정
2. Quick test 재실행
3. Medium experiment 진행

---

**작성 시각**: 2025-10-15 01:00
**다음 작업**: FL Greedy 디버깅 시작
**예상 소요 시간**: 1-2시간
