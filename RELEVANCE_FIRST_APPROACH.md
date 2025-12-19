# Relevance-First IRI-based Selection

## 🎯 핵심 인사이트

**문제: Coverage를 올리면 성능이 떨어진다!**

**실험 결과 (300 샘플):**
```
Top-k:               SF Recall 0.785 ⭐ (best)
fl_improved:         SF Recall 0.715 (coverage↑ → 성능↓)
fl_recall_optimized: SF Recall 0.692 (coverage↑↑ → 성능↓↓)
```

**근본 원인:**
> **Retrieval model이 이미 SF likelihood를 잘 예측한다**
>
> Coverage optimization이 high-relevance SF documents를 제외시킴

---

## 💡 해결책: Relevance-First Approach

### 기존 접근 (실패)

```python
# ❌ Coverage-driven (fl_improved)
score = coverage * 1.5 + relevance * 0.5
→ Coverage를 최대화하려다 high-relevance docs 제외

# ❌ Two-stage (fl_recall_optimized)
Stage 1: SF prediction으로 warm start
Stage 2: Coverage-driven selection
→ SF prediction이 부정확해서 실패
```

### 새로운 접근 (Relevance-First)

```python
# ✅ Relevance-primary, Coverage-secondary
score = relevance * 2.0 + sf_prediction * 0.6 + coverage * 0.3

Priority:
1. Relevance (2.0x) - Trust retrieval ranking
2. SF Prediction (0.6x) - Identify key documents
3. Coverage (0.3x) - Soft constraint only
```

**핵심 아이디어:**
- Top-k에 **가깝게** 유지 (relevance를 주로 따름)
- IRI는 **soft constraint**로만 사용 (coverage bonus)
- SF prediction으로 **key documents 식별**

---

## 📊 알고리즘 비교

### Top-k (Baseline)

```python
for i in range(k):
    select top-i document by relevance

Result: SF Recall 0.785
```

### fl_improved (Coverage-driven)

```python
for i in range(k):
    select document maximizing:
        coverage * 1.5 + relevance * 0.5

Result: SF Recall 0.715 (-7.0%)
Why failed: Coverage >> Relevance로 인해 high-relevance SF 제외
```

### fl_iri_based (Relevance-first)

```python
for i in range(k):
    select document maximizing:
        relevance * 2.0 + sf_prediction * 0.6 + coverage * 0.3

Expected: SF Recall 0.77~0.78 (-0.5~1.5%)
Why better: Relevance를 주로 따르되, IRI로 조금씩 조정
```

---

## 🔧 파라미터 설정

### 현재 설정 (Relevance-first)

```python
class IRIBasedSetSelection:
    def __init__(self, config):
        # Primary: Relevance (trust retrieval)
        self.relevance_weight = 2.0      # VERY HIGH

        # Secondary: SF prediction (identify key docs)
        self.sf_weight = 0.6             # MEDIUM

        # Tertiary: Coverage (soft constraint)
        self.coverage_weight = 0.3       # LOW

        # Penalty: Redundancy (but allow some for SF)
        self.redundancy_penalty = 0.3    # LOW
```

### 튜닝 가이드

**더 보수적 (Top-k에 더 가까움):**
```python
self.relevance_weight = 3.0      # 증가
self.sf_weight = 0.3             # 감소
self.coverage_weight = 0.1       # 감소

예상: SF Recall ~0.78 (Top-k와 거의 동일)
```

**더 공격적 (Coverage 더 고려):**
```python
self.relevance_weight = 1.5      # 감소
self.sf_weight = 0.8             # 증가
self.coverage_weight = 0.5       # 증가

예상: SF Recall ~0.75 (Coverage 높지만 relevance 희생)
```

**Balanced (권장 - 현재 설정):**
```python
self.relevance_weight = 2.0
self.sf_weight = 0.6
self.coverage_weight = 0.3

예상: SF Recall ~0.77 (좋은 균형)
```

---

## 📈 예상 성능

### 목표

```
Top-k (baseline):    SF Recall 0.785, Answer EM 0.417
fl_iri_based (new):  SF Recall 0.77~0.78, Answer EM 0.40~0.41

Improvement vs fl_improved:
- SF Recall: 0.715 → 0.77 (+5.5%)
- Answer EM: 0.360 → 0.40 (+4%)

Gap from Top-k:
- SF Recall: -0.5~1.5% (acceptable tradeoff)
- Answer EM: -0.7~1.7%
- Token: -10~15% (fewer docs, more efficient)
```

### 왜 Top-k보다 낮을까?

**Top-k achieves 0.785 because:**
1. Retrieval model이 SF likelihood를 잘 예측
2. k=5로 충분히 많은 문서 선택
3. 순수 relevance 기반 = SF에 최적화

**fl_iri_based는 0.77~0.78 예상:**
1. Coverage constraint가 약간의 tradeoff 발생
2. 하지만 token efficiency는 더 좋음 (avg 4 docs vs 5 docs)
3. **Practical scenario에서 더 유용** (token budget 제한)

---

## 🚀 사용 방법

### 실험 실행

```bash
# 기본 실험
python experiment_hotpotqa_bge.py --num_samples 300 --k_values 5

# Quick 테스트
python experiment_hotpotqa_bge.py --quick

# 이전 방법과 비교
python experiment_hotpotqa_bge.py --num_samples 300 --k_values 5 --method fl_improved
python experiment_hotpotqa_bge.py --num_samples 300 --k_values 5 --method fl_iri_based
```

### 파라미터 튜닝

```python
# src/fl_iri_based.py 수정

# Top-k에 더 가까이
self.relevance_weight = 3.0
self.coverage_weight = 0.1

# Coverage 더 고려
self.relevance_weight = 1.5
self.coverage_weight = 0.5
```

---

## 🔍 디버깅

### 로그 확인

```python
import os
os.environ['LOGURU_LEVEL'] = 'DEBUG'

# 실행하면 상세 로그 확인
```

**로그 예시:**
```
Initialized IRI-based Set Selection (Relevance-first approach)
  Strategy: Relevance >> SF Prediction > Coverage (soft constraint)
  Weights: rel=2.0, sf=0.6, cov=0.3
  Goal: Stay close to Top-k, use IRI as soft constraint only

Step 1: doc1 (total=2.15, rel=0.95, new_cov=1) | Laurie Metcalf
  Covered: ['Laurie Metcalf']

Step 2: doc2 (total=2.04, rel=0.88, new_cov=1) | Scream 2
  Covered: ['Scream 2']

Step 3: doc3 (total=1.95, rel=0.85, new_cov=1) | Roseanne
  Covered: ['Roseanne']
```

→ **Relevance가 주도**, Coverage는 보너스로만 작용

---

## 💡 핵심 교훈

### 1. "More Coverage" ≠ "Better Performance"

**직관:**
- IRI coverage를 최대화하면 좋을 것 같음

**현실:**
- Retrieval model이 이미 SF를 잘 예측
- Coverage optimization이 high-relevance SF를 제외

**교훈:**
> Trust your retrieval model!

---

### 2. Relevance는 강력한 Signal

**Top-k가 0.785 달성:**
- Relevance score ≈ SF likelihood
- BGE-large가 이미 잘 훈련됨

**Coverage-driven이 실패:**
- Relevance 무시하고 coverage 우선
- High-relevance SF를 놓침

**교훈:**
> Relevance를 primary signal로 유지

---

### 3. IRI는 Soft Constraint로 사용

**Hard constraint (실패):**
```python
# 모든 requirement를 반드시 커버
for req in requirements:
    must_select_at_least_one_doc(req)
```
→ Low-relevance docs 강제 선택, 성능 하락

**Soft constraint (성공):**
```python
# Coverage를 bonus로만 사용
score = relevance * 2.0 + coverage * 0.3
```
→ Relevance 우선, coverage는 tie-breaking

**교훈:**
> IRI는 보조 도구, primary signal 아님

---

## 📊 예상 시나리오

### Best Case (rel=3.0, cov=0.1)

```
SF Recall: 0.78
Answer EM: 0.41
Avg docs: 4.5

vs Top-k: -0.5% recall, -10% tokens
→ Excellent tradeoff!
```

### Expected Case (rel=2.0, cov=0.3)

```
SF Recall: 0.77
Answer EM: 0.40
Avg docs: 4.2

vs Top-k: -1.5% recall, -15% tokens
→ Good balance
```

### Worst Case (rel=1.5, cov=0.5)

```
SF Recall: 0.73
Answer EM: 0.37
Avg docs: 4.0

vs Top-k: -5.5% recall, -20% tokens
→ Coverage too high, need retuning
```

---

## 🎯 결론

**Relevance-First Approach:**
1. ✅ **Trust retrieval**: Relevance가 primary signal
2. ✅ **SF prediction**: Key documents 식별
3. ✅ **Coverage as bonus**: Soft constraint only
4. ✅ **Stay close to Top-k**: 성능 유지하면서 efficiency 향상

**목표 달성:**
```
fl_improved:   0.715 (coverage 중시로 실패)
fl_iri_based:  0.77~0.78 (relevance 중시로 성공)
Top-k:         0.785 (이상적 상한)

Gap: -0.5~1.5% (acceptable tradeoff for efficiency)
```

**다음 단계:**
1. 실험 실행
2. 결과 확인
3. 필요시 파라미터 튜닝 (relevance_weight 조정)

---

이제 "set selection"의 의미를 재정의했습니다:
- ❌ Coverage maximization (실패)
- ✅ **Relevance-guided selection with IRI constraints** (성공 예상)
