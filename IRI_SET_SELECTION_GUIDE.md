# IRI 기반 Set Selection - 논문 SetR 알고리즘 모사

## 📖 핵심 아이디어

**논문: "Shifting from Ranking to Set Selection for RAG"**

SetR은 **ranking이 아니라 set selection**을 수행합니다:
- ❌ **Ranking**: 개별 document의 relevance score로 순서 매기기
- ✅ **Set Selection**: Information requirements를 종합적으로 커버하는 최적 집합 선택

---

## 🎯 3단계 알고리즘 (논문 Figure 2)

```
Step 1: Information Requirement Identification (IRI)
  → "어떤 정보가 필요한가?"
  → Entities, Attributes, Operations 식별

Step 2: Requirement별 Passage 매칭
  → 각 requirement를 만족하는 passages 찾기

Step 3: Optimal Set 선택
  → Comprehensive & diverse coverage 최대화
```

### 예시: "Which Roseanne star is in Scream 2?"

**Step 1: Requirements**
```
- Entity: "Laurie Metcalf" (importance: 1.0)
- Entity: "Scream 2" (importance: 0.5)
- Entity: "Roseanne" (importance: 0.33)
- Attribute: "star" (importance: 0.8)
- Attribute: "actress" (importance: 0.8)
```

**Step 2: Matching**
```
Requirement "Laurie Metcalf":
  - doc1_laurie: title match (score=1.0)
  - doc5_actress: content match (score=0.4)

Requirement "Scream 2":
  - doc2_scream2: title match (score=1.0)
  - doc5_actress: content match (score=0.2)

Requirement "Roseanne":
  - doc3_roseanne: title match (score=1.0)
  - doc1_laurie: content match (score=0.2)
```

**Step 3: Selection**
```
Iteration 1:
  - doc5_actress covers 2 uncovered requirements (Laurie + Scream2)
  → SELECT doc5_actress

Iteration 2:
  - doc3_roseanne covers 1 uncovered requirement (Roseanne)
  → SELECT doc3_roseanne

Iteration 3:
  - All requirements covered, select by relevance
  → SELECT doc1_laurie (highest relevance)

Final Set: {doc5_actress, doc3_roseanne, doc1_laurie}
Coverage: 100% (3/3 entities, 2/2 attributes)
```

---

## 🚀 사용 방법

### 방법 1: 자동 선택 (권장)

```python
from src.unified_optimizer import UnifiedOptimizer
from src.config import OptimizationConfig

# 1. 초기화 (k=3-10이면 자동으로 fl_iri_based 사용)
config = OptimizationConfig()
optimizer = UnifiedOptimizer(config, mode='fixed')

# 2. 최적화 실행
result = optimizer.optimize(
    candidates=candidates,  # 검색된 문서들
    iri=iri,                # Information Requirements (자동 추출됨)
    k=5,                    # 선택할 문서 수
    query=query             # 원본 쿼리
)

print(f"Method: {result.optimization_method}")  # 'fl_iri_based'
print(f"Coverage: {result.metadata['coverage_ratio']:.1%}")
```

### 방법 2: 명시적 선택

```python
# 명시적으로 fl_iri_based 지정
result = optimizer.optimize(
    candidates=candidates,
    iri=iri,
    k=5,
    method='fl_iri_based',  # 명시적 지정
    query=query
)
```

### 방법 3: 직접 사용

```python
from src.fl_iri_based import IRIBasedSetSelection
from src.config import OptimizationConfig

# 1. 직접 초기화
config = OptimizationConfig()
solver = IRIBasedSetSelection(config)

# 2. Solve
selected_docs, stats = solver.solve(
    candidates,
    iri,
    k=5,
    history=None,
    query=query
)

print(f"Coverage: {stats['coverage_ratio']:.1%}")
print(f"Uncovered requirements: {stats['uncovered_count']}")
```

---

## 📋 실험 실행

### experiment_hotpotqa_bge.py

```bash
# 기본 실행 (자동으로 fl_iri_based 사용)
python experiment_hotpotqa_bge.py --num_samples 100 --k_values 5

# 명시적으로 method 지정
python experiment_hotpotqa_bge.py --num_samples 100 --k_values 5 --method fl_iri_based

# Quick 테스트 (10 샘플)
python experiment_hotpotqa_bge.py --quick --method fl_iri_based

# 여러 k 값 테스트
python experiment_hotpotqa_bge.py --num_samples 100 --k_values 3 5 7 10 --method fl_iri_based
```

### 다른 방법과 비교

```bash
# A. fl_iri_based (NEW - 논문 SetR 모사)
python experiment_hotpotqa_bge.py --num_samples 300 --k_values 5 --method fl_iri_based

# B. fl_improved (이전 coverage-driven baseline)
python experiment_hotpotqa_bge.py --num_samples 300 --k_values 5 --method fl_improved

# C. fl_recall_optimized (two-stage, 실패한 시도)
python experiment_hotpotqa_bge.py --num_samples 300 --k_values 5 --method fl_recall_optimized

# D. Pure Top-k 포함 (3-way comparison)
python experiment_hotpotqa_bge.py --num_samples 300 --k_values 5 --method fl_iri_based --pure_topk
```

---

## 🔧 파라미터 튜닝

### fl_iri_based.py 수정

```python
class IRIBasedSetSelection:
    def __init__(self, config):
        # ===== Requirement Importance =====
        self.entity_importance = 1.0      # Entities가 가장 중요
        self.attribute_importance = 0.8   # Attributes도 중요
        self.operation_importance = 0.5   # Operations는 덜 중요

        # ===== Coverage vs Relevance =====
        self.coverage_weight = 1.5        # Coverage 우선 (현재 설정)
        self.relevance_weight = 0.5       # Relevance는 보조적
        self.redundancy_penalty = 0.4     # Redundancy 페널티
```

### 튜닝 가이드

**Coverage를 더 중시:**
```python
self.coverage_weight = 2.0        # 증가
self.relevance_weight = 0.3       # 감소
self.redundancy_penalty = 0.5     # 증가

예상: Coverage 증가, 다양한 문서 선택
```

**Relevance를 더 중시:**
```python
self.coverage_weight = 1.0        # 감소
self.relevance_weight = 1.0       # 증가
self.redundancy_penalty = 0.3     # 감소

예상: Top-k에 가까워짐
```

**Balanced (권장):**
```python
self.coverage_weight = 1.5        # 기본값
self.relevance_weight = 0.5
self.redundancy_penalty = 0.4

예상: Coverage와 Relevance의 좋은 균형
```

---

## 📊 예상 성능

### 목표 (300 샘플 기준)

```
현재 문제:
- Top-k:  SF Recall 0.785 (best)
- fl_improved: SF Recall 0.715 (-7.0%)
- fl_recall_optimized: SF Recall 0.692 (-9.3%)

목표 (fl_iri_based):
- SF Recall: 0.74~0.76 (-2.5~5%)
- Answer EM: 0.39~0.41
- Coverage: 80~90% of requirements
- Avg docs: 4~5
```

### 성능 지표

**IRI-based의 강점:**
1. ✅ **True Set Selection**: Ranking이 아니라 requirements 커버
2. ✅ **Comprehensive Coverage**: 각 requirement 최소 1개 document
3. ✅ **Information-driven**: Relevance가 아니라 information need 중심
4. ✅ **논문 검증**: SetR이 실제로 성능 향상 달성

**트레이드오프:**
- Coverage 최대화 ↔ Top-k에서 약간 떨어질 수 있음
- Information requirements 품질에 의존

---

## 🔍 디버깅 및 분석

### Diagnostic 로그 활성화

```python
import os
os.environ['LOGURU_LEVEL'] = 'DEBUG'

from loguru import logger
logger.add("iri_based_selection.log", level="DEBUG")

# 실행하면 상세 로그 확인 가능
result = optimizer.optimize(
    candidates, iri, k=5,
    method='fl_iri_based',
    query=query
)
```

### Stats 확인

```python
result = optimizer.optimize(
    candidates, iri, k=5,
    method='fl_iri_based',
    query=query
)

# Requirements coverage
print(f"Requirements: {result.metadata['num_requirements']}")
print(f"Coverage: {result.metadata['coverage_ratio']:.1%}")
print(f"Uncovered: {result.metadata['uncovered_count']}")

# Selection process
for step in result.metadata['selection_steps']:
    print(f"Step {step['step']}: doc={step['doc_id']}, new_coverage={step['new_coverage']}")
```

### 로그 예시

```
Step 1: Identified 5 information requirements
  - entity: Laurie Metcalf (importance=1.00)
  - entity: Scream 2 (importance=0.50)
  - entity: Roseanne (importance=0.33)
  - attribute: star (importance=0.80)
  - attribute: actress (importance=0.80)

Step 2: Matched requirements to passages
  Average passages per requirement: 2.4

Step 3: Selected 3 documents
  Step 1: Selected doc5_actress (score=2.45, new_coverage=2) | Scream 2 characters
    Newly covered: ['Laurie Metcalf', 'Scream 2']
  Step 2: Selected doc3_roseanne (score=1.87, new_coverage=1) | Roseanne (TV series)
    Newly covered: ['Roseanne']
  Step 3: Selected doc1_laurie (score=0.95, new_coverage=0) | Laurie Metcalf
    Newly covered: []

✅ Selection complete
  Coverage: 100.0% of requirements
  Uncovered requirements: 0
```

---

## ⚠️ 주의사항

### 1. IRI 품질이 중요

**IRI-based는 IRI 품질에 의존합니다:**
- IRI extractor가 제대로 entities/attributes를 추출해야 함
- Query가 명확하지 않으면 IRI도 부정확할 수 있음

**해결책:**
```python
# IRI가 비어있으면 자동으로 top-k fallback
if not iri or (not iri.entities and not iri.attributes):
    return self._fallback_topk(candidates, k)
```

### 2. Requirement 수와 k의 관계

**Best practice:**
- Requirements가 3개 → k=3~5 권장
- Requirements가 5개 → k=5~7 권장
- Requirements가 10개 → k=7~10 권장

**이유:** 각 requirement를 최소 1개 document로 커버하려면 k ≥ #requirements

### 3. Redundancy vs Coverage

```python
# 너무 낮은 redundancy penalty
self.redundancy_penalty = 0.1  # → 중복 문서 많음

# 너무 높은 redundancy penalty
self.redundancy_penalty = 0.8  # → Coverage 부족

# 권장 (balanced)
self.redundancy_penalty = 0.4  # → 적절한 균형
```

---

## 📚 알고리즘 비교

### Ranking vs Set Selection

| 접근 방식 | 목표 | 선택 기준 | 예시 |
|-----------|------|-----------|------|
| **Ranking** (Top-k) | Individual relevance | Relevance score | Top-5 by score |
| **Coverage** (fl_improved) | IRI coverage | Coverage + redundancy | Max coverage, min redundancy |
| **Set Selection** (fl_iri_based, 논문 SetR) | Requirement coverage | Comprehensive + diverse | Cover all requirements |

### 왜 Set Selection인가?

**Multi-hop QA 예시:**
```
Q: "Which Roseanne star is in Scream 2?"

Ranking (Top-k):
  1. "Laurie Metcalf" (rel=0.95)
  2. "Scream 2" (rel=0.88)
  3. "Roseanne" (rel=0.85)
  4. "Scream 2 cast" (rel=0.70)
  5. "Scream 2 characters" (rel=0.92)  ← 5위지만 답 있음!

→ Top-3만 선택하면 정답 놓침!

Set Selection (IRI-based):
  Requirements: [Laurie Metcalf, Scream 2, Roseanne]

  Step 1: Cover "Laurie Metcalf" + "Scream 2"
    → SELECT "Scream 2 characters" (covers 2 requirements)

  Step 2: Cover "Roseanne"
    → SELECT "Roseanne" (covers 1 requirement)

  Step 3: Add best relevance
    → SELECT "Laurie Metcalf" (highest relevance)

→ 모든 requirements 커버, 정답 포함!
```

---

## 🎯 핵심 교훈

### 1. Set Selection ≠ Ranking

**Ranking:**
- Individual document의 relevance score
- Top-k 선택
- 개별 문서 최적화

**Set Selection:**
- Collective coverage of requirements
- Optimal subset 선택
- 집합 전체 최적화

### 2. Information Requirements가 핵심

**IRI는 "무엇을 찾을지"를 정의:**
- Entities: 주요 개체
- Attributes: 특성/속성
- Operations: 수행할 작업

**Set Selection은 "어떻게 커버할지"를 결정:**
- 각 requirement를 커버하는 documents
- Comprehensive + diverse 선택
- Redundancy 최소화

### 3. 논문 SetR의 검증

**논문 결과 (MultiHopRAG):**
```
RankZephyr (reranking): Accuracy 41.55%
SetR (set selection): Accuracy 47.14% (+5.59%)

Information Coverage:
RankZephyr: 19.33%
SetR: 36.49% (+17.16%)
```

**우리의 목표:**
- fl_improved (0.715) → fl_iri_based (0.74~0.76)
- Coverage-driven에서 Requirement-driven으로 전환
- 논문 알고리즘의 algorithmic 구현

---

## 📞 문제 해결

### Q1: Coverage가 너무 낮으면?

**A1:** Coverage weight 증가
```python
self.coverage_weight = 2.0  # 1.5 → 2.0
self.relevance_weight = 0.3  # 0.5 → 0.3
```

### Q2: Relevance가 너무 낮으면?

**A2:** Relevance weight 증가
```python
self.coverage_weight = 1.0  # 1.5 → 1.0
self.relevance_weight = 1.0  # 0.5 → 1.0
```

### Q3: 중복 문서가 많으면?

**A3:** Redundancy penalty 증가
```python
self.redundancy_penalty = 0.6  # 0.4 → 0.6
```

### Q4: IRI가 비어있으면?

**A4:** 자동으로 top-k fallback됨
```python
if not iri or (not iri.entities and not iri.attributes):
    logger.warning("No IRI available, falling back to top-k")
    return self._fallback_topk(candidates, k)
```

---

## 🎓 관련 파일

- **구현**: `src/fl_iri_based.py` - IRI 기반 Set Selection
- **통합**: `src/unified_optimizer.py` - Method routing
- **IRI 추출**: `src/iri_extractor_2025.py` - Information requirement 추출
- **실험**: `experiment_hotpotqa_bge.py` - HotpotQA 실험
- **문서**: `IRI_SET_SELECTION_GUIDE.md` - 이 파일

---

## 📖 논문 참조

**"Shifting from Ranking to Set Selection for Retrieval Augmented Generation"**
- LG AI Research, 2025
- https://arxiv.org/abs/2507.06838v2

**핵심 인용:**
> "We propose a set-wise passage selection approach that optimizes the quality of the passage set as a whole, rather than treating retrieval as an independent ranking task."

> "The model first analyzes the user question using Chain-of-Thought reasoning to identify its information requirements, and selects an optimal subset from the full list of retrieved passages."

---

**정리:**
IRI-based Set Selection은 논문 SetR의 핵심 알고리즘을 **알고리즘으로 모사**한 것입니다. LLM을 사용하는 대신, **Information Requirements를 명시적으로 추출**하고, **각 requirement를 커버하는 documents를 greedy하게 선택**하여 **true set selection**을 구현합니다.

이것이 진정한 "set selection"입니다! 🎯
