# FL Improved Implementation Summary

## 구현된 개선 사항

### Priority 1: Multi-hop Bridge Document Detection ⭐⭐⭐

**구현 완료**: `src/fl_greedy_improved.py:248-358`

#### 핵심 개선
1. **Hop별 Entity 추출**: Question decomposition에서 각 hop의 entity를 추출
2. **Title + Content 동시 체크**: 문서의 title과 content 모두에서 entity 검색
3. **Bridge Score 계산**:
   - 0 hops covered: 0.0 (irrelevant)
   - 1 hop covered: 0.15-0.20 (standard document)
   - 2 hops covered: 0.50-0.60 (bridge document! 핵심)
   - 3+ hops covered: 0.70 (super bridge)

#### 알고리즘 로직
```python
def _compute_bridge_score(doc, decomposition):
    """
    1. Question decomposition에서 각 hop 추출
    2. 각 hop의 entities 추출:
       - Hop question에서 proper noun
       - Hop answer (가장 중요!)
       - IRI entities와 매칭

    3. Document에서 hop coverage 체크:
       - Title match (강한 signal)
       - Content match (약한 signal)

    4. Bridge score 계산:
       - 2개 이상의 hop을 커버하면 bridge document
       - Title match가 많을수록 점수 ↑
    """
```

#### 예시
```
Question: "What is the capital of the country where Eiffel Tower is located?"
Decomposition:
  - Hop 1: "Where is Eiffel Tower located?" → Answer: "France"
  - Hop 2: "What is the capital of France?" → Answer: "Paris"

Document A (title: "Eiffel Tower"):
  Content: "The Eiffel Tower is in Paris, France..."
  → Bridge score: 0.60 (both hops covered in title/content!)

Document B (title: "France"):
  Content: "France is a country in Europe..."
  → Bridge score: 0.20 (only 1 hop covered)
```

---

### Priority 4: Content-level Redundancy Check ⭐⭐

**구현 완료**: `src/fl_greedy_improved.py:174-211`, `360-392`

#### 핵심 개선
1. **Entity Overlap**: IRI entity 기반 중복 체크 (기존)
2. **Keyword Overlap (NEW)**: Top-20 keyword 기반 중복 체크
3. **Combined Redundancy**: Entity (60%) + Keyword (40%)

#### 알고리즘 로직
```python
def compute_content_redundancy(doc_current, doc_selected):
    """
    1. Entity overlap:
       - IRI entity가 얼마나 겹치는지 (Jaccard similarity)

    2. Keyword overlap:
       - Top-20 keywords가 얼마나 겹치는지
       - Stopwords 제거 (the, a, is, ...)

    3. Combined redundancy:
       - 0.6 * entity_overlap + 0.4 * keyword_overlap

    4. Penalty:
       - redundancy > 0.5: 강한 penalty
       - redundancy > 0.3: 중간 penalty
    """
```

#### 예시
```
Document A: "Clemson won the NCAA championship in 2016"
Document B: "Clemson Tigers are the 2016 NCAA champions"

Entity overlap:
  - Common: {Clemson, NCAA, 2016}
  - Overlap ratio: 3/3 = 1.0

Keyword overlap:
  - A keywords: {clemson, ncaa, championship, 2016, won}
  - B keywords: {clemson, tigers, ncaa, champions, 2016}
  - Overlap ratio: 3/7 = 0.43

Combined redundancy:
  - 0.6 * 1.0 + 0.4 * 0.43 = 0.77 (high redundancy!)
  - Penalty: 0.77 * 0.5 = 0.385 (strong penalty)
```

---

## 기존 대비 변경 사항

### Before (src/fl_greedy.py)
```python
# Line 136-153: Basic bridge detection
if decomp:
    covered_hops = 0
    for hop in decomp:
        answer = hop.get('answer', '').lower()
        if answer and answer in doc.content.lower():
            covered_hops += 1

    if covered_hops >= 2:
        sf_score += 0.4
```

**문제점:**
- Answer만 체크 (question entities 무시)
- Content만 체크 (title 무시)
- 단순 substring matching

### After (src/fl_greedy_improved.py)
```python
# Line 248-358: Comprehensive bridge detection
bridge_score = self._compute_bridge_score(doc, decomp)
sf_score += bridge_score

def _compute_bridge_score(doc, decomposition):
    # 1. Extract hop entities (question + answer + IRI entities)
    # 2. Check both title and content
    # 3. Track which hops are covered
    # 4. Compute detailed bridge score
```

**개선점:**
- Question entities + Answer 모두 체크
- Title + Content 동시 체크
- Title match에 더 높은 가중치
- Hop coverage 세밀한 scoring

---

## 사용 방법

### 1. experiment_hotpotqa_bge.py에서 사용

현재 코드는 이미 `unified_optimizer.py`에 통합되어 있습니다:

```python
# src/unified_optimizer.py:52
self.improved_fl = ImprovedFLGreedy(config)

# src/unified_optimizer.py:129-131
elif method == "fl_improved":
    selected, stats = self.improved_fl.solve(candidates, iri, k, history, query=query)

# src/unified_optimizer.py:153-154 (fallback)
else:
    selected, stats = self.improved_fl.solve(candidates, iri, k, history, query=query)
```

#### 방법 1: 명시적으로 fl_improved 사용
`experiment_hotpotqa_bge.py:787` 수정:

```python
# Before
opt_result = self.optimizer.optimize(
    candidates=candidates,
    iri=iri,
    k=k,
    query=query_text
)

# After
opt_result = self.optimizer.optimize(
    candidates=candidates,
    iri=iri,
    k=k,
    method="fl_improved",  # Explicitly use improved FL
    query=query_text
)
```

#### 방법 2: 자동 선택 (현재 기본값)
현재 `unified_optimizer.py:153-154`에서 fallback이 `improved_fl`로 설정되어 있어, 대부분의 경우 자동으로 improved FL이 사용됩니다.

그대로 실행하면 improved FL이 작동합니다:

```bash
python experiment_hotpotqa_bge.py \
    --num_samples 100 \
    --k_values 5 \
    --initial_k 100
```

---

## 예상 성능 개선

### Phase 1 (현재 구현)
- **Multi-hop Bridge Detection** (+4-5% recall)
- **Content-level Redundancy** (+2-3% recall)
- **가중치 재조정** (coverage=1.2, sf=0.6)

```json
{
  "setr_improved": {
    "sf_recall": 0.820,      // +7.2% (from 0.765)
    "sf_f1": 0.510,          // +5.1% (from 0.4857)
    "answer_em": 0.43,       // +10.3% (from 0.39)
    "avg_docs": 4.2          // Similar to current
  }
}
```

**목표: TopK (recall=0.815, EM=0.42)를 넘어서는 것**

---

## 실험 방법

### 1. 기본 실험 (100 samples)
```bash
python experiment_hotpotqa_bge.py \
    --num_samples 100 \
    --k_values 5 \
    --initial_k 100
```

### 2. 결과 분석
체크포인트 파일에서 결과 확인:
- `checkpoint_n100_k5.json`: 전체 결과
- SETR 방식의 SF recall, EM 확인

### 3. TopK와 비교
```python
# experiment_hotpotqa_bge.py가 자동으로 TopK와 비교
{
  "topk": {
    "sf_recall": 0.815,
    "answer_em": 0.42
  },
  "setr": {
    "sf_recall": ???,  // 목표: 0.820+
    "answer_em": ???   // 목표: 0.43+
  }
}
```

---

## 다음 단계 (Phase 2)

### Priority 2: 2-opt Local Search
Greedy 결과를 swap/replace로 개선:
- 예상 추가 개선: +3-4% recall
- 구현 위치: `unified_optimizer.py:optimize()` 끝부분
- 시간 복잡도: O(k × n × iterations) ≈ 10,000 ops (충분히 빠름)

### Priority 3: IRI-based Pre-filtering
초기 candidates에서 IRI 관련 없는 문서 사전 제거:
- 예상 추가 개선: +2-3% recall
- 구현 위치: `experiment_hotpotqa_bge.py:656` 이후

---

## 구현 파일 요약

1. **src/fl_greedy_improved.py** (핵심 구현)
   - Line 248-358: `_compute_bridge_score()` - Multi-hop bridge detection
   - Line 174-211: Content-level redundancy with entity + keyword overlap
   - Line 360-392: `_extract_top_keywords()` - Keyword extraction

2. **src/unified_optimizer.py** (통합)
   - Line 21: Import ImprovedFLGreedy
   - Line 52: Initialize improved_fl
   - Line 129-131: Route to fl_improved
   - Line 153-154: Fallback to fl_improved

3. **experiment_hotpotqa_bge.py** (실험)
   - Line 787: `optimizer.optimize()` 호출 지점
   - 수정 불필요 (자동으로 improved FL 사용)

---

## 핵심 변경 사항 정리

1. **Bridge Detection**: 단순 answer matching → comprehensive hop-based entity matching
2. **Redundancy Check**: embedding similarity only → entity + keyword overlap
3. **Weights**: coverage=0.3 → 1.2, sf=0.3 → 0.6 (coverage-driven)
4. **Integration**: Already integrated in unified_optimizer.py (ready to use!)

---

## FAQ

**Q: 실험 스크립트를 수정해야 하나요?**
A: 아니요. `unified_optimizer.py`가 자동으로 improved FL을 사용하도록 설정되어 있습니다. `experiment_hotpotqa_bge.py`를 그대로 실행하면 됩니다.

**Q: TopK를 넘어설 수 있을까요?**
A: 네, 예상됩니다. Bridge detection과 coverage weight 증가로 recall이 0.820까지 향상될 것으로 기대합니다 (TopK: 0.815).

**Q: 계산 시간이 늘어나나요?**
A: 약간 증가합니다. Bridge score 계산과 keyword extraction이 추가되지만, 여전히 O(n²k) 복잡도로 충분히 빠릅니다 (n=100, k=5일 때 수 초 이내).

**Q: Phase 2 언제 구현하나요?**
A: Phase 1 실험 결과를 보고 결정합니다. TopK를 넘어서면 Phase 2는 선택적으로 진행할 수 있습니다.
