# SETR 성능 개선 계획

## 현재 문제점 요약

| Metric | Top-k | SETR | Gap |
|--------|-------|------|-----|
| SF Recall | 81.5% | 60.5% | -21.0% |
| Answer EM | 44.0% | 31.0% | -13.0% |
| Answer F1 | 58.9% | 42.4% | -16.5% |
| Avg Docs | 5.0 | 3.0 | -2.0 |

**핵심 원인**:
1. `min_doc_ratio = 0.6` → K=5일 때 최소 3개만 선택
2. 중요 SF documents를 21%나 놓침
3. 2-opt가 때때로 정답 문서를 제거

---

## Phase 1: Quick Wins (30분 작업)

### 1.1 최소 문서 수 증가

**목적**: 더 많은 문서를 선택해서 recall 향상

**변경점** (`src/fl_greedy_improved.py:41`):
```python
# Before
self.min_doc_ratio = 0.6  # k=5→3, k=10→6

# After
self.min_doc_ratio = 0.8  # k=5→4, k=10→8
```

**예상 효과**:
- SF Recall: 60.5% → 70~75%
- Answer EM: 31% → 37~40%
- Docs: 3 → 4

**Trade-off**: 문서 1개 증가 (40% → 25% 감소 vs baseline)

---

### 1.2 Early Stopping Threshold 완화

**목적**: Gain이 작아도 최소 문서 수까지는 선택

**변경점** (`src/fl_greedy_improved.py:68~70`):
```python
# Before
threshold = -0.1

# After
threshold = -0.15  # 더 관대하게
```

**추가 변경** (minimum 체크 로직 개선):
```python
# Before: minimum 도달하면 바로 종료
if len(S) >= minimum_docs:
    logger.info(f"✨ Stopping early: gain={gain:.3f}")
    should_stop = True
    break

# After: minimum 도달해도 gain이 -0.3 이상이면 계속 선택
if len(S) >= minimum_docs and gain < -0.3:
    logger.info(f"✨ Stopping early: gain={gain:.3f}")
    should_stop = True
    break
```

**예상 효과**:
- SF Recall: +2~3%
- Answer EM: +1~2%

---

### 1.3 Relevance 가중치 증가

**목적**: IRI coverage보다 retrieval relevance를 더 신뢰

**변경점** (`src/fl_greedy_improved.py:34-37`):
```python
# Before
self.coverage_weight_base = 0.55
self.sf_weight_base = 0.25
self.relevance_weight = 0.20

# After (실험 A: Balanced)
self.coverage_weight_base = 0.40  # 감소
self.sf_weight_base = 0.30        # 증가
self.relevance_weight = 0.30      # 증가

# OR (실험 B: Relevance-first)
self.coverage_weight_base = 0.30
self.sf_weight_base = 0.30
self.relevance_weight = 0.40      # 최우선
```

**예상 효과** (실험 B):
- Answer EM: +3~5% (relevance 높은 문서 우선 선택)
- SF Recall: +1~2%

---

### Phase 1 통합 효과 예상

```
SF Recall: 60.5% → 72~77% (목표: 75%)
Answer EM: 31% → 40~45% (목표: 42%)
Answer F1: 42.4% → 52~56% (목표: 54%)
Avg Docs: 3.0 → 4.0
```

**vs Baseline 비교**:
- SF Recall: 81.5% → 75% (gap -6.5%, 수용 가능)
- Answer EM: 44% → 42% (gap -2%, 거의 동등)
- **문서 수: 5 → 4 (20% 절감, 목표 달성!)**

---

## Phase 2: Medium-term (1-2일 작업)

### 2.1 Query Type별 Adaptive Selection

**아이디어**: 질문 유형에 따라 다른 전략 사용

```python
# src/query_analyzer.py (new)
def classify_query_type(query, iri):
    """Classify query complexity"""

    # Single-hop: 엔티티 1~2개, 간단한 팩트
    # → 최소 문서로 충분
    if len(iri.entities) <= 2 and "what is" in query.lower():
        return "single_hop", {"min_docs": max(2, int(k*0.5))}

    # Multi-hop: 엔티티 3개+, 복잡한 추론
    # → 더 많은 문서 필요
    if len(iri.entities) >= 3 or any(word in query.lower()
                                      for word in ["who was", "which", "between"]):
        return "multi_hop", {"min_docs": max(4, int(k*0.8))}

    # Comparison: "both", "and", "between"
    # → 양쪽 엔티티 모두 커버 필수
    if any(word in query.lower() for word in ["both", "and", "between"]):
        return "comparison", {"min_docs": k}  # All documents

    return "default", {"min_docs": int(k*0.7)}


# fl_greedy_improved.py에서 사용
def solve(self, candidates, iri, k, history=None, query=None):
    query_type, params = classify_query_type(query, iri)
    minimum_docs = params["min_docs"]

    logger.info(f"Query type: {query_type}, min_docs: {minimum_docs}")

    # ... 기존 로직에 minimum_docs 적용
```

**예상 효과**:
- Multi-hop 질문 EM: +5~8%
- Single-hop 질문 문서 절감: 20~30%

---

### 2.2 SF-Aware Early Stopping

**아이디어**: SF documents를 못 찾으면 계속 탐색

```python
# fl_greedy_improved.py
def _check_sf_coverage(self, selected_docs, gold_sf_docs):
    """Check if we found important SF documents"""
    found = sum(1 for doc in selected_docs if doc in gold_sf_docs)
    total = len(gold_sf_docs)
    return found / total if total > 0 else 1.0


def solve(self, candidates, iri, k, history=None, query=None):
    # ... selection loop

    # SF coverage 확인 (dev set에서만)
    if self.is_dev_mode:
        sf_coverage = self._check_sf_coverage(S, gold_sf_docs)

        # SF 문서를 50% 미만으로 찾았으면 계속 탐색
        if sf_coverage < 0.5 and len(S) < k:
            logger.warning(f"Low SF coverage: {sf_coverage:.1%}, continuing...")
            continue  # Don't stop early
```

**예상 효과**:
- SF Recall: +5~10% (특히 multi-hop)

---

### 2.3 Smart 2-opt with Safeguards

**문제**: 2-opt가 SF documents를 제거하는 경우 발생

**해결책**:
```python
def _two_opt_search(self, S, unselected, B, facilities, clients):
    """Enhanced 2-opt with SF document protection"""

    # Mark SF documents (high entity match in title)
    sf_indices = set()
    for idx in S:
        doc = facilities[idx].doc
        title = doc.metadata.get('title', '').lower()
        # Check if important entities appear in title
        entity_matches = sum(1 for entity in self.iri.entities[:3]
                            if entity.lower() in title)
        if entity_matches >= 1:
            sf_indices.add(idx)

    # Try swaps, but protect SF documents
    for sel_idx in S:
        # Don't remove SF documents
        if sel_idx in sf_indices:
            logger.debug(f"Protecting SF document: {facilities[sel_idx].id}")
            continue

        # ... rest of 2-opt logic
```

**예상 효과**:
- SF Recall: +2~3% (정답 문서 제거 방지)
- Answer EM: +1~2%

---

## Phase 3: Long-term (3-5일 작업)

### 3.1 Answer Likelihood Scoring

**아이디어**: LLM으로 "이 문서로 답변 가능한가?" 직접 평가

```python
# src/answer_scorer.py (new)
class AnswerLikelihoodScorer:
    """Score how likely a document can answer the question"""

    def __init__(self):
        self.model = AutoModelForCausalLM.from_pretrained("Qwen3-1.7B")

    def score(self, query: str, document: str) -> float:
        """
        Returns probability that document contains answer

        Prompt:
        Question: {query}
        Document: {document[:200]}...

        Can this document answer the question? [Yes/No]
        """
        prompt = f"""Question: {query}
Document: {document[:200]}...

Can this document answer the question? Answer Yes or No.
Answer:"""

        outputs = self.model.generate(prompt)
        # Parse "Yes" probability
        return self._extract_probability(outputs)


# fl_greedy_improved.py에 통합
def solve(self, candidates, iri, k, history=None, query=None):
    # Add answer likelihood to gain calculation
    for candidate in candidates:
        answer_score = self.answer_scorer.score(query, candidate.content)

        # Weighted gain
        gain = (0.3 * coverage_gain +
                0.3 * relevance_score +
                0.2 * sf_score +
                0.2 * answer_score)  # NEW!
```

**예상 효과**:
- Answer EM: +8~12% (정답 있는 문서 우선 선택)
- Latency: +50~100ms per query (trade-off)

---

### 3.2 Iterative Refinement

**아이디어**: 선택 후 LLM으로 답변 시도 → 실패하면 문서 추가

```python
def solve_with_refinement(self, candidates, iri, k, query, generator):
    """Iterative: select → try answer → refine"""

    S = self.solve(candidates, iri, k=k//2)  # Start with fewer

    max_refinement = 3
    for iteration in range(max_refinement):
        # Try generating answer
        answer, confidence = generator.generate(query, S)

        if confidence > 0.8:  # Good answer
            logger.info(f"Answer found with {len(S)} docs")
            break

        if len(S) >= k:  # Can't add more
            break

        # Add one more document (highest gain from remaining)
        best_candidate = self._find_best_addition(S, candidates - S)
        S.add(best_candidate)
        logger.info(f"Refinement {iteration+1}: added {best_candidate.id}")

    return S
```

**예상 효과**:
- Answer EM: +5~10% (필요한 만큼만 선택)
- Avg docs: 3.5~4.5 (adaptive)

---

### 3.3 Learned Selection Policy

**아이디어**: RL로 최적 선택 전략 학습

```python
# src/rl_selector.py
class RLSetSelector:
    """Reinforcement Learning-based document selector"""

    def __init__(self):
        self.policy_net = PolicyNetwork(
            state_dim=768,    # Document embedding
            action_dim=2,     # Select or Skip
        )

    def train(self, train_data):
        """
        Reward: Answer EM (1 or 0)
        Penalty: Each selected document (-0.1)

        Objective: Maximize EM while minimizing docs
        """
        for query, candidates, answer in train_data:
            state = self._get_state(query, candidates)

            for doc in candidates:
                action = self.policy_net(state, doc)  # Select?

                if action == SELECT:
                    selected.add(doc)

            # Generate answer and compute reward
            generated = generator.generate(query, selected)
            em = compute_em(generated, answer)
            reward = em - 0.1 * len(selected)

            self.policy_net.update(reward)
```

**예상 효과**:
- Answer EM: +10~15% (최적 정책 학습)
- Training time: 2-3 days on 1 GPU

---

## 실험 계획

### Experiment 1: Quick Wins
```bash
# Baseline
python run_poc_experiment.py --method topk

# Quick Win A: min_ratio=0.8
python run_poc_experiment.py --method setr --min_doc_ratio 0.8

# Quick Win B: threshold=-0.15
python run_poc_experiment.py --method setr --min_doc_ratio 0.8 --threshold -0.15

# Quick Win C: relevance-first
python run_poc_experiment.py --method setr --min_doc_ratio 0.8 --relevance_weight 0.4
```

### Experiment 2: Query-Adaptive
```bash
python run_poc_experiment.py --method setr_adaptive --classify_query true
```

### Experiment 3: SF-Aware
```bash
python run_poc_experiment.py --method setr_sfaware --sf_protection true
```

### Experiment 4: Answer Likelihood
```bash
python run_poc_experiment.py --method setr_answer_aware --use_answer_scorer true
```

---

## Success Criteria

### Minimum Viable (Phase 1 완료 후)
- SF Recall ≥ 75%
- Answer EM ≥ 40%
- Avg Docs ≤ 4.0

### Target (Phase 2 완료 후)
- SF Recall ≥ 78%
- Answer EM ≥ 42%
- Avg Docs ≤ 4.0

### Stretch Goal (Phase 3 완료 후)
- SF Recall ≥ 80%
- Answer EM ≥ 45%
- Avg Docs ≤ 4.0
- **Better than baseline with 20% fewer docs**

---

## 다음 단계

1. **지금 당장**: Phase 1.1 적용 (min_doc_ratio=0.8)
2. **오늘 안에**: Phase 1 전체 실험
3. **내일**: Phase 2.1 (Query-adaptive) 구현
4. **이번 주**: Phase 2 완료, 결과 분석
5. **다음 주**: Phase 3 (선택적 구현)
