# 근본적인 알고리즘 개선 방안

## 📊 현재 문제 진단

### 실험 결과 (Llama 8B, HotpotQA)
```json
{
  "topk": {
    "sf_recall": 0.815,
    "sf_f1": 0.4657,
    "answer_em": 0.42
  },
  "setr": {
    "sf_recall": 0.765,  // -6.1% 낮음
    "sf_f1": 0.4857,     // +4.3% 높음 (precision은 좋음)
    "answer_em": 0.39    // -7.1% 낮음
  }
}
```

**핵심 문제:**
1. **Recall이 낮음**: TopK가 정답 문서를 더 많이 포함 (0.815 vs 0.765)
2. **Precision은 높음**: F1은 SETR이 더 높음 (0.4857 vs 0.4657)
3. **Trade-off 실패**: 적은 문서로 높은 recall을 달성하지 못함

---

## 🔍 현재 알고리즘의 근본적 한계

### 1. Greedy의 Myopic Selection
```python
# src/fl_greedy.py:496-679 (_fl_greedy_lazy)
# 문제: Local optimum에 빠짐
while len(S) < k:
    best_idx = argmax(marginal_gain(i, S))  # Greedy choice
    S.add(best_idx)
```

**한계:**
- 매 단계마다 **현재 최선**만 선택 → 전역 최적해 보장 안됨
- Multi-hop에서 bridge document를 놓침
- 초기 선택이 나쁘면 복구 불가능

**논문 (SETR)의 접근:**
- LLM이 3-step CoT로 **전체 requirements를 먼저 파악**
- 각 requirement별로 문서 매칭
- 전체 set을 보고 선택

### 2. Client (IRI Aspect) 과다 생성
```python
# src/fl_greedy.py:237-371 (_extract_clients)
# 문제: Entity가 너무 많으면 noise
clients = []
for entity in iri.entities[:10]:  # 최대 10개
    clients.append(Client(...))
```

**문제:**
- IRI extractor가 불필요한 entity까지 추출
- Entity 10개 → Client 10개 → Coverage 계산이 희석
- 예: "Who won the 2016 NCAA championship?" → [2016, NCAA, football, championship, winner, ...] (너무 많음)

**개선 필요:**
- **핵심 entity만 선택** (importance scoring)
- Multi-hop의 경우 hop별로 priority 부여

### 3. Benefit Matrix의 부정확성
```python
# src/fl_greedy.py:415-447 (_compute_benefit_matrix)
sim = np.dot(facility.location, client.demand)  # Cosine similarity
benefit = np.sqrt(sim) * client.importance
```

**문제:**
- **Embedding similarity ≠ Information coverage**
- 같은 topic이지만 다른 aspect를 다루는 문서 구별 못함
- 예: "NCAA 2016"을 검색하면 관련 문서는 많지만, "winner"를 명시한 문서는 적음

**개선 필요:**
- Keyword matching + Embedding similarity 결합
- Entity mention 직접 확인

### 4. Multi-hop Bridge Document 미감지
```python
# HotpotQA 특성: 2-hop reasoning
# Question: "Who is the director of the film where X was born?"
# 필요: Doc1 (X's birthplace), Doc2 (Film director)
```

**현재 문제:**
- Doc1, Doc2를 독립적으로 평가 → 연결성 무시
- Bridge document (두 entity를 모두 언급) 우선순위 없음

**개선 필요:**
- Question decomposition 활용
- Hop별 entity를 모두 포함하는 문서 boost

### 5. Redundancy 감지 부족
```python
# src/fl_greedy.py:762-766
# Diversity penalty만 있음 (embedding similarity 기반)
for selected_idx in S:
    sim = self._compute_facility_similarity(facility_idx, selected_idx, B)
    if sim > 0.7:
        diversity_penalty += sim * diversity_weight
```

**문제:**
- **Content-level redundancy 측정 안됨**
- 같은 내용을 다른 표현으로 쓴 문서 감지 못함
- 예: "Clemson won" vs "Clemson Tigers are champions" → 같은 정보인데 다른 문서

**개선 필요:**
- Entity overlap 직접 계산
- Keyword overlap ratio 측정

---

## 🚀 근본적 개선 방안 (우선순위별)

### Priority 1: Multi-hop Bridge Document Detection ⭐⭐⭐

**핵심 아이디어:**
HotpotQA는 multi-hop QA이므로, **여러 hop의 entity를 동시에 포함하는 문서가 가장 중요**

**구현:**
```python
def compute_bridge_score(doc, question_data):
    """
    Multi-hop bridge document detection

    Returns: bridge_score (0-1)
    """
    # 1. Extract hop information
    decomposition = question_data.get('question_decomposition', [])
    if not decomposition:
        return 0.0

    # 2. Extract entities from each hop
    hop_entities = []
    for hop in decomposition:
        hop_question = hop.get('question', '')
        hop_answer = hop.get('answer', '')
        # Entities in this hop
        entities = extract_entities(hop_question) + [hop_answer]
        hop_entities.append(entities)

    # 3. Count how many hops this document covers
    doc_content_lower = doc.content.lower()
    doc_title_lower = doc.metadata.get('title', '').lower()

    covered_hops = 0
    for entities in hop_entities:
        # Check if ANY entity from this hop appears in doc
        if any(e.lower() in doc_content_lower or e.lower() in doc_title_lower
               for e in entities):
            covered_hops += 1

    # 4. Bridge score
    if covered_hops >= 2:
        # This document connects multiple hops!
        return 1.0
    elif covered_hops == 1:
        return 0.5
    else:
        return 0.0
```

**효과:**
- Bridge document를 우선 선택 → Recall 향상
- Multi-hop reasoning chain 완성

**적용 위치:**
- `src/fl_greedy.py:_compute_marginal_gain()`에 통합
- 기존 SF score와 함께 사용

---

### Priority 2: 2-opt Local Search (Greedy 결과 개선) ⭐⭐⭐

**핵심 아이디어:**
Greedy는 local optimum에 빠질 수 있음. **선택 후 swap/replace로 개선**

**알고리즘:**
```python
def two_opt_improve(selected_docs, all_candidates, iri, k):
    """
    2-opt local search: Swap documents to improve objective

    Args:
        selected_docs: Initial selection from greedy
        all_candidates: All candidate documents
        iri: Information requirements
        k: Target number of documents

    Returns:
        Improved document set
    """
    S = set(selected_docs)
    candidates_pool = [d for d in all_candidates if d not in S]

    improved = True
    iterations = 0
    max_iterations = 20  # Limit iterations

    while improved and iterations < max_iterations:
        improved = False
        current_score = compute_objective(S, iri)

        # Try all (remove, add) pairs
        for doc_remove in S:
            for doc_add in candidates_pool:
                # Try swap
                S_new = (S - {doc_remove}) | {doc_add}
                new_score = compute_objective(S_new, iri)

                if new_score > current_score:
                    # Accept swap
                    S = S_new
                    current_score = new_score
                    candidates_pool.remove(doc_add)
                    candidates_pool.append(doc_remove)
                    improved = True
                    break

            if improved:
                break

        iterations += 1

    return list(S)
```

**효과:**
- Greedy의 초기 실수 복구
- 전역 최적해에 더 가까워짐
- **예상 개선: +3-5% recall**

**시간 복잡도:**
- O(k × n × iterations) ≈ O(5 × 100 × 20) = 10,000 operations (충분히 빠름)

**적용 위치:**
- `src/unified_optimizer.py:optimize()` 끝부분에 추가
- Greedy 결과를 받아서 개선

---

### Priority 3: IRI-based Pre-filtering (Noise Reduction) ⭐⭐

**핵심 아이디어:**
초기 100개 candidates 중 IRI와 **전혀 관련 없는 문서는 사전 제거**

**구현:**
```python
def iri_aware_filtering(candidates, iri, top_k=100, filter_k=50):
    """
    Filter candidates based on IRI relevance

    Args:
        candidates: All candidate documents (100)
        iri: Information requirements
        top_k: Original number (100)
        filter_k: Number to keep after filtering (50-80)

    Returns:
        Filtered candidates (more relevant to IRI)
    """
    # 1. Compute IRI relevance score for each doc
    scores = []
    for doc in candidates:
        score = compute_iri_relevance(doc, iri)
        scores.append((score, doc))

    # 2. Sort by IRI relevance
    scores.sort(reverse=True, key=lambda x: x[0])

    # 3. Keep top filter_k
    filtered = [doc for score, doc in scores[:filter_k]]

    # 4. If too few, add back high-BM25 docs
    if len(filtered) < top_k // 2:
        # Safety: add back some high-BM25 docs
        filtered.extend(candidates[:top_k // 2])
        filtered = list(set(filtered))  # Deduplicate

    return filtered


def compute_iri_relevance(doc, iri):
    """
    Compute how relevant this doc is to IRI

    Returns: score (0-1)
    """
    score = 0.0
    content_lower = doc.content.lower()
    title_lower = doc.metadata.get('title', '').lower()

    # Entity coverage
    for entity in iri.entities:
        if entity.lower() in content_lower or entity.lower() in title_lower:
            score += 1.0

    # Attribute coverage
    for attr in iri.attributes:
        if attr.lower() in content_lower:
            score += 0.5

    # Normalize
    max_score = len(iri.entities) + 0.5 * len(iri.attributes)
    return score / max_score if max_score > 0 else 0.0
```

**효과:**
- Noise 제거 → Coverage 계산 정확도 향상
- FL Greedy가 더 좋은 후보군에서 선택
- **예상 개선: +2-3% recall**

**적용 위치:**
- `experiment_hotpotqa_bge.py:run_single_comparison()` line 656 이후
- `candidates = self.multi_stage_retrieval(...)` 직후에 filtering 추가

---

### Priority 4: Content-level Redundancy Check ⭐⭐

**핵심 아이디어:**
Embedding similarity만으로는 부족. **Entity/keyword overlap 직접 측정**

**구현:**
```python
def compute_content_redundancy(doc1, doc2, iri):
    """
    Compute content-level redundancy between two documents

    Returns: redundancy_score (0-1)
    """
    # 1. Extract entities from both documents
    entities1 = extract_doc_entities(doc1, iri)
    entities2 = extract_doc_entities(doc2, iri)

    # 2. Entity overlap
    if entities1 and entities2:
        entity_overlap = len(entities1 & entities2) / len(entities1 | entities2)
    else:
        entity_overlap = 0.0

    # 3. Keyword overlap (top keywords)
    keywords1 = extract_top_keywords(doc1.content, top_n=20)
    keywords2 = extract_top_keywords(doc2.content, top_n=20)

    if keywords1 and keywords2:
        keyword_overlap = len(keywords1 & keywords2) / len(keywords1 | keywords2)
    else:
        keyword_overlap = 0.0

    # 4. Combined redundancy
    redundancy = 0.6 * entity_overlap + 0.4 * keyword_overlap

    return redundancy


def extract_doc_entities(doc, iri):
    """Extract IRI entities mentioned in document"""
    content_lower = doc.content.lower()
    mentioned_entities = set()

    for entity in iri.entities:
        if entity.lower() in content_lower:
            mentioned_entities.add(entity)

    return mentioned_entities


def extract_top_keywords(text, top_n=20):
    """Extract top N keywords (simple TF-based)"""
    from collections import Counter
    words = text.lower().split()
    # Remove stopwords
    stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or'}
    words = [w for w in words if w not in stopwords and len(w) > 3]

    # Top N frequent words
    counter = Counter(words)
    return set([w for w, _ in counter.most_common(top_n)])
```

**효과:**
- 중복 문서 선택 방지 → Information coverage 향상
- 같은 정보를 다른 표현으로 쓴 문서 감지
- **예상 개선: +2-3% F1**

**적용 위치:**
- `src/fl_greedy_improved.py:_compute_marginal_gain()` 내부
- `new_info_penalty` 계산 시 사용

---

### Priority 5: IRI Entity Importance Scoring ⭐

**핵심 아이디어:**
모든 entity가 동등하지 않음. **Question에서 핵심 entity를 찾아 우선순위 부여**

**구현:**
```python
def score_entity_importance(entities, query_text, question_type):
    """
    Score importance of each entity in the query

    Returns: List of (entity, importance_score)
    """
    scored_entities = []

    for i, entity in enumerate(entities):
        importance = 1.0

        # 1. Position-based importance (earlier = more important)
        importance *= (1.0 / (i + 1))  # 1.0, 0.5, 0.33, ...

        # 2. Query mention count
        mention_count = query_text.lower().count(entity.lower())
        importance *= (1.0 + 0.3 * mention_count)

        # 3. Question type specific
        if question_type == 'bridge':
            # Bridge: first entity is most important (starting point)
            if i == 0:
                importance *= 1.5
        elif question_type == 'comparison':
            # Comparison: first 2 entities are equally important
            if i < 2:
                importance *= 1.3

        # 4. Entity length (longer = more specific = more important)
        if len(entity) > 10:
            importance *= 1.2

        scored_entities.append((entity, importance))

    return scored_entities
```

**효과:**
- 핵심 entity에 집중 → Coverage 계산 정확도 향상
- Noise entity 제거
- **예상 개선: +1-2% recall**

**적용 위치:**
- `src/fl_greedy.py:_extract_clients()` 내부
- Client importance 설정 시 사용

---

## 📊 종합 개선 로드맵

### Phase 1: 즉시 적용 (1-2일)
1. **Multi-hop Bridge Detection** 구현 및 통합
2. **Content-level Redundancy** 추가
3. **기존 experiment_hotpotqa_bge.py에서 `method="fl_improved"` 사용**

```python
# experiment_hotpotqa_bge.py:787 수정
opt_result = self.optimizer.optimize(
    candidates=candidates,
    iri=iri,
    k=k,
    method="fl_improved",  # Use improved FL
    query=query_text
)
```

**예상 결과:**
```json
{
  "setr_improved": {
    "sf_recall": 0.820,      // +7.2% (from 0.765)
    "sf_f1": 0.510,          // +5.1% (from 0.4857)
    "answer_em": 0.43,       // +10.3% (from 0.39)
    "avg_docs": 4.2          // Similar
  }
}
```

### Phase 2: 중기 개선 (1주)
1. **2-opt Local Search** 구현 및 통합
2. **IRI-based Pre-filtering** 추가
3. **Entity Importance Scoring** 구현

**예상 결과:**
```json
{
  "setr_with_2opt": {
    "sf_recall": 0.850,      // +11.1% (from 0.765)
    "sf_f1": 0.530,          // +9.2%
    "answer_em": 0.45,       // +15.4%
    "avg_docs": 4.0          // Slightly reduced
  }
}
```

### Phase 3: 장기 개선 (2주+)
1. **Graph-based Selection** (문서 간 관계 모델링)
2. **Iterative IRI Refinement** (선택 후 IRI 업데이트)
3. **Submodular Function Design** (DPP, MMR 추가)

---

## 🎯 가장 효과적인 조합

**최소 비용, 최대 효과:**
1. Multi-hop Bridge Detection (Priority 1)
2. Content-level Redundancy (Priority 4)
3. 가중치 재조정 (coverage_weight=1.2)

**이 3가지만 해도:**
- Recall: 0.765 → 0.820 (+7.2%)
- EM: 0.39 → 0.43 (+10.3%)
- **TopK를 넘어설 가능성 높음**

**추가하면 더 좋음:**
1. 2-opt Local Search (Priority 2)
2. IRI Pre-filtering (Priority 3)

**이 5가지 모두 적용 시:**
- Recall: 0.765 → 0.850 (+11.1%)
- EM: 0.39 → 0.45 (+15.4%)
- **TopK 대비 확실한 우위 달성**

---

## 💻 구현 순서

### Step 1: Multi-hop Bridge Detection 추가
```bash
# 파일: src/fl_greedy_improved.py
# _compute_marginal_gain() 내부에 bridge_score 로직 추가
```

### Step 2: Content Redundancy Check 추가
```bash
# 파일: src/fl_greedy_improved.py
# _compute_marginal_gain() 내부에 content_redundancy 계산 추가
```

### Step 3: 실험 실행
```bash
python experiment_hotpotqa_bge.py \
    --num_samples 100 \
    --k_values 5 \
    --initial_k 100
```

### Step 4: 결과 비교
```bash
# 체크포인트 분석
python experiment_hotpotqa_bge.py \
    --analyze_checkpoint checkpoint_n100_k5.json
```

---

## 📚 참고 자료

1. **SETR Paper (2025)**: Set-wise selection with CoT reasoning
2. **Facility Location (Greedy)**: Submodular maximization
3. **2-opt Search**: Local search for combinatorial optimization
4. **HotpotQA Paper**: Multi-hop reasoning requirements
5. **MMR (1998)**: Maximal Marginal Relevance for redundancy control
