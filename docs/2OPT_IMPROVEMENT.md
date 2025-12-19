# 2-opt Local Search 개선 방안

## 현재 문제점

### 문제 케이스 분석

**케이스 1: 정답 문서 제거**
```
샘플 16: Munsonville 인구 질문
- 제거: Nelson, New Hampshire (정답 포함!)
+ 추가: North Kansas City, Missouri (무관)
Reason: Coverage gain +0.0075

→ Comprehensive objective가 실제 답변 가능성을 반영 못함
```

**케이스 2: SF Document 제거**
```
샘플 8: Salma Hayek 질문
- 제거: Salma Hayek (핵심!)
+ 추가: The Hunchback of Notre Dame
Reason: SF score가 20%로 약함

→ Entity가 title에 있어도 보호 안됨
```

### 근본 원인

1. **SF Score 가중치 20% = 너무 약함**
   ```python
   objective = 0.5 * coverage + 0.3 * relevance + 0.2 * sf_score
   ```

2. **SF Score 계산이 단순함**
   ```python
   # 현재: Title에 entity 있으면 +0.2
   if entity_lower in doc_title:
       sf_score += 0.2 * importance
   ```
   → 문제: Title 외 content는 안 봄

3. **Hard Constraint 없음**
   - 중요 문서도 gain 있으면 제거 가능

---

## 개선 방안

### 🚀 **Quick Fix 1: 가중치 재조정**

**변경**: `fl_greedy.py:1116`
```python
# Before
objective = 0.5 * coverage + 0.3 * relevance + 0.2 * sf_score

# After (Option A: Balanced)
objective = 0.40 * coverage + 0.35 * relevance + 0.25 * sf_score

# After (Option B: SF-First)
objective = 0.35 * coverage + 0.35 * relevance + 0.30 * sf_score
```

**예상 효과**:
- SF documents 제거 ↓ 30%
- SF Recall: +2~3%

**장점**: 1줄 수정, 즉시 적용
**단점**: 여전히 중요 문서 제거 가능

---

### ⭐ **Recommended: SF Documents 명시적 보호**

**아이디어**: 중요 문서는 아예 swap 금지

#### Implementation

```python
def _two_opt_search(self, S, unselected, B, facilities, clients):
    """Enhanced 2-opt with SF document protection"""

    # Step 1: Identify SF/Critical documents
    protected_indices = self._identify_protected_docs(S, facilities)

    logger.debug(f"Protected documents: {len(protected_indices)}/{len(S)}")

    # Step 2: 2-opt with protection
    for selected_idx in S:
        # PROTECTION: Don't remove protected docs
        if selected_idx in protected_indices:
            logger.debug(f"  Skipping protected: {facilities[selected_idx].id}")
            continue

        # Try swaps for non-protected docs
        for unselected_idx in unselected:
            # ... existing swap logic


def _identify_protected_docs(self, S, facilities):
    """Identify documents that should not be removed"""

    protected = set()

    for idx in S:
        doc = facilities[idx].doc
        title = doc.metadata.get('title', '').lower()
        content = doc.content[:500].lower()  # First 500 chars

        # Protection Rule 1: Entity in title (high confidence)
        entity_importance = getattr(self, 'entity_importance_map', {})
        for entity in self.iri.entities[:3]:  # Top 3 entities
            entity_lower = entity.lower()

            # Strong match: entity in title
            if entity_lower in title:
                importance = entity_importance.get(entity_lower, 1.0)

                # Protect if high importance entity
                if importance >= 1.2:  # Top-tier entities
                    protected.add(idx)
                    logger.debug(f"  Protected (title+importance): {doc.id}")
                    break

        # Protection Rule 2: High relevance score (top-ranked)
        if doc.relevance_score >= 0.9:  # Top 10% relevance
            protected.add(idx)
            logger.debug(f"  Protected (high relevance): {doc.id}")

        # Protection Rule 3: Multiple entity matches in content
        if idx not in protected:
            entity_matches = sum(1 for entity in self.iri.entities[:5]
                                if entity.lower() in content)

            if entity_matches >= 2:  # 2+ entities mentioned
                protected.add(idx)
                logger.debug(f"  Protected (multi-entity): {doc.id}")

    return protected
```

**Protection Rules**:
1. ✅ **High-importance entity in title** (e.g., main subject)
2. ✅ **Top 10% relevance score** (retrieval confidence)
3. ✅ **Multiple entities in content** (comprehensive document)

**예상 효과**:
- SF documents 제거 ↓ 60~80%
- False positives 제거 (무관 문서 제거 방지)
- SF Recall: +4~6%

---

### 🔬 **Advanced: Adaptive Protection**

**아이디어**: Query type에 따라 보호 전략 조정

```python
def _identify_protected_docs(self, S, facilities, query_type):
    """Query-adaptive document protection"""

    protected = set()

    if query_type == "single_hop":
        # Single-hop: 1개만 보호 (top entity)
        # ... protect only top-1 by relevance

    elif query_type == "multi_hop":
        # Multi-hop: 모든 entity documents 보호
        # ... protect all entity-matched docs

    elif query_type == "comparison":
        # Comparison: 양쪽 entity 모두 보호
        entities_found = set()
        for idx in S:
            # ... check which entity this doc covers

        # Ensure at least 1 doc per entity
        for entity in self.iri.entities[:2]:
            # ... find best doc for this entity
            protected.add(best_doc)

    return protected
```

**예상 효과**:
- Multi-hop 질문 SF Recall: +5~8%
- Single-hop 질문 효율성 유지

---

### 🧪 **Experimental: Answer-Aware 2-opt**

**아이디어**: Swap 후 답변 가능성을 LLM으로 체크

```python
def _two_opt_search_answer_aware(self, S, unselected, facilities, query, generator):
    """2-opt with answer generation validation"""

    for selected_idx in S:
        for unselected_idx in unselected:
            # Try swap
            S_test = S.copy()
            S_test.remove(selected_idx)
            S_test.add(unselected_idx)

            # Check if we can still answer
            can_answer = self._quick_answer_check(S_test, query, generator)

            if can_answer:
                # Safe to swap - proceed
                new_obj = self._compute_comprehensive_objective(S_test, ...)
                # ... existing logic
            else:
                # Can't answer after swap - skip
                logger.debug(f"  Swap would break answering: {selected_idx} → {unselected_idx}")
                continue
```

**Trade-off**:
- ✅ 완벽한 보호 (답변 불가능한 swap 절대 안함)
- ❌ Latency +200~500ms (LLM 호출)

---

## 실험 계획

### Experiment 1: 가중치만 변경
```bash
# Baseline
python run_poc_experiment.py --method setr

# Option A: Balanced (40-35-25)
python run_poc_experiment.py --method setr --obj_weights 0.40,0.35,0.25

# Option B: SF-First (35-35-30)
python run_poc_experiment.py --method setr --obj_weights 0.35,0.35,0.30
```

**예상 결과**: SF Recall +2~3%

---

### Experiment 2: Protected 2-opt
```bash
# With protection
python run_poc_experiment.py --method setr_protected --protect_sf true
```

**예상 결과**: SF Recall +4~6%

---

### Experiment 3: Query-Adaptive Protection
```bash
python run_poc_experiment.py --method setr_adaptive_protect \
    --protect_sf true \
    --query_adaptive true
```

**예상 결과**:
- Multi-hop SF Recall +5~8%
- Overall SF Recall +4~6%

---

## 추천 조합

### 🥇 **Best Overall** (권장)
```
1. min_doc_ratio = 0.8 (문서 수 증가)
2. SF weight = 0.30 (SF 보호 강화)
3. Protected 2-opt (명시적 보호)
```

**예상 효과**:
- SF Recall: 60.5% → 75~78%
- Answer EM: 31% → 42~45%
- Docs: 3 → 4

---

### 🥈 **Quick Win** (5분 작업)
```
1. min_doc_ratio = 0.8
2. Objective weights = 0.35, 0.35, 0.30
```

**예상 효과**:
- SF Recall: 60.5% → 70~73%
- Answer EM: 31% → 38~40%

---

### 🥉 **Conservative** (2-opt 비활성화)
```
enable_2opt = False
```

**예상 효과**:
- SF Recall: 60.5% → 67~70% (2-opt 역효과 제거)
- Answer EM: 31% → 35~38%
- **Trade-off**: 0.5% objective gain 포기

---

## 구현 우선순위

1. **지금 당장** (1분):
   ```python
   # fl_greedy.py:1116
   objective = 0.35 * coverage + 0.35 * relevance + 0.30 * sf_score
   ```

2. **오늘 안에** (30분):
   - Protected 2-opt 구현
   - Protection rules 추가

3. **내일** (2시간):
   - Query-adaptive protection
   - 실험 및 평가

4. **선택적** (1일):
   - Answer-aware 2-opt (latency 허용 시)

---

## 다음 단계

1. ✅ 가중치 변경 (1분)
2. ✅ Protected 2-opt 구현 (30분)
3. ⏸️ 실험 실행 및 비교
4. ⏸️ 결과에 따라 추가 조정
