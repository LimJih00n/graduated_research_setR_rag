# FL Greedy 근본적 재설계 전략

**작성일**: 2025-10-20
**상태**: 🔧 Deep Redesign Required

---

## 🔍 문제의 본질 파악

### 현상: FL Greedy가 k=5일 때 1개만 선택

**실제 로그 분석**:
```
Selected Sabicu wood: gain=0.089, coverage=12%, total=1/5
Stopping early: gain=0.021 ≤ threshold=0.01
```

### 근본 원인 5단계 분석

#### Level 1: 표면적 문제
- Gain이 threshold보다 낮아서 early stopping

#### Level 2: Gain이 왜 낮은가?
- Coverage improvement가 작음
- Relevance boost도 충분하지 않음

#### Level 3: Coverage가 왜 개선되지 않는가?
- IRI entities가 실제 필요 정보와 무관함
- Benefit matrix B가 의미없는 값들

#### Level 4: IRI가 왜 부정확한가?
- 단순 NER로 entity만 추출
- Supporting facts의 패턴을 학습하지 않음

#### Level 5: 핵심 문제
**"우리는 문제(query)와 정답(supporting facts)의 관계를 모델링하지 않고 있다"**

---

## 🎯 근본적 재설계 방향

### 1. IRI Extraction 완전 재설계

#### 현재 방식 (잘못됨)
```python
def extract_iri(query):
    entities = extract_entities(query)  # "Scott Derrickson", "Ed Wood"
    return IRI(entities=entities)
    # 문제: 이 entities가 실제로 필요한 정보인지 모름
```

#### 새로운 방식: Pattern-based IRI
```python
class PatternBasedIRI:
    """Supporting facts에서 패턴을 학습"""

    def __init__(self):
        # HotpotQA training data에서 패턴 학습
        self.patterns = self.learn_patterns_from_training()

    def learn_patterns_from_training(self):
        """Training data에서 query-document 관계 패턴 학습"""
        patterns = {
            'bridge': {
                # "Were X and Y both Z?" 형태
                'comparison': {
                    'needs': ['info_about_X', 'info_about_Y'],
                    'keywords': ['both', 'same', 'different'],
                    'typical_docs': 2
                },
                # "What nationality is the director of film X?"
                'two_hop': {
                    'needs': ['film_X_director', 'director_nationality'],
                    'keywords': ['directed by', 'nationality'],
                    'typical_docs': 2
                }
            }
        }
        return patterns

    def extract(self, query: str, question_type: str = None) -> IRI:
        # 1. Query pattern matching
        pattern = self.match_pattern(query, question_type)

        # 2. Pattern에 따른 requirements 생성
        requirements = []
        if pattern:
            for need in pattern['needs']:
                requirements.append(self.instantiate_need(need, query))

        # 3. Fallback: 전통적 extraction
        if not requirements:
            requirements = self.extract_traditional(query)

        return IRI(
            entities=requirements,
            expected_docs=pattern.get('typical_docs', 3)
        )
```

### 2. Benefit Matrix 정교화

#### 현재 방식 (너무 단순)
```python
def compute_benefit_matrix(facilities, clients):
    B[i,j] = cosine_similarity(facility[i], client[j])
    # 문제: 단순 cosine similarity는 semantic match를 못 잡음
```

#### 새로운 방식: Multi-level Similarity
```python
class SmartBenefitMatrix:
    """다층적 유사도 계산"""

    def compute_benefit(self, doc: Document, requirement: str) -> float:
        # 1. Exact match (highest priority)
        exact_score = self.exact_match_score(doc, requirement)
        if exact_score > 0.8:
            return exact_score

        # 2. Semantic similarity (embedding)
        semantic_score = self.semantic_similarity(doc, requirement)

        # 3. Lexical overlap (BM25-like)
        lexical_score = self.lexical_overlap(doc, requirement)

        # 4. Co-occurrence patterns
        cooccur_score = self.cooccurrence_score(doc, requirement)

        # Weighted combination
        weights = {
            'exact': 0.4,
            'semantic': 0.3,
            'lexical': 0.2,
            'cooccur': 0.1
        }

        return (exact_score * weights['exact'] +
                semantic_score * weights['semantic'] +
                lexical_score * weights['lexical'] +
                cooccur_score * weights['cooccur'])

    def exact_match_score(self, doc, requirement):
        """Entity나 keyword가 정확히 매치되는지"""
        if requirement.lower() in doc.text.lower():
            return 1.0
        return 0.0

    def lexical_overlap(self, doc, requirement):
        """BM25 style overlap"""
        doc_terms = set(doc.text.lower().split())
        req_terms = set(requirement.lower().split())
        overlap = len(doc_terms & req_terms)
        return overlap / (len(req_terms) + 1)
```

### 3. Parameter 체계적 재조정

#### 현재 방식 (Ad-hoc)
```python
# 왜 이 값들인지 설명 불가
self.relevance_weight = 3.0  # Why 3.0?
self.diversity_weight = 0.3  # Why 0.3?
self.threshold = 0.01        # Why 0.01?
```

#### 새로운 방식: Data-driven Parameter Learning
```python
class LearnedParameters:
    """데이터에서 최적 parameter 학습"""

    def learn_from_data(self, training_data):
        # 1. Question type별 clustering
        question_types = self.cluster_questions(training_data)

        # 2. 각 type별 optimal parameters 찾기
        optimal_params = {}
        for q_type in question_types:
            subset = training_data[training_data.type == q_type]

            # Grid search with cross-validation
            param_grid = {
                'relevance_weight': np.arange(0.5, 2.0, 0.1),
                'diversity_weight': np.arange(0.1, 0.5, 0.05),
                'threshold': np.arange(0.005, 0.1, 0.005),
                'min_docs': [2, 3, 4]
            }

            best = self.grid_search_cv(
                subset,
                param_grid,
                metric='supporting_fact_recall'
            )

            optimal_params[q_type] = best

        return optimal_params

    def apply_learned_params(self, query, question_type):
        """Query type에 따라 적절한 parameter 적용"""
        params = self.optimal_params.get(
            question_type,
            self.default_params
        )

        # Dynamic adjustment based on query complexity
        complexity = self.estimate_complexity(query)
        if complexity > 0.7:
            params['min_docs'] += 1
            params['relevance_weight'] *= 0.8  # Diversity 더 중요

        return params
```

### 4. Question Type별 Adaptive Strategy

```python
class AdaptiveFLGreedy:
    """Question type에 따라 다른 전략 사용"""

    def solve(self, documents, query, k, question_data):
        q_type = question_data.get('type', 'unknown')

        if q_type == 'comparison':
            return self.solve_comparison(documents, query, k)
        elif q_type == 'bridge':
            return self.solve_bridge(documents, query, k)
        else:
            return self.solve_general(documents, query, k)

    def solve_comparison(self, documents, query, k):
        """Comparison questions: 두 entity 정보 모두 필요"""
        # Extract two entities being compared
        entities = self.extract_comparison_entities(query)

        # Ensure at least one doc per entity
        selected = set()
        for entity in entities:
            best_doc = self.find_best_doc_for_entity(entity, documents)
            if best_doc:
                selected.add(best_doc)

        # Fill remaining budget with FL greedy
        remaining_k = k - len(selected)
        if remaining_k > 0:
            additional = self.fl_greedy(
                documents - selected,
                query,
                remaining_k
            )
            selected.update(additional)

        return selected

    def solve_bridge(self, documents, query, k):
        """Bridge questions: Sequential information chain"""
        # Identify information chain
        chain = self.identify_info_chain(query)

        selected = set()
        for step in chain:
            # Find doc that bridges to next step
            bridge_doc = self.find_bridge_doc(step, documents)
            if bridge_doc:
                selected.add(bridge_doc)

        return selected
```

---

## 📊 구체적 Parameter 조정 제안

### Based on HotpotQA 특성 분석

```python
# HotpotQA 특성:
# - 평균 2개 supporting documents
# - Bridge/Comparison 두 가지 타입
# - Entity names가 query에 명시적

RECOMMENDED_PARAMS = {
    'base': {
        'relevance_weight': 1.2,    # 3.0은 너무 높음
        'diversity_weight': 0.35,   # 적당한 다양성
        'threshold': 0.02,          # 0.01은 너무 낮음
        'min_docs': 2,              # HotpotQA는 최소 2개 필요
        'connection_threshold': 0.15  # 0.1은 너무 관대함
    },

    'comparison': {
        'relevance_weight': 0.8,    # 각 entity별로 찾아야 함
        'diversity_weight': 0.5,    # 다양성 중요
        'threshold': 0.03,
        'min_docs': 2,              # 최소 2개 (각 entity)
        'connection_threshold': 0.2
    },

    'bridge': {
        'relevance_weight': 1.5,    # Chain을 따라가야 함
        'diversity_weight': 0.2,    # 다양성 덜 중요
        'threshold': 0.025,
        'min_docs': 2,              # 2-hop이므로 2개
        'connection_threshold': 0.12
    }
}
```

### Capacity와 Cost 재조정

```python
# 현재: capacity_factor = 3.0 (너무 높음)
# 문제: 한 문서가 너무 많은 aspects를 cover한다고 가정

CAPACITY_ADJUSTMENTS = {
    'capacity_factor': 1.5,        # 3.0 → 1.5 (현실적)
    'opening_cost_weight': 0.05,   # 0.01 → 0.05 (적당한 penalty)

    # Modality별 실제 capacity
    'modality_capacity': {
        'text': 1.0,
        'table': 2.0,   # Table은 더 많은 정보
        'chart': 1.5,
        'image': 0.8
    }
}
```

---

## 🔧 즉시 적용 가능한 Quick Fixes

### Fix 1: IRI Entities 개선
```python
# src/iri_extractor.py 수정
def extract_iri(self, query: str, question_data: Dict = None):
    iri = IRI()

    # Question type 활용
    q_type = question_data.get('type') if question_data else None

    if q_type == 'comparison':
        # Comparison은 두 entity 모두 필요
        entities = self.extract_all_entities(query)
        iri.entities = entities
        iri.min_docs_needed = max(2, len(entities))

    elif q_type == 'bridge':
        # Bridge는 chain이 중요
        iri.entities = self.extract_entities(query)
        iri.attributes = ['requires_chain', 'multi_hop']
        iri.min_docs_needed = 2

    else:
        # Fallback to original
        iri = self.original_extract(query)

    return iri
```

### Fix 2: Marginal Gain 계산 수정
```python
# src/fl_greedy.py의 _compute_marginal_gain 수정
def _compute_marginal_gain(self, ...):
    # 1. Relevance를 main signal로
    relevance_score = facility.doc.relevance_score
    base_gain = relevance_score * relevance_weight  # 1.2 정도

    # 2. Coverage는 supporting fact 기반으로
    if hasattr(self, 'supporting_facts'):
        coverage_gain = self.compute_sf_coverage(facility.doc)
    else:
        coverage_gain = 0  # Coverage 무시

    # 3. Diversity는 이미 선택된 것과 비교
    diversity_penalty = 0
    for selected_doc in S:
        similarity = self.compute_similarity(facility.doc, selected_doc)
        if similarity > 0.7:  # Too similar
            diversity_penalty += similarity * diversity_weight

    # 4. Minimum docs 보장
    if len(S) < self.min_docs_needed:
        urgency_bonus = 0.5  # 최소 문서 수까지는 bonus

    return base_gain + coverage_gain - diversity_penalty + urgency_bonus
```

### Fix 3: Early Stopping 조건 완화
```python
# src/fl_greedy.py의 selection logic
def _fl_greedy_lazy(self, ...):
    # Minimum docs는 반드시 선택
    minimum_docs = max(2, int(k * 0.4))  # 최소 40%는 선택

    while len(S) < k:
        gain = compute_marginal_gain(...)

        # 최소 문서 수에 도달하지 않았으면 계속
        if len(S) < minimum_docs:
            if gain > -0.5:  # 너무 나쁘지만 않으면 선택
                S.add(facility)
        else:
            # 최소 수 달성 후에는 quality 기준
            if gain > threshold:
                S.add(facility)
            else:
                break  # Early stop
```

---

## 📈 실험 계획

### Step 1: Parameter Sensitivity Analysis
```bash
# 각 parameter의 영향 측정
python analyze_parameters.py \
    --param relevance_weight \
    --range 0.5:2.0:0.1 \
    --metric supporting_fact_recall
```

### Step 2: Optimal Parameter Search
```bash
# Grid search로 최적값 찾기
python optimize_parameters.py \
    --dataset hotpotqa \
    --num_samples 100 \
    --cv_folds 5
```

### Step 3: Validation
```bash
# 찾은 parameters로 검증
python experiment_hotpotqa_complete.py \
    --params optimal_params.json \
    --num_samples 1000
```

---

## 🎯 Expected Outcomes

### Before (현재)
```
k=5: 1 document selected, 0% recall
k=10: 1 document selected, 0% recall
```

### After (개선 후)
```
k=5: 2-3 documents selected, 60-70% recall
k=10: 4-5 documents selected, 80-90% recall
```

### Why This Will Work
1. **IRI가 정확해짐**: Supporting facts 패턴 학습
2. **Benefit matrix가 의미있어짐**: Multi-level similarity
3. **Parameters가 데이터 기반**: Grid search로 최적화
4. **Question type별 전략**: Bridge vs Comparison 구분

---

## 🚀 Action Items (Priority Order)

### Immediate (Today)
1. [ ] Parameter 조정: relevance_weight 1.2, minimum_docs 2로 변경
2. [ ] IRI extractor에 question type 활용 추가
3. [ ] Quick test 재실행

### Tomorrow
4. [ ] Benefit matrix computation 개선
5. [ ] Supporting facts 기반 coverage 계산
6. [ ] Parameter grid search 스크립트 작성

### This Week
7. [ ] Pattern-based IRI 구현
8. [ ] Question type별 adaptive strategy
9. [ ] 100 samples로 검증 실험

---

## 💡 핵심 통찰

**"알고리즘이 아무리 좋아도, 잘못된 입력(IRI)과 잘못된 목적함수(Benefit)로는 좋은 결과를 낼 수 없다"**

우리의 FL Greedy 알고리즘 자체는 훌륭합니다.
문제는:
1. **입력**: IRI가 실제 필요와 동떨어짐
2. **목적함수**: Benefit이 단순 cosine similarity
3. **제약조건**: Minimum docs 보장 안됨

이 세 가지만 고치면 FL Greedy는 제대로 작동할 것입니다.

---

**Next Step**: 위의 Quick Fixes부터 즉시 적용
**Timeline**: 1주 내 모든 개선 완료
**Goal**: k=5일 때 최소 2-3개 선택, 60%+ recall 달성