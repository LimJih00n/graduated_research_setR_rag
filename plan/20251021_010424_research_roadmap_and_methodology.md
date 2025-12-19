# 연구 로드맵 및 방법론: From Ranking to Set Selection
**날짜**: 2025-10-21 01:04:24
**연구 제목**: From Ranking to Set Selection: Evidence Optimization in Multi-turn and Multimodal RAG

---

## 📋 Executive Summary

**현재 상황:**
- SETR 논문(LG AI Research, 2025)이 single-turn text-only에서 set selection의 효과 입증
- Pure Top-k baseline 구현 완료 (3-way comparison 인프라 구축)
- HotpotQA에서 실험 준비 완료

**연구 목표:**
- Phase 1: Single-turn text에서 SETR 재현 + Pure Top-k ablation ✅ (진행 중)
- Phase 2: Multi-turn으로 확장 (History Overlap 항 추가)
- Phase 3: Multimodal로 확장 (Modality Balance 항 추가)

**핵심 기여:**
1. SETR의 single-turn 결과를 multi-turn + multimodal로 확장
2. History Overlap, Modality Balance를 포함하는 완전한 목적함수 제안
3. 3-phase 실험으로 각 확장의 효과 독립적 검증

---

## 🎯 3-Phase 연구 전략

```
Phase 1: Single-turn Text (Baseline 확립)
         ↓
Phase 2: Multi-turn Text (History 효과)
         ↓
Phase 3: Multimodal (Modality Balance)
```

각 단계가 **독립적으로 논문화 가능**하며, **점진적 기여**를 쌓아가는 전략

---

## 📊 Phase 1: Single-turn Text-only (현재 진행)

### 목표
**"Set selection이 ranking보다 우수한가?"** 검증

### 데이터셋
- **HotpotQA** (66,581 documents)
- Multi-hop questions (2-hop reasoning)
- Single-turn (대화 이력 없음)
- Text-only (문서만)

### 실험 설계

#### 3-way Comparison
```
1. Pure Top-k (no IRI)
   검색: Hybrid search (BM25 + FAISS)
   선택: Top-k by relevance score
   IRI: ❌

2. IRI-enhanced Top-k
   검색: Multi-stage (IRI entities + Full question)
   선택: Top-k by relevance score
   IRI: ✅ (검색에만)

3. Set Selection (SETR)
   검색: Multi-stage (IRI entities + Full question)
   선택: FL-Greedy optimization
   IRI: ✅ (검색 + 선택)
```

#### 목적함수 (Phase 1)
```python
L(S) = α · Coverage(S, IRI) - β · Redundancy(S) - η · Cost(S)

where:
  Coverage(S, IRI) = Σ max_{d∈S} sim(d, req) for req in IRI
  Redundancy(S) = Σ_{i,j∈S, i≠j} sim(d_i, d_j)
  Cost(S) = |S| (number of documents)
```

**알고리즘**: FL-Greedy (Facility Location Greedy)
- Submodular function maximization
- (1 - 1/e) approximation guarantee
- O(k·n) time complexity

#### 평가 지표
```
정확도:
- Supporting Fact Recall (주요 지표)
- Supporting Fact F1
- Answer EM (Exact Match)
- Answer F1

효율성:
- Document reduction (vs top-k)
- Token usage reduction
- TTFT (Time to First Token)

집합 품질:
- Redundancy rate (중복률)
- Coverage completeness (IRI 커버리지)
```

#### 실행 계획
```bash
# Quick test (10 samples, 2-way)
python experiment_hotpotqa_complete.py --quick --no_gpu

# Quick test (10 samples, 3-way with Pure Top-k)
python experiment_hotpotqa_complete.py --quick --no_gpu --pure_topk

# Full experiment (50 samples, 3-way)
python experiment_hotpotqa_complete.py --num_samples 50 --pure_topk

# Large scale (1000 samples, 3-way)
python experiment_hotpotqa_complete.py --num_samples 1000 --pure_topk
```

### 기대 결과 (예측)
```
K=5:
  Pure Top-k:      SF Recall ~0.45 (baseline)
  IRI Top-k:       SF Recall ~0.65 (+44% from Pure)
  Set Selection:   SF Recall ~0.71 (+9% from IRI, +58% total)

핵심 발견:
  • IRI 기여도: +44% (multi-stage retrieval 효과)
  • SETR 기여도: +9% (submodular optimization 효과)
```

### Deliverables
1. **실험 결과**: HotpotQA 3-way comparison (Pure vs IRI vs SETR)
2. **Ablation study**: 각 목적함수 항의 기여도 분석
3. **코드**: 재현 가능한 실험 파이프라인
4. **중간 보고서**: Phase 1 결과 정리

### Timeline
- **Week 5 (현재)**: 실험 실행 및 결과 수집
- **Week 6**: 결과 분석 및 ablation study
- **Week 7**: 중간 보고서 작성
- **Week 8-9**: Phase 2 준비

---

## 🔄 Phase 2: Multi-turn Text Extension

### 목표
**"History Overlap이 성능과 효율성에 기여하는가?"** 검증

### 데이터셋
- **QReCC** (Question Rewriting in Conversational Context)
  - 14K conversations, 81K questions
  - Multi-turn dialogue
  - Text-only

- **ORConvQA** (Open-Retrieval Conversational QA)
  - 4K conversations, 40K turns
  - Conversational question answering
  - Wikipedia corpus

### 핵심 변화

#### 문제 정의 확장
```
Single-turn: 각 질문 독립적
Multi-turn:  질문이 대화 이력에 의존

예시 (QReCC):
Turn 1: "Who is the president of the United States?"
        → Documents: [Biden bio, US government, ...]

Turn 2: "How old is he?"  (이전 턴 참조)
        → 새로운 documents 필요하지만,
           Turn 1의 documents와 중복 최소화해야 함
```

#### History Overlap 항 추가

**정의:**
```python
HistoryOverlap(S, H) = |S ∩ H| / |H|

where:
  S: 현재 선택된 문서 집합
  H: 대화 이력에 이미 사용된 문서 집합
```

**최소화 목표:**
- 중복 문서 줄임 → 토큰 비용 감소
- 새로운 정보 제공 → 대화 진전
- 사용자 경험 개선 → 반복 감소

**서브모듈러 성질 문제:**
```
HistoryOverlap은 minimization 목표
→ Negative submodular일 수 있음
→ Greedy 알고리즘 근사 보장 불가능

해결 방안:
1. Novelty로 변환 (maximization):
   HistoryNovelty(S, H) = |S| - λ·|S ∩ H|

2. Soft constraint로 처리:
   Coverage(S) subject to |S ∩ H| ≤ threshold

3. Empirical validation:
   Greedy가 non-submodular에서도 잘 작동하는지 실험적 검증
```

#### 목적함수 (Phase 2)
```python
L(S, H) = α·Coverage(S, IRI)
        - β·Redundancy(S)
        - γ·HistoryOverlap(S, H)  # 새로 추가
        - η·Cost(S)

또는 Novelty 버전:
L(S, H) = α·Coverage(S, IRI)
        - β·Redundancy(S)
        + γ·HistoryNovelty(S, H)  # maximization
        - η·Cost(S)
```

### 실험 설계

#### Baseline 비교
```
1. Fixed Top-k (no history awareness)
   → 매 턴마다 top-k 선택 (이력 무시)

2. History-aware Top-k
   → 이력과 중복되는 문서에 penalty

3. Set Selection w/o History
   → SETR without HistoryOverlap term

4. Set Selection w/ History (proposed)
   → Full objective function
```

#### Ablation Study
```
목표: HistoryOverlap 항의 기여도 측정

실험 설정:
1. SETR baseline (α=0.4, β=0.2, γ=0, η=0.25)
2. SETR + History (α=0.4, β=0.2, γ=0.15, η=0.25)

측정:
- SF Recall (정확도)
- Document overlap rate (중복률)
- Token usage reduction (효율성)
- User satisfaction (주관적, 가능하면)
```

#### 평가 지표 (Phase 2 추가)
```
Multi-turn specific metrics:

효율성:
- Cumulative token usage (대화 전체)
- Document reuse rate (중복률)
- TTFT per turn (응답 속도)

정확도:
- Turn-level accuracy (각 턴 성능)
- Conversation-level accuracy (대화 전체)
- Context carryover (맥락 유지)

사용자 경험:
- Repetition rate (반복 감소)
- Information freshness (새로운 정보 비율)
```

### 방법론적 도전과 해결책

#### Challenge 1: History 표현
**문제**: 대화 이력을 어떻게 표현할 것인가?

**해결책:**
```python
Option A: Document ID set (간단)
H = {doc_id1, doc_id2, ...}

Option B: Weighted history (시간 감쇠)
H = {(doc_id, weight, turn_number), ...}
weight = exp(-λ · (current_turn - turn_number))

Option C: Semantic clustering (의미 기반)
H = {cluster_id: [doc_ids], ...}
```

**추천**: Option A로 시작 → 성공 시 Option B 시도

#### Challenge 2: History Size 관리
**문제**: 대화가 길어질수록 H가 커짐

**해결책:**
```python
# Sliding window (최근 k턴만)
H = H[-k_turns:]

# Relevance-based pruning (관련성 낮은 것 제거)
H = {d for d in H if relevance(d, current_query) > threshold}

# Capacity constraint (최대 n개)
H = top_n_recent(H, n=50)
```

#### Challenge 3: 서브모듈러 성질 보장
**문제**: HistoryOverlap이 submodular인지 불확실

**해결책:**
```
1. 이론적 분석:
   - HistoryNovelty 변환이 submodular인지 증명 시도
   - 실패 시 "non-submodular extension"으로 명시

2. 실험적 검증:
   - Greedy 알고리즘이 실제로 잘 작동하는지 확인
   - 다른 알고리즘(2-opt, SA)과 비교

3. 이론적 보장 포기:
   - Empirical performance가 좋으면 OK
   - Limitation 섹션에 명시
```

### Deliverables
1. **QReCC/ORConvQA 실험 결과**: Multi-turn 환경에서 4-way comparison
2. **History Overlap 효과**: Ablation study로 γ 파라미터 영향 분석
3. **효율성 분석**: Token usage, redundancy rate 정량화
4. **코드**: Multi-turn 실험 파이프라인

### Timeline
- **Week 8**: QReCC 데이터 준비 및 History term 구현
- **Week 9**: 실험 실행 및 ablation study
- **Week 10**: 중간 보고 (Phase 1 완료 + Phase 2 진행 중)
- **Week 11**: Phase 3 준비

---

## 🎨 Phase 3: Multimodal Extension

### 목표
**"Modality Balance가 multimodal QA 성능을 향상시키는가?"** 검증

### 데이터셋
- **DocVQA** (Document VQA)
  - 50K documents (text + images)
  - Forms, receipts, reports 등

- **ChartQA** (Chart Question Answering)
  - 20K+ charts
  - Numerical reasoning over visualizations

- **(Optional) MMCoQA** (Multimodal Conversational QA)
  - Text + tables + images
  - Multi-turn + multimodal

### 핵심 변화

#### Modality 타입 확장
```
Phase 1-2: Text-only
Phase 3:   Text + Image + Chart (+ Table)

Modality Types:
- TEXT: Regular documents
- IMAGE: Document images, photos
- CHART: Plots, graphs, visualizations
- TABLE: Structured data (optional)
```

#### Modality Balance 항 추가

**정의:**
```python
ModalityBalance(S) = -Var(count_text, count_image, count_chart)

또는 Entropy 기반:
ModalityBalance(S) = H(modality_distribution(S))
                   = -Σ p_m · log(p_m)

where:
  p_m = count_modality_m / |S|

목표: 모달리티 분포가 균등할수록 높은 점수
```

**동기:**
```
문제: Top-k ranking은 text에 편향됨
      → Text relevance score가 높아서
      → Image/Chart가 필요해도 선택 안 됨

예시:
질문: "Show me the revenue trend and explain it"
필요: Chart (revenue plot) + Text (explanation)
Top-k: Text 5개 (chart는 relevance 낮음)
SETR: Chart 2개 + Text 3개 (balanced)
```

#### Multimodal Embedding 통합

**Challenge**: Text, Image, Chart를 같은 공간에 임베딩

**해결책:**
```python
Option A: CLIP-based (추천)
- CLIP: Vision-Language pre-trained model
- Text와 Image를 같은 768d 공간에 매핑
- 장점: Pre-trained, robust
- 단점: Chart에 최적화 안 됨

Option B: Unified encoder
- Text: BERT/RoBERTa
- Image: ViT (Vision Transformer)
- Chart: ChartBERT/MatCha
- Projection layer로 통합
- 장점: 각 modality에 최적화
- 단점: 학습 필요, 복잡도 증가

Option C: Late fusion
- 각 modality별로 독립 임베딩
- Modality-specific similarity 계산
- Weighted combination
- 장점: 간단, 해석 가능
- 단점: Cross-modality interaction 부족
```

**추천 접근:**
```
1단계: CLIP (빠른 프로토타입)
2단계: Option B로 개선 (시간 여유 있으면)
```

#### 목적함수 (Phase 3)
```python
L(S, H) = α·Coverage(S, IRI)
        - β·Redundancy(S)
        - γ·HistoryOverlap(S, H)
        + δ·ModalityBalance(S)  # 새로 추가
        - η·Cost(S)

where:
  Coverage, Redundancy는 multimodal embedding 사용
  ModalityBalance는 modality 분포의 entropy
```

### 실험 설계

#### Baseline 비교
```
1. Text-only Top-k
   → Image/Chart 무시, text만 선택

2. Multimodal Top-k
   → CLIP으로 통합 임베딩, top-k 선택

3. SETR w/o Modality Balance
   → Coverage + Redundancy만

4. SETR w/ Modality Balance (proposed)
   → Full objective function
```

#### Ablation Study
```
목표: ModalityBalance 항의 기여도 측정

실험 설정:
1. Baseline: SETR (α=0.4, β=0.2, γ=0.15, δ=0, η=0.25)
2. Proposed: SETR+MB (α=0.35, β=0.2, γ=0.15, δ=0.15, η=0.25)

측정:
- Modality distribution (균등성)
- Accuracy per modality (Text/Image/Chart 각각)
- Overall accuracy (전체)
- User preference (주관적)
```

#### 평가 지표 (Phase 3 추가)
```
Multimodal specific metrics:

모달리티 품질:
- Modality distribution entropy
- Modality coverage rate (모든 modality 포함 여부)
- Per-modality precision/recall

정확도:
- Overall ANLS (Average Normalized Levenshtein Similarity)
- Text QA accuracy
- Image QA accuracy
- Chart QA accuracy

효율성:
- Token usage (text)
- Image encoding cost
- Total latency
```

### 방법론적 도전과 해결책

#### Challenge 1: Multimodal Embedding Quality
**문제**: Text, Image, Chart가 comparable semantic space를 형성하는가?

**검증 방법:**
```python
1. Cross-modality retrieval test
   - Text query → Image/Chart retrieval
   - Image query → Text retrieval
   - Precision@k 측정

2. Ablation: Separate vs Unified
   - Unified embedding (CLIP)
   - Separate embeddings + late fusion
   - 성능 비교

3. Human evaluation
   - 선택된 문서의 relevance 평가
   - Modality appropriateness 평가
```

#### Challenge 2: Modality Balance Tuning
**문제**: δ 파라미터를 어떻게 설정할 것인가?

**해결책:**
```python
# Grid search
δ_candidates = [0, 0.05, 0.1, 0.15, 0.2]
best_δ = argmax(validate_set_accuracy)

# Adaptive weighting
δ = f(query_type, modality_requirement)
예: "Show me..." → δ 높임 (image 필요)
    "Explain..." → δ 낮춤 (text 위주)

# Question-specific IRI
IRI에 modality preference 포함
IRI = {
  "entities": [...],
  "relations": [...],
  "modality_pref": {"image": 0.3, "text": 0.7}
}
```

#### Challenge 3: GPU/Memory 제약
**문제**: Multimodal encoding은 GPU-intensive

**해결책:**
```python
1. Pre-compute embeddings
   - 모든 문서를 미리 인코딩
   - Disk에 캐싱
   - 실험 시 로딩만

2. Batch processing
   - 여러 query를 batch로 처리
   - GPU utilization 향상

3. Mixed precision (FP16)
   - 메모리 사용량 절반
   - 속도 향상

4. Smaller models
   - CLIP-base 대신 CLIP-small
   - Distilled models 사용
```

#### Challenge 4: 데이터셋 크기
**문제**: DocVQA 50K는 너무 큼, ChartQA 20K도 큼

**해결책:**
```python
# Phased approach
Stage 1: Small subset (1K samples)
         → 빠른 프로토타입, 디버깅

Stage 2: Medium subset (5K samples)
         → Hyperparameter tuning

Stage 3: Full dataset (50K samples)
         → Final evaluation (시간 있으면)

# Smart sampling
- Question type별 stratified sampling
- Difficulty-based sampling
- Modality distribution 고려
```

### Deliverables
1. **DocVQA 실험 결과**: Multimodal 환경에서 4-way comparison
2. **Modality Balance 효과**: Ablation study, modality distribution 분석
3. **Embedding 비교**: CLIP vs Late fusion 성능 비교
4. **최종 논문**: 3-phase 결과 통합

### Timeline
- **Week 11**: DocVQA 데이터 준비, CLIP 임베딩 구현
- **Week 12**: 실험 실행 (GPU 클러스터 사용)
- **Week 13**: 결과 분석, ablation study
- **Week 14**: 최종 발표 준비 (포스터/데모)
- **Week 15**: 최종 보고서 작성

---

## 🔬 통합 방법론

### 목적함수 진화 과정

```
Phase 1 (Single-turn, Text):
L(S) = α·Coverage(S, IRI) - β·Redundancy(S) - η·Cost(S)

Phase 2 (Multi-turn, Text):
L(S, H) = α·Coverage(S, IRI)
        - β·Redundancy(S)
        - γ·HistoryOverlap(S, H)
        - η·Cost(S)

Phase 3 (Multi-turn, Multimodal):
L(S, H) = α·Coverage(S, IRI)
        - β·Redundancy(S)
        - γ·HistoryOverlap(S, H)
        + δ·ModalityBalance(S)
        - η·Cost(S)
```

### 최적화 알고리즘

#### FL-Greedy (Facility Location Greedy)
```python
def fl_greedy(candidates, IRI, k, history=None):
    """
    Facility Location 기반 Greedy 알고리즘

    Args:
        candidates: List of documents (n개)
        IRI: Information Requirement Intent
        k: Number of documents to select
        history: Previous documents (multi-turn only)

    Returns:
        Selected documents (k개)
    """
    selected = []

    for _ in range(k):
        best_doc = None
        best_gain = -float('inf')

        for doc in candidates:
            if doc in selected:
                continue

            # Marginal gain 계산
            gain = marginal_gain(selected + [doc], IRI, history)

            if gain > best_gain:
                best_gain = gain
                best_doc = doc

        if best_doc is None:
            break

        selected.append(best_doc)

    return selected


def marginal_gain(S, IRI, history=None):
    """
    목적함수의 marginal gain 계산
    """
    # Coverage gain
    coverage_gain = coverage(S, IRI) - coverage(S[:-1], IRI)

    # Redundancy penalty
    redundancy_penalty = redundancy(S) - redundancy(S[:-1])

    # History overlap penalty (Phase 2+)
    if history is not None:
        history_penalty = history_overlap(S, history)
    else:
        history_penalty = 0

    # Modality balance gain (Phase 3)
    if has_modality_info(S):
        modality_gain = modality_balance(S) - modality_balance(S[:-1])
    else:
        modality_gain = 0

    # Cost penalty
    cost_penalty = 1  # Adding one more document

    # Weighted combination
    gain = (α * coverage_gain
          - β * redundancy_penalty
          - γ * history_penalty
          + δ * modality_gain
          - η * cost_penalty)

    return gain
```

**시간 복잡도**: O(k·n·d)
- k: 선택할 문서 수
- n: 후보 문서 수
- d: 임베딩 차원

**근사 보장**: (1 - 1/e) ≈ 0.632 (submodular인 경우)

#### 대안 알고리즘 (실험 시도)

**2-opt Local Search**
```python
def two_opt_refinement(initial_selection, candidates, IRI, history=None):
    """
    Greedy 결과를 2-opt으로 개선
    """
    S = initial_selection.copy()
    improved = True

    while improved:
        improved = False
        current_score = objective(S, IRI, history)

        for i, doc_in in enumerate(S):
            for doc_out in candidates:
                if doc_out in S:
                    continue

                # Swap
                S_new = S.copy()
                S_new[i] = doc_out
                new_score = objective(S_new, IRI, history)

                if new_score > current_score:
                    S = S_new
                    current_score = new_score
                    improved = True
                    break

            if improved:
                break

    return S
```

**DPP (Determinantal Point Process)**
```python
def dpp_sampling(candidates, k, λ_diversity=0.5):
    """
    DPP 기반 다양성 샘플링
    """
    # Similarity matrix
    L = compute_kernel_matrix(candidates, λ_diversity)

    # DPP sampling
    selected_indices = sample_dpp(L, k)

    return [candidates[i] for i in selected_indices]
```

### IRI 추출 (Small LLM)

```python
def extract_iri_small_llm(question, history=None):
    """
    소형 LLM으로 IRI 추출 (1B-3B 모델)

    예: LLaMA-1.3B, Flan-T5-XL
    """
    prompt = f"""
Given a question, identify the key information requirements.

Question: {question}

Output format:
- Entities: [list of entities]
- Relations: [list of relations]
- Constraints: [list of constraints]
- Modality: [text/image/chart/table]

Example:
Question: Show me Apple's revenue trend in 2023
Output:
- Entities: [Apple, revenue, 2023]
- Relations: [revenue_of, trend_in]
- Constraints: [year=2023]
- Modality: [chart, text]
"""

    # Small LLM inference
    iri_raw = small_llm.generate(prompt, max_tokens=100)

    # Parse structured IRI
    iri = parse_iri(iri_raw)

    return iri
```

**소형 LLM 선택 기준:**
- 크기: 1B-3B parameters
- 속도: < 100ms latency
- 정확도: IRI 추출 F1 > 0.8
- 비용: Inference cost < $0.001/query

**후보 모델:**
- LLaMA-2-1.3B (Meta)
- Flan-T5-XL (Google, 3B)
- Phi-2 (Microsoft, 2.7B)

---

## 📊 실험 설계 통합

### Shared Experimental Setup

#### 하이퍼파라미터
```python
# 목적함수 가중치 (초기값)
α = 0.40  # Coverage
β = 0.20  # Redundancy
γ = 0.15  # History Overlap (Phase 2+)
δ = 0.15  # Modality Balance (Phase 3)
η = 0.25  # Cost

# 알고리즘 설정
k_values = [5, 10, 15, 20]  # 선택할 문서 수
initial_k = 100              # First-stage retrieval 크기

# 최적화
optimizer = "fl_greedy"       # or "2opt", "dpp"
max_iterations = 100          # For iterative algorithms
```

#### 평가 프로토콜
```python
# Train/Val/Test split
train_ratio = 0.7  # Hyperparameter tuning
val_ratio = 0.15   # Model selection
test_ratio = 0.15  # Final evaluation

# Metrics
metrics = {
    "accuracy": ["sf_recall", "sf_f1", "answer_em", "answer_f1"],
    "efficiency": ["doc_count", "token_usage", "latency"],
    "quality": ["redundancy_rate", "coverage_rate"]
}

# Statistical testing
significance_test = "t-test"  # or "wilcoxon"
significance_level = 0.05
```

### Cross-Phase Comparison

```
연구 질문: "각 확장의 독립적 기여도는?"

실험 설계:
1. Baseline: IRI-enhanced Top-k (모든 phase 공통)

2. Phase 1 contribution:
   Compare: Top-k vs SETR (Coverage+Redundancy)

3. Phase 2 contribution:
   Compare: SETR vs SETR+History
   Question: History term이 추가로 얼마나 기여하는가?

4. Phase 3 contribution:
   Compare: SETR+History vs SETR+History+Modality
   Question: Modality Balance가 추가로 얼마나 기여하는가?

결과 형식:
Phase 1: +9% (SETR effect)
Phase 2: +3% (History effect)
Phase 3: +5% (Modality effect)
Total:   +17% (cumulative improvement)
```

---

## 🚧 리스크 관리

### High-Risk Areas

#### 1. Multimodal Embedding Quality 🔴
**리스크**: Image/Chart embedding이 text와 comparable하지 않을 수 있음

**완화 전략:**
- **Plan A**: CLIP 사용 (검증된 모델)
- **Plan B**: Late fusion으로 대체
- **Fallback**: Text-only로 Phase 3 축소

**검증 방법:**
```python
# Cross-modality retrieval test
text_query = "revenue trend"
top_images = retrieve(text_query, modality="image", k=10)
manual_eval(top_images, relevance_to_query)

# Threshold: Precision@10 > 0.6 이면 진행
```

#### 2. History Overlap 서브모듈러 성질 🟡
**리스크**: 이론적 근사 보장 불가능

**완화 전략:**
- **Plan A**: HistoryNovelty로 변환 (maximization)
- **Plan B**: Empirical validation (잘 작동하면 OK)
- **Fallback**: Constraint로 처리

**검증 방법:**
```python
# Compare Greedy vs Optimal (small instances)
small_n = 20  # 작은 후보 집합
optimal_solution = brute_force(small_n, k=5)
greedy_solution = fl_greedy(small_n, k=5)

approximation_ratio = greedy_score / optimal_score
# Threshold: > 0.8 이면 acceptable
```

#### 3. 실험 규모와 시간 🟡
**리스크**: 멀티모달 데이터셋이 크고 GPU 필요

**완화 전략:**
- **Week 12 GPU 클러스터 예약** (이미 계획됨)
- **Phased approach**: 1K → 5K → 50K
- **Prioritize**: DocVQA 먼저, ChartQA는 optional

**Contingency Plan:**
```
Week 12에 GPU 확보 실패 시:
→ DocVQA를 1K subset으로 축소
→ Colab Pro+ 구독 ($50/month, A100 access)
→ 또는 Phase 3를 preliminary로 처리
```

### Medium-Risk Areas

#### 4. 소형 LLM IRI 추출 품질 🟡
**리스크**: 1B-3B 모델이 IRI를 잘 추출 못 할 수 있음

**완화 전략:**
- **Distillation**: GPT-4로 training data 생성 → Fine-tune small LLM
- **Rule-based fallback**: NER + Dependency parsing
- **Hybrid**: Small LLM + Rule-based 결합

#### 5. 하이퍼파라미터 튜닝 🟡
**리스크**: α, β, γ, δ, η 최적값 찾기 어려움

**완화 전략:**
- **Grid search**: Coarse → Fine
- **Ablation-driven**: 각 항의 민감도 분석
- **Transfer**: Phase 1 최적값을 Phase 2/3에 transfer

---

## 📈 성공 기준

### Minimum Viable Results (중간 보고)

```
✅ Phase 1 (Single-turn):
   - 3-way comparison 완료 (Pure vs IRI vs SETR)
   - SETR이 IRI Top-k 대비 +5% 이상 개선
   - Pure Top-k ablation으로 IRI 기여도 정량화

🔄 Phase 2 (Multi-turn):
   - QReCC에서 History term 효과 입증 중
   - Ablation study 50% 완료

⏸️ Phase 3 (Multimodal):
   - DocVQA 데이터 준비 완료
   - CLIP 임베딩 프로토타입 구현
```

**중간 보고 판단**: Phase 1 확실 + Phase 2 진행 중 → **충분**

### Target Results (최종 보고)

```
✅ Phase 1 (Single-turn):
   - Large-scale 실험 (1K+ samples)
   - IRI vs SETR 기여도 명확히 분리
   - Ablation study 완전

✅ Phase 2 (Multi-turn):
   - QReCC/ORConvQA 실험 완료
   - History term 효과 입증 (+3% 이상)
   - Token usage 감소 입증 (15% 이상)

🟡 Phase 3 (Multimodal):
   - DocVQA 실험 완료 (최소 5K samples)
   - Modality Balance 효과 입증 (+5% 이상)
   - OR Preliminary results로 처리
```

**최종 보고 판단**: Phase 1+2 완전 + Phase 3 partial → **Good paper**

### Stretch Goals (이상적)

```
✅ Phase 1-3 모두 완전 완료
✅ ChartQA/MMCoQA 추가 실험
✅ User study (주관적 평가)
✅ 최종 논문 제출 준비
```

---

## 📅 통합 타임라인

### 현재 ~ 중간 보고 (Week 5-10)

| 주차 | Phase 1 | Phase 2 | Phase 3 | Milestone |
|------|---------|---------|---------|-----------|
| 5 (현재) | 🔵 HotpotQA 실험 실행 | 📋 QReCC 데이터 다운로드 | 📋 DocVQA 데이터 조사 | - |
| 6 | 🔵 결과 분석, Ablation | 🔵 History term 구현 | - | Phase 1 실험 완료 |
| 7 | 🔵 Large-scale 실험 | 🔵 QReCC 실험 시작 | - | Phase 1 완성 |
| 8 | ✅ Phase 1 완료 | 🔵 Ablation study | 📋 CLIP 구현 시작 | - |
| 9 | 📝 논문 작성 시작 | 🔵 ORConvQA 실험 | 📋 DocVQA 전처리 | - |
| 10 | ✅ 중간 보고서 | 🔵 Phase 2 마무리 | 📋 Prototype 테스트 | **중간 보고** |

**중간 보고 목표:**
- ✅ Phase 1 완료 (HotpotQA 대규모 실험)
- 🔄 Phase 2 80% 완료 (QReCC 실험 결과)
- 📋 Phase 3 계획 (DocVQA 준비 완료)

### 중간 보고 ~ 최종 보고 (Week 11-15)

| 주차 | Phase 2 | Phase 3 | Milestone |
|------|---------|---------|-----------|
| 11 | ✅ Phase 2 완료 | 🔵 DocVQA 실험 (GPU) | Phase 2 완성 |
| 12 | 📝 논문 작성 | 🔵 Ablation study | GPU 클러스터 사용 |
| 13 | 📝 논문 작성 | 🔵 Phase 3 마무리 | Phase 3 실험 완료 |
| 14 | 🎤 발표 준비 | 🎤 데모 준비 | **최종 발표** |
| 15 | 📝 최종 보고서 | 📝 최종 보고서 | **최종 제출** |

**최종 보고 목표:**
- ✅ Phase 1-2 완전 완료
- ✅ Phase 3 최소 5K samples 실험
- ✅ 통합 분석 및 논문 작성

---

## 🎯 핵심 Deliverables

### 코드
```
SetSelection_MultiModal_RAG/
├── experiment_hotpotqa_complete.py  ✅ (완료)
├── experiment_qrecc.py              🔄 (Phase 2)
├── experiment_docvqa.py             📋 (Phase 3)
├── src/
│   ├── objective_function.py        # 목적함수 구현
│   ├── fl_greedy.py                 # 최적화 알고리즘
│   ├── iri_extractor.py             # IRI 추출
│   ├── multimodal_embeddings.py     # CLIP 등
│   └── evaluation.py                # 평가 메트릭
└── notebooks/
    └── 00_all_in_one_iri_experiment.ipynb  ✅ (완료)
```

### 논문/보고서
```
1. 중간 보고서 (Week 10)
   - Phase 1 완전 실험 결과
   - Phase 2 진행 상황
   - Phase 3 계획

2. 최종 보고서 (Week 15)
   - 3-phase 통합 결과
   - Cross-phase 비교
   - Ablation studies
   - Limitations & Future work

3. 최종 논문 (Optional, 이후)
   - Conference submission 형식
   - 8-10 pages
```

### 실험 결과
```
results/
├── phase1_hotpotqa/
│   ├── pure_topk_results.json
│   ├── iri_topk_results.json
│   ├── setr_results.json
│   └── analysis.md
├── phase2_qrecc/
│   ├── baseline_results.json
│   ├── setr_history_results.json
│   └── ablation_study.md
└── phase3_docvqa/
    ├── multimodal_results.json
    ├── modality_balance_analysis.md
    └── embedding_comparison.md
```

---

## 💡 핵심 Insights & Lessons Learned

### 연구 전략
1. **점진적 확장**: Single → Multi-turn → Multimodal
   - 각 단계가 독립적으로 의미 있음
   - 실패 리스크 분산

2. **기존 연구 활용**: SETR 논문의 프레임워크 재사용
   - Wheel 재발명하지 않기
   - 검증된 방법론 확장

3. **실용성 우선**: LLM-light + Algorithm
   - 소형 LLM으로 비용 절감
   - 알고리즘으로 성능 보장

### 방법론적 통찰
1. **목적함수 설계**: 각 항이 명확한 목적
   - Coverage: 정확도
   - Redundancy: 중복 제거
   - History: 효율성
   - Modality: 균형
   - Cost: 비용

2. **서브모듈러 성질**: 이론적 보장 vs 실용성
   - 이상적: 모든 항이 submodular
   - 현실적: Empirical validation도 OK

3. **Ablation 중요성**: 각 확장의 기여도 분리
   - 논문의 설득력 증가
   - 디버깅 용이

### 실험 설계 교훈
1. **Baseline 선정**: Pure Top-k 추가의 중요성
   - IRI leakage 문제 해결
   - 완전한 ablation study

2. **데이터셋 선택**: 점진적 복잡도 증가
   - HotpotQA (simple) → QReCC (history) → DocVQA (multimodal)

3. **평가 지표**: 다차원 평가
   - 정확도 (Recall, F1)
   - 효율성 (Tokens, Latency)
   - 품질 (Redundancy, Coverage)

---

## 🎓 최종 정리

### 연구의 핵심 가치

**이론적 기여:**
1. SETR을 multi-turn + multimodal로 확장
2. History Overlap, Modality Balance 항 제안
3. 각 확장의 독립적 기여도 검증

**실용적 기여:**
1. 대화형 RAG의 효율성 개선 (token 절감)
2. 멀티모달 QA의 균형잡힌 증거 선택
3. 재현 가능한 오픈소스 구현

**연구 전략의 강점:**
1. 점진적 확장으로 리스크 관리
2. 각 단계가 독립적으로 논문화 가능
3. 기존 연구(SETR)의 자연스러운 확장

### 예상 결과 (최종)

```
Phase 1 (HotpotQA):
  Pure Top-k:      SF Recall = 0.45
  IRI Top-k:       SF Recall = 0.65 (+44%)
  SETR:            SF Recall = 0.71 (+58% total)

Phase 2 (QReCC):
  IRI Top-k:       Accuracy = 0.62
  SETR:            Accuracy = 0.67 (+8%)
  SETR+History:    Accuracy = 0.70 (+13% total)
  Token reduction: 20%

Phase 3 (DocVQA):
  Text-only Top-k:     ANLS = 0.55
  Multimodal Top-k:    ANLS = 0.62
  SETR+History:        ANLS = 0.65
  SETR+History+Modal:  ANLS = 0.70 (+27% total)
  Modality balance:    Entropy increase 35%
```

### Success Probability

**Overall Success**: 85%
- Phase 1: 95% (거의 완료)
- Phase 2: 85% (충분히 가능)
- Phase 3: 65% (도전적이지만 feasible)

**Minimum Success** (Phase 1+2): 95%
**Full Success** (Phase 1+2+3): 70%

---

## 📚 참고 자료

### 핵심 논문
1. **SETR** (LG AI Research, 2025): Set-wise passage selection
2. **Self-RAG** (ICLR 2024): Adaptive retrieval
3. **FL-Greedy** (Lin & Bilmes, ACL 2011): Submodular optimization
4. **MMR** (Carbonell & Goldstein, SIGIR 1998): Diversity ranking

### 데이터셋
1. **HotpotQA** (Yang et al., 2018): Multi-hop QA
2. **QReCC** (Anantha et al., NAACL 2021): Conversational QA
3. **DocVQA** (Mathew et al., WACV 2021): Document VQA
4. **ChartQA** (Masry et al., 2022): Chart QA

### 도구 & 라이브러리
1. **CLIP** (OpenAI): Multimodal embedding
2. **FAISS** (Facebook): Dense search
3. **BM25**: Sparse search
4. **PyTorch**: Deep learning framework

---

**문서 작성**: 2025-10-21 01:04:24
**마지막 업데이트**: 2025-10-21
**작성자**: Research Planning Assistant
**상태**: Ready for execution 🚀
