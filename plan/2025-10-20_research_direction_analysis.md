# 연구 방향 분석 및 제안

**작성일**: 2025-10-20
**작성자**: Claude AI Assistant
**상태**: 🎯 Strategic Analysis Complete

---

## 🔬 현재 연구 상태 종합 분석

### 📊 핵심 발견사항

#### 1. **FL Greedy 접근법의 구조적 한계**
- **Ad-hoc parameter tuning**: relevance_weight를 0.7 → 3.0으로 임의 조정
- **일반화 불가능**: 데이터셋마다 파라미터 재조정 필요
- **선택 실패**: k=5일 때 1개만 선택 (기대: 3개)
- **근본 원인**: IRI entities와 actual supporting facts 간 약한 상관관계
- **Hand-crafted weights의 비과학성**: coverage 0.4, redundancy 0.2, cost 0.25 - 왜?

#### 2. **SETR 논문의 Paradigm Shift**
LG AI Research의 SETR (2025)가 제시한 혁신적 접근:
- **LLM-native 방식**: CoT reasoning으로 information requirements 자동 식별
- **Parameter-free**: 수동 튜닝 완전 제거
- **우수한 성능**: HotpotQA에서 36.62% EM (vs Top-k 32.48%, +4%)
- **극적인 효율성**: 평균 2.91개 문서로 53% 토큰 절감
- **Distillation 성공**: GPT-4o → Llama-3.1-8B로 지식 전이

#### 3. **현재 실험의 교훈**
- HotpotQA Quick Test: Set Selection이 1개만 선택하는 병리적 현상
- Parameter tuning의 무의미함: 3.0이 최적인 이유 설명 불가
- Multi-stage retrieval: HotpotQA에서는 과잉 (단순 검색으로도 90% recall)

---

## 🎯 연구 방향 제안: 3개 플랜

### **Plan A: SETR 재현 및 혁신적 확장 (강력 추천) ⭐⭐⭐⭐⭐**

#### 핵심 전략
"Don't fight the future, embrace and extend it"

#### Phase 1: SETR Core 충실 재현 (1-2주)
```python
class SETRSelector:
    """Faithful reproduction of SETR paper"""

    def select_with_cot(self, query: str, candidates: List[Document]) -> List[Document]:
        prompt = f"""
        Query: {query}
        Candidates: {[doc.text for doc in candidates]}

        Step 1: List information requirements to answer the query
        Step 2: For each requirement, find passages containing it
        Step 3: Select minimal set covering all requirements

        Think step by step and output selected indices.
        """

        response = self.llm.generate(prompt)
        return self.parse_selection(response)
```

**검증 메트릭**:
- IRI Precision/Recall vs gold supporting facts
- Selection size distribution
- Coverage completeness

#### Phase 2: 독창적 확장 - Multimodal RAG (3-4주)

**핵심 혁신: Visual & Structured Information Requirements**

```python
class MultimodalSETR:
    """Our novel contribution: Beyond text"""

    def extract_multimodal_requirements(self, query: str) -> Dict[str, List[str]]:
        return {
            'textual': self.extract_text_requirements(query),
            'visual': self.extract_visual_requirements(query),    # 새로운!
            'tabular': self.extract_table_requirements(query),    # 새로운!
            'temporal': self.extract_temporal_requirements(query) # 새로운!
        }

    def select_cross_modal(self, requirements, candidates):
        """Select documents across different modalities"""
        # Text documents for textual requirements
        # Images/figures for visual requirements
        # Tables for structured data requirements
        # Timeline data for temporal requirements
        pass
```

**구체적 예시**:
- Query: "Compare the GDP growth of Asian countries in 2023"
- Visual requirement: GDP growth charts
- Tabular requirement: Economic data tables
- Temporal requirement: 2023-specific data

#### Phase 3: Efficient Distillation (2주)

```python
# Teacher: GPT-4o generates gold labels
teacher_data = []
for query, candidates in tqdm(training_queries[:40000]):
    selection = gpt4o.select_with_cot(query, candidates)
    teacher_data.append({
        'query': query,
        'candidates': candidates,
        'selected_indices': selection.indices,
        'reasoning_trace': selection.cot_trace,
        'requirements': selection.requirements
    })

# Student: Llama-3.1-8B learns the pattern
student = train_student_model(
    base_model="meta-llama/Llama-3.1-8B-Instruct",
    training_data=teacher_data,
    learning_rate=5e-6,
    epochs=5
)
```

---

### **Plan B: Hybrid Approach - Best of Both Worlds ⭐⭐⭐**

#### 핵심 아이디어
FL Greedy의 이론적 보장 + SETR의 실용적 효과

```python
class HybridSelector:
    """Combines FL theory with LLM intelligence"""

    def select(self, query: str, candidates: List[Document], k: int):
        # Step 1: LLM이 requirements 추출 (SETR style)
        requirements = self.extract_requirements_with_llm(query)

        # Step 2: Requirements를 FL clients로 변환
        clients = []
        for req in requirements:
            client = FLClient(
                demand=self.encode_requirement(req),
                importance=req.importance  # LLM이 판단한 중요도
            )
            clients.append(client)

        # Step 3: FL Greedy 실행 (이론적 보장)
        facilities = self.documents_to_facilities(candidates)
        selected = self.fl_greedy.solve(facilities, clients, k)

        return selected
```

**장점**:
- ✅ (1-1/e) approximation guarantee 유지
- ✅ LLM의 semantic understanding 활용
- ✅ 기존 코드베이스 최대한 재활용

**단점**:
- ❌ 여전히 복잡한 구조
- ❌ SETR 대비 성능 이득 불확실

---

### **Plan C: FL Greedy 개선 (비추천) ⭐**

계속 parameter tuning하며 점진적 개선

**문제점**:
- 근본적 한계 해결 불가
- SETR 논문이 이미 더 나은 solution 제시
- 2025년 연구로서 novelty 부족

---

## 📈 즉시 실행 가능한 실험 계획

### Week 1: Quick Validation (높은 우선순위)

#### Day 1-2: IRI Quality 검증
```python
# test_iri_quality.py
def test_iri_extraction():
    # HotpotQA 10 samples
    for sample in hotpotqa_dev[:10]:
        gold_requirements = extract_from_supporting_facts(sample)

        # Method 1: Current IRI Extractor
        current_iri = iri_extractor.extract(sample.question)

        # Method 2: SETR-style CoT
        setr_iri = extract_with_cot(sample.question)

        # Compare
        print(f"Current P/R: {evaluate(current_iri, gold_requirements)}")
        print(f"SETR P/R: {evaluate(setr_iri, gold_requirements)}")
```

**Success Criteria**:
- SETR IRI Recall > 80%
- SETR IRI Precision > 70%

#### Day 3-4: Selection Quality 검증
```python
# test_setr_selection.py
def test_selection():
    for sample in hotpotqa_dev[:10]:
        candidates = retrieve_top_100(sample.question)

        # Baseline
        topk = candidates[:5]

        # SETR selection
        setr_selected = gpt4o.select_with_setr_prompt(
            sample.question,
            candidates
        )

        # Compare
        print(f"Top-k: {len(topk)} docs, Recall: {compute_recall(topk)}")
        print(f"SETR: {len(setr_selected)} docs, Recall: {compute_recall(setr_selected)}")
```

**Expected Results**:
- SETR selects 2-4 documents (vs FL Greedy's 1)
- Supporting fact recall > 50% (vs FL Greedy's 0%)

### Week 2-3: Full Implementation

#### Core Components
1. **IRI Extractor v2**: CoT-based requirement extraction
2. **Multimodal Handler**: Image/Table requirement processing
3. **Selection Engine**: SETR prompt engineering
4. **Evaluation Suite**: Comprehensive metrics

#### Experiments
- HotpotQA: 1000 samples (baseline dataset)
- MuSiQue: 1000 samples (complex multi-hop)
- MMCoQA: 500 samples (multimodal queries)

---

## 💰 리소스 및 예산 계획

### API Costs
```
GPT-4o Usage:
- Training data generation: 40K queries
- Input: ~1.6M tokens ($16)
- Output: ~400K tokens ($20)
- Total: ~$40-50

Alternative: GPT-4o-mini
- 60% cost reduction
- Slightly lower quality
```

### Compute Resources
```
Llama-3.1-8B Finetuning:
- Option 1: Cloud (AWS/GCP)
  - 16× A100 GPUs
  - 24 hours
  - Cost: $200-400

- Option 2: Colab Pro+
  - $50/month
  - Slower but affordable

- Option 3: University Cluster
  - Free if available
```

---

## 🎓 논문 전략

### Title Options
1. "From Ranking to Reasoning: Multimodal Set Selection for RAG"
2. "Beyond Text: Cross-Modal Information Requirements for RAG"
3. "Efficient and Interpretable Document Selection via Chain-of-Thought"

### Core Contributions
1. **Reproduction**: SETR 방법론 검증 및 분석
2. **Extension**: Multimodal information requirements
3. **Innovation**: Cross-modal selection algorithm
4. **Evaluation**: 3개 데이터셋, 다양한 modalities

### Experimental Setup
```
Datasets:
- HotpotQA (text, 2-hop)
- MuSiQue (text, 2-4 hop)
- MMCoQA (multimodal, conversational)

Baselines:
- Top-k selection
- FL Greedy (current)
- SETR (reproduction)
- Ours (SETR + Multimodal)

Metrics:
- Answer Quality (EM, F1)
- Efficiency (tokens, latency)
- Selection Quality (precision, recall)
- Diversity (coverage, redundancy)
```

---

## 🚀 차별화 포인트

### 1. **Multimodal Innovation** (최고 우선순위)
- 현재 SETR: 텍스트만 처리
- 우리: 텍스트 + 이미지 + 테이블 + 시계열
- Real-world application에 더 적합

### 2. **Interpretability**
- CoT reasoning trace 시각화
- Requirement-document alignment matrix
- User-friendly explanation generation

### 3. **Adaptive Selection**
```python
class AdaptiveSETR:
    def determine_k(self, query_complexity: float) -> int:
        """Dynamically determine optimal k"""
        if query_complexity < 0.3:
            return 2  # Simple queries
        elif query_complexity < 0.7:
            return 4  # Medium queries
        else:
            return 6  # Complex queries
```

### 4. **Production-Ready**
- Latency optimization
- Caching strategies
- Batch processing
- Cost-benefit analysis

---

## ⚡ 즉시 시작할 Action Items

### Today (2025-10-20)
- [ ] SETR 논문 정독 (2시간)
- [ ] CoT prompt 초안 작성 (1시간)
- [ ] 실험 코드 구조 설계 (1시간)

### Tomorrow (2025-10-21)
- [ ] IRI Extractor v2 구현
- [ ] 10 samples quick test
- [ ] 결과 분석 및 문서화

### This Week
- [ ] SETR selection 구현
- [ ] Multimodal handler 프로토타입
- [ ] 100 samples 실험

### Next Week
- [ ] Full implementation
- [ ] 1000 samples 실험
- [ ] 논문 초안 작성 시작

---

## 🎯 최종 권장사항

### 강력 추천: Plan A (SETR + Multimodal Extension)

**이유**:
1. ✅ **시대정신**: 2025년은 LLM의 시대, hand-crafted features는 outdated
2. ✅ **검증된 방법**: SETR 논문이 이미 효과 입증
3. ✅ **독창성 확보**: Multimodal extension으로 차별화
4. ✅ **실용성**: Parameter tuning 불필요, production-ready
5. ✅ **논문 가치**: Clear contribution, strong baseline

**Risk Mitigation**:
- Quick validation으로 1주 내 feasibility 확인
- 실패 시 Plan B (Hybrid)로 즉시 전환 가능
- 기존 코드베이스 보존하며 병행 개발

---

## 📝 결론

현재 FL Greedy 접근법은 구조적 한계에 도달했습니다. Parameter tuning으로는 근본 문제를 해결할 수 없으며, SETR가 제시한 LLM-native 접근법이 명백히 우수합니다.

**핵심 메시지**:
> "The future of RAG is not in optimizing hand-crafted features, but in leveraging LLMs' inherent understanding of information requirements."

SETR 재현 및 Multimodal 확장을 통해:
- 학술적 기여도 확보
- 실용적 가치 창출
- 미래 지향적 연구 방향 설정

이것이 2025년 RAG 연구의 올바른 방향입니다.

---

**작성 완료**: 2025-10-20
**다음 체크포인트**: 2025-10-21 (Quick validation 결과)