# 연구 방향 전환: FL Greedy → SETR 방식

**날짜**: 2025-10-20
**상태**: 🔄 Research Direction Pivot

---

## 🚨 문제 인식

### 현재 접근법의 한계
- **FL Greedy 파라미터 튜닝**: relevance_weight 0.7 → 3.0
- **Ad-hoc**: 왜 3.0이 최적인지 근거 없음
- **Non-generalizable**: 데이터셋마다 재튜닝 필요
- **결과**: Set Selection이 1개만 선택 (k=5일 때 3개 기대)

### 근본 원인
1. **Coverage 계산이 실제 정보 요구사항과 무관**
   - IRI entities가 supporting facts와 correlation 낮음
   - Benefit matrix B가 단순 cosine similarity

2. **Hand-crafted weights의 한계**
   ```python
   objective_weights = {
       'coverage': 0.4,   # 왜 0.4?
       'redundancy': 0.2,  # 왜 0.2?
       'cost': 0.25       # 왜 0.25?
   }
   ```

3. **LLM 시대에 outdated한 접근**
   - 2025년에 hand-crafted features는 시대착오적

---

## 📄 SETR 논문의 핵심 인사이트

**논문**: "Shifting from Ranking to Set Selection for RAG" (LG AI Research, 2025)

### Key Contributions

#### 1. Information Requirement Identification (IRI)
```
Step 1: Query 분석
  Input: "Were Scott Derrickson and Ed Wood of the same nationality?"
  Output: Requirements = [
    "Scott Derrickson의 국적",
    "Ed Wood의 국적",
    "두 국적 비교"
  ]

Step 2: Requirement별 Passage 찾기
  Req1 → [Doc A: "Scott Derrickson is American"]
  Req2 → [Doc C: "Ed Wood was American"]
  Req3 → [Doc E: "nationality comparison"]

Step 3: Optimal Set 선택
  Selected: [Doc A, Doc C] (2개)
  - Coverage: 100% (모든 requirement 만족)
  - Redundancy: 0% (중복 없음)
```

#### 2. CoT Reasoning
```python
# SETR Prompt
"""
Step 1. Please list up the information requirements to answer the query.
Step 2. For each requirement in Step 1, find the passages that have the information.
Step 3. Choose the passages that mostly cover clear and diverse information.
"""
```

#### 3. Distillation
- **Teacher**: GPT-4o (zero-shot)
- **Student**: Llama-3.1-8B-Instruct
- **Data**: MS MARCO v1 40K questions

### 결과 (HotpotQA)

| Method | EM | F1 | Avg Docs | Token 절감 |
|--------|----|----|----------|-----------|
| Top-k (k=5) | 32.48 | 33.24 | 5.0 | - |
| RankGPT | 33.85 | 34.45 | 5.0 | - |
| **SETR-CoT & IRI** | **36.62** | **38.11** | **2.91** | **53%** |

**핵심**:
- ✅ **더 적은 문서** (2.91 vs 5)
- ✅ **더 높은 정확도** (+3% EM)
- ✅ **Parameter-free** (LLM이 자동 판단)

---

## 🎯 새로운 연구 방향

### Plan A: SETR 방식 전면 채택 ⭐⭐⭐⭐⭐

#### Phase 1: IRI Extractor 구현
```python
class IRI2025Extractor:
    """CoT-based Information Requirement Identification"""

    def extract_with_cot(self, query: str) -> List[str]:
        prompt = f"""
        Analyze this query and identify information requirements:

        Query: {query}

        Step 1: What information is needed to answer this query?
        List each requirement clearly.

        Let's think step by step.
        """

        response = self.llm.generate(prompt)
        requirements = self.parse_requirements(response)
        return requirements
```

#### Phase 2: Requirement-based Selection
```python
class SETRSelector:
    def select(self, query, candidates, k):
        # Step 1: Extract requirements
        requirements = self.iri_extractor.extract_with_cot(query)

        # Step 2: Find passages for each requirement
        req_to_passages = {}
        for req in requirements:
            relevant_docs = self.find_passages_for_requirement(
                req, candidates
            )
            req_to_passages[req] = relevant_docs

        # Step 3: Select optimal set
        selected = self.select_covering_set(req_to_passages, k)

        return selected
```

#### Phase 3: Distillation (SETR 논문과 동일)
```python
# Teacher: GPT-4o
teacher_labels = []
for query, candidates in training_data:
    selected = gpt4o.select_with_cot(query, candidates)
    teacher_labels.append({
        'query': query,
        'candidates': candidates,
        'requirements': selected.requirements,
        'selected_docs': selected.docs,
        'reasoning': selected.cot_trace
    })

# Student: Llama-3.1-8B-Instruct
student = Llama31_8B.finetune(
    data=teacher_labels,
    epochs=5,
    batch_size=512,
    lr=5e-6
)
```

### Plan B: Hybrid Approach (FL + IRI)

```python
class HybridSelector:
    """FL Greedy + SETR IRI"""

    def select(self, query, candidates, k):
        # 1. SETR-style IRI
        requirements = self.extract_iri_with_cot(query)

        # 2. Convert to FL "clients"
        clients = []
        for req in requirements:
            client = Client(
                aspect_id=req.id,
                demand=self.encode_requirement(req),
                importance=req.importance  # LLM이 판단
            )
            clients.append(client)

        # 3. FL Greedy (no hand-crafted weights)
        facilities = self.candidates_to_facilities(candidates)
        selected = self.fl_greedy.solve(facilities, clients, k)

        return selected
```

**장점**:
- FL Greedy의 이론적 보장 유지
- IRI로 더 정확한 clients 생성
- Hand-crafted weights 제거

### Plan C: RL-based (기존 계획) - **비추천**

**문제점**:
- SETR가 이미 더 간단하고 효과적
- RL training 복잡도 높음
- Explainability 낮음

---

## 📊 실험 계획 (Plan A 기준)

### Experiment 1: IRI Quality 검증
```python
# 1. HotpotQA 10 samples로 IRI 추출
queries = load_hotpotqa_dev()[:10]

for q in queries:
    # Ground truth: supporting_facts titles
    gold_requirements = extract_from_supporting_facts(q)

    # Predicted: CoT-based IRI
    pred_requirements = iri_extractor.extract_with_cot(q.question)

    # Evaluate
    precision, recall, f1 = evaluate_iri(pred_requirements, gold_requirements)
```

**Success Criteria**:
- IRI Recall > 80% (most requirements identified)
- IRI Precision > 70% (few false positives)

### Experiment 2: SETR-style Selection
```python
# 2. Implement SETR prompt
setr_prompt = """
I will provide you with {num} passages.
Select passages based on their relevance to: {query}

{context}

Step 1. List information requirements to answer the query.
Step 2. For each requirement, find passages that contain it.
Step 3. Select passages that collectively cover all requirements.

### Final Selection: [indices]
"""

# 3. Test with GPT-4o (teacher)
results = []
for q in queries[:10]:
    selected = gpt4o.select(q.question, q.candidates, prompt=setr_prompt)
    results.append(selected)

# Analyze
avg_docs = mean([len(r.selected) for r in results])
avg_recall = mean([r.supporting_fact_recall for r in results])
```

**Expected**:
- Avg docs: 2-4 (vs FL Greedy's 1)
- Supporting fact recall: > 50% (vs FL Greedy's 0%)

### Experiment 3: Distillation (if Exp2 succeeds)
```python
# 4. Generate teacher labels (40K from MS MARCO or HotpotQA train)
teacher_data = generate_labels_with_gpt4o(
    queries=hotpotqa_train[:40000],
    prompt=setr_prompt
)

# 5. Finetune Llama-3.1-8B-Instruct
student = Llama31_8B.finetune(
    data=teacher_data,
    epochs=5,
    batch_size=512,
    optimizer='AdamW',
    lr=5e-6
)

# 6. Evaluate student
student_results = student.evaluate(hotpotqa_dev)
```

**Success Criteria**:
- Student EM ≥ 35 (SETR 논문: 36.62)
- Student Avg Docs ≤ 3 (SETR 논문: 2.91)

---

## 🔄 Immediate Action Items

### Week 1: IRI 구현 및 검증
- [ ] IRI Extractor 구현 (CoT 기반)
- [ ] HotpotQA 10 samples로 IRI quality 검증
- [ ] Gold requirements와 비교 (Precision/Recall)

### Week 2: SETR Prompt 실험
- [ ] SETR-style prompt 작성
- [ ] GPT-4o로 10 samples 테스트
- [ ] FL Greedy와 비교 (문서 수, recall)

### Week 3: Teacher Labels 생성
- [ ] GPT-4o로 40K labels 생성 (or use existing if available)
- [ ] Data quality 검증
- [ ] Train/Dev split

### Week 4: Student Distillation
- [ ] Llama-3.1-8B-Instruct finetuning
- [ ] HotpotQA dev set 평가
- [ ] 논문 결과와 비교

---

## 💰 예상 비용

### GPT-4o API Cost (Teacher Labels)
```
40K queries × 20 passages × 2 iterations
= ~1.6M tokens input + ~400K tokens output
≈ $50-100 (depending on pricing)
```

**절약 방법**:
- HotpotQA train set에서 일부만 사용 (10K)
- MS MARCO labels 재사용 (if compatible)
- GPT-4o-mini 사용 (더 저렴)

### Compute Cost (Finetuning)
```
Llama-3.1-8B-Instruct
- 16× A100 GPUs × 5 epochs
- ~12-24 hours
- 클라우드: $200-400
```

---

## 📚 관련 논문들 (papers/ 폴더)

### 읽어야 할 논문들:

1. ✅ **SETR (Shifting from Ranking to Set Selection)**
   - 이미 읽음
   - 핵심: IRI + CoT + Distillation

2. 🔄 **Self-Routing RAG**
   - Selective retrieval with knowledge verbalization
   - 아마 비슷한 접근법일 것

3. 🔄 **QA-Dragon**
   - Query-Aware Dynamic RAG System
   - Dynamic selection 방법론

4. 🔄 **Fast or Better**
   - Balancing Accuracy and Cost in RAG
   - Efficiency와 quality trade-off

---

## 🎓 논문 기여도 (Updated)

### 기존 계획 (FL Greedy + RL):
- ❌ 이미 SETR가 더 좋은 방법 제시
- ❌ Parameter tuning은 기여도 낮음
- ❌ Novelty 부족

### 새로운 방향 (SETR + α):

#### Option 1: SETR 재현 + 개선
- SETR를 HotpotQA, MuSiQue에 정확히 재현
- **추가 기여**: Multimodal 확장 (이미지, 테이블 포함 IRI)

#### Option 2: SETR + Knowledge Graph
- IRI를 Knowledge Graph로 구조화
- Graph-based selection

#### Option 3: SETR + Adaptive k
- SETR는 k를 adaptive하게 선택
- 우리: k 선택을 더 명시적으로 모델링

---

## ⚠️ 리스크 평가

### High Risk: 방향 전환
- **시간**: 2-3주 소요
- **불확실성**: SETR 재현 성공 여부
- **비용**: GPT-4o API + GPU

### Mitigation:
1. **Quick validation first** (10 samples)
   - IRI quality 검증 (1-2일)
   - GPT-4o selection 테스트 (1일)
   - 성공하면 full-scale, 실패하면 pivot back

2. **Fallback plan**:
   - SETR 실패 시 → Hybrid approach (FL + IRI)
   - Hybrid도 실패 → 기존 FL Greedy 유지

---

## 🎯 결론

### 사용자 지적이 100% 맞음:
1. ✅ 파라미터 튜닝은 비효율적
2. ✅ 근본적 접근법 재검토 필요
3. ✅ SETR 논문이 이미 더 좋은 방법 제시

### 권장 Action:
1. **Immediate**: IRI Extractor 구현 (1주)
2. **Week 2**: SETR prompt 실험 (GPT-4o)
3. **Week 3-4**: Distillation (if successful)

### Expected Outcome:
- ✅ Set Selection이 2-4개 문서 선택 (현재: 1개)
- ✅ Supporting Fact Recall > 50% (현재: 0%)
- ✅ Parameter-free, generalizable approach
- ✅ 논문 기여도: SETR 재현 + Multimodal 확장

---

**작성 시각**: 2025-10-20
**우선순위**: 🔥 CRITICAL - Research Direction Change
**다음 단계**: IRI Extractor 구현 시작
