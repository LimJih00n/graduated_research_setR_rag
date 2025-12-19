# RCS-RAG: Re-rank, Compress, Select for Retrieval-Augmented Generation

**작성일**: 2025-11-22
**상태**: Design Phase
**목표**: RECOMP + DSLR + SetR 통합 알고리즘

---

## 📌 핵심 아이디어

기존 RAG의 세 가지 핵심 기법을 **순차적으로 통합**하여 시너지 효과 창출:

1. **Re-ranking** (DSLR 영감): 문장 단위 정밀 재순위화
2. **Compression** (RECOMP 영감): 선택적 압축으로 효율성 향상
3. **Set Selection** (SetR 개선): 다양성과 커버리지 최적화

### 기존 방법론과의 차이점

| 방법 | Re-rank | Compress | Set Select | 문제점 |
|------|---------|----------|------------|--------|
| **Top-k Ranking** | ✗ | ✗ | ✗ | 중복, 비효율 |
| **RECOMP** | ✗ | ✅ | ✗ | Diversity 부족 |
| **DSLR** | ✅ | (부분적) | ✗ | Coverage 부족 |
| **SetR** | ✗ | ✗ | ✅ | 낮은 Recall |
| **RCS-RAG** | ✅ | ✅ | ✅ | **통합 솔루션** |

---

## 🏗️ 알고리즘 구조

```
Query → IRI Extraction → Candidate Retrieval
                              ↓
         ┌────────────────────────────────────┐
         │  Stage 1: Sentence-Level Re-rank  │
         │  - Document → Sentences            │
         │  - IRI-guided relevance scoring    │
         │  - Supporting Fact prediction      │
         └────────────────────────────────────┘
                              ↓
         ┌────────────────────────────────────┐
         │  Stage 2: Selective Compression    │
         │  - Extractive: Select key sentences│
         │  - Abstractive: Synthesize info    │
         │  - IRI-aware compression           │
         └────────────────────────────────────┘
                              ↓
         ┌────────────────────────────────────┐
         │  Stage 3: Set Selection            │
         │  - Facility Location optimization  │
         │  - Diversity-Coverage balance      │
         │  - Adaptive k selection            │
         └────────────────────────────────────┘
                              ↓
                    Selected Document Set
```

---

## 🔬 Stage 1: Sentence-Level Re-ranking

### 목표
- 문서 내 **각 문장의 중요도** 정확히 평가
- **Supporting Facts 예측** 정밀도 향상

### 알고리즘

```python
def sentence_level_reranking(documents: List[Document], iri: IRI, query: str):
    """
    DSLR-inspired sentence-level re-ranking
    """
    sentence_scores = []

    for doc in documents:
        # 1. 문장 분해
        sentences = split_into_sentences(doc.text)

        for sent_idx, sentence in enumerate(sentences):
            # 2. Multi-signal scoring
            score = compute_sentence_score(
                sentence=sentence,
                iri=iri,
                query=query,
                doc_metadata=doc.metadata,
                position=sent_idx
            )

            sentence_scores.append({
                'doc_id': doc.id,
                'sentence': sentence,
                'score': score,
                'position': sent_idx
            })

    # 3. Global re-ranking
    ranked_sentences = sorted(sentence_scores, key=lambda x: x['score'], reverse=True)

    return ranked_sentences


def compute_sentence_score(sentence, iri, query, doc_metadata, position):
    """
    Multi-signal sentence importance scoring
    """
    # Signal 1: IRI Entity Matching (40%)
    entity_score = 0.0
    for entity in iri.entities:
        if entity.lower() in sentence.lower():
            entity_score += 0.3
        if entity.lower() in doc_metadata.get('title', '').lower():
            entity_score += 0.2  # Title boost

    # Signal 2: Query Relevance (30%)
    query_score = semantic_similarity(sentence, query)  # BM25 or Dense

    # Signal 3: Supporting Fact Prediction (20%)
    sf_score = predict_supporting_fact(
        sentence=sentence,
        query=query,
        entities=iri.entities,
        question_type=iri.query_type
    )

    # Signal 4: Position Bias (10%)
    position_score = position_based_score(position)  # Earlier = higher

    # Combined score
    final_score = (
        0.4 * entity_score +
        0.3 * query_score +
        0.2 * sf_score +
        0.1 * position_score
    )

    return final_score
```

### 핵심 특징
- **Multi-granularity**: Document-level → Sentence-level
- **IRI-guided**: 정보 요구사항에 따라 가중치 조정
- **SF prediction**: HotpotQA 등 multi-hop QA에 특화

---

## 🔬 Stage 2: Selective Compression

### 목표
- **Token 효율성** 극대화 (목표: 50-70% 압축)
- **정보 손실 최소화**

### 두 가지 압축 방식

#### 2.1 Extractive Compression (기본)

```python
def extractive_compression(ranked_sentences, iri: IRI, compression_ratio=0.5):
    """
    RECOMP-inspired extractive compression
    Select top-k% sentences from re-ranked list
    """
    # 1. Top sentences by score
    num_sentences = int(len(ranked_sentences) * compression_ratio)
    top_sentences = ranked_sentences[:num_sentences]

    # 2. Group by document and reorder
    compressed_docs = {}
    for item in top_sentences:
        doc_id = item['doc_id']
        if doc_id not in compressed_docs:
            compressed_docs[doc_id] = []
        compressed_docs[doc_id].append({
            'sentence': item['sentence'],
            'position': item['position'],
            'score': item['score']
        })

    # 3. Reconstruct documents (maintain coherence)
    for doc_id in compressed_docs:
        # Sort by original position for coherence
        compressed_docs[doc_id] = sorted(
            compressed_docs[doc_id],
            key=lambda x: x['position']
        )

    return compressed_docs
```

#### 2.2 Abstractive Compression (Advanced)

```python
def abstractive_compression(ranked_sentences, iri: IRI, max_tokens=150):
    """
    LLM-based abstractive compression
    Synthesize information from multiple sentences
    """
    # Group by IRI aspects
    aspect_groups = group_sentences_by_aspect(ranked_sentences, iri)

    summaries = []
    for aspect, sentences in aspect_groups.items():
        # Generate aspect-focused summary
        prompt = f"""
        Summarize the following sentences to answer: "{aspect}"

        Sentences:
        {format_sentences(sentences[:5])}

        Summary (max {max_tokens} tokens):
        """

        summary = llm_generate(prompt, max_tokens=max_tokens)
        summaries.append({
            'aspect': aspect,
            'summary': summary,
            'source_docs': get_source_docs(sentences)
        })

    return summaries
```

### 압축 전략 선택

```python
def adaptive_compression_strategy(iri: IRI, num_candidates: int):
    """
    Choose compression strategy based on task characteristics
    """
    # Multi-hop QA: Extractive (정확성 우선)
    if iri.query_type in ['bridge', 'comparison', 'multi_hop']:
        return 'extractive', 0.4  # 40% compression

    # Factoid QA: Abstractive (효율성 우선)
    elif iri.query_type in ['factoid', 'simple']:
        return 'abstractive', 0.3  # 30% compression

    # Long-form QA: Hybrid
    else:
        return 'hybrid', 0.5
```

---

## 🔬 Stage 3: Set Selection

### 목표
- Compressed documents에서 **최적 부분집합** 선택
- **Diversity**와 **Coverage** 균형

### 개선된 Facility Location

```python
def set_selection_on_compressed(compressed_docs, iri: IRI, k: int):
    """
    Set selection on compressed documents
    Enhanced FL with compression-aware scoring
    """
    # 1. Convert compressed docs to facilities
    facilities = []
    for doc_id, doc_data in compressed_docs.items():
        facility = create_facility(
            doc_id=doc_id,
            content=reconstruct_text(doc_data),
            original_scores=doc_data,
            iri=iri
        )
        facilities.append(facility)

    # 2. Facility Location with enhanced objective
    selected_set = set()
    clients = iri_to_clients(iri)  # IRI aspects as clients

    for _ in range(k):
        best_facility = None
        best_gain = -float('inf')

        for facility in facilities:
            if facility in selected_set:
                continue

            # Marginal gain with compression awareness
            gain = compute_marginal_gain_compressed(
                facility=facility,
                current_set=selected_set,
                clients=clients,
                compression_quality=facility.compression_quality
            )

            if gain > best_gain:
                best_gain = gain
                best_facility = facility

        if best_gain > adaptive_threshold:
            selected_set.add(best_facility)
        else:
            break  # Early stopping

    return selected_set


def compute_marginal_gain_compressed(facility, current_set, clients, compression_quality):
    """
    Enhanced marginal gain with compression quality factor
    """
    # Standard FL gain
    coverage_gain = compute_coverage_gain(facility, current_set, clients)
    diversity_penalty = compute_diversity_penalty(facility, current_set)

    # NEW: Compression quality bonus
    # 압축 품질이 높으면 보너스 (정보 밀도 높음)
    compression_bonus = compression_quality * 0.2

    # NEW: Information density reward
    # Token당 정보량이 높으면 보너스
    density_score = facility.num_entities / max(facility.token_count, 1)
    density_bonus = density_score * 0.15

    total_gain = (
        coverage_gain +
        compression_bonus +
        density_bonus -
        diversity_penalty
    )

    return total_gain
```

---

## 🎯 핵심 혁신 포인트

### 1. Multi-Granularity Processing
```
Document Level → Sentence Level → Compressed Level → Set Level
```
각 레벨에서 최적화하여 누적 효과

### 2. IRI-Guided Pipeline
모든 단계에서 **Information Requirements** 활용:
- Re-ranking: IRI entities로 문장 평가
- Compression: IRI aspects별로 압축
- Selection: IRI clients로 FL 수행

### 3. Compression-Aware Set Selection
압축된 문서의 **정보 밀도**를 고려한 선택:
- 높은 압축률 + 높은 품질 = 선호
- Token 효율성과 정보량의 trade-off 최적화

### 4. Adaptive Strategy
```python
if multi_hop_qa:
    compression = 'extractive'  # 정확성
    selection_threshold = 0.7   # 엄격
elif factoid_qa:
    compression = 'abstractive' # 효율성
    selection_threshold = 0.5   # 완화
```

---

## 📊 예상 성능 향상

### Before (SetR 단독)
| 메트릭 | 값 | 문제점 |
|--------|-----|--------|
| SF Recall | 30-35% | 낮은 recall |
| Avg Tokens | 2,500 | 비효율적 |
| F1 Score | 0.68 | 보통 |
| Diversity | 0.55 | 보통 |

### After (RCS-RAG)
| 메트릭 | 목표 | 개선율 |
|--------|------|--------|
| SF Recall | **60-70%** | +100% |
| Avg Tokens | **1,000-1,500** | **-50%** |
| F1 Score | **0.75-0.80** | +10-15% |
| Diversity | **0.70** | +27% |
| Avg Docs | **3-4개** | -20% |

### 개선 메커니즘
1. **Re-ranking**: SF Recall +30% (문장 단위 정밀 평가)
2. **Compression**: Token -50% (선택적 압축)
3. **Set Selection**: Diversity +27% (FL 최적화)

---

## 🧪 실험 계획

### Phase 1: Component Testing (1-2주)
1. Stage 1 구현 및 테스트
   - Sentence-level re-ranking 정확도
   - SF prediction 성능
2. Stage 2 구현 및 테스트
   - Extractive compression 품질
   - Abstractive compression 비교
3. Stage 3 통합
   - Compression-aware FL

### Phase 2: End-to-End Evaluation (1-2주)
1. **HotpotQA**: Multi-hop reasoning
2. **MuSiQue**: Complex multi-hop
3. **ASQA**: Long-form QA
4. **NQ**: Factoid QA

### Phase 3: Ablation Study (1주)
- RCS vs RC vs RS vs CS
- Extractive vs Abstractive compression
- Different compression ratios (30%, 50%, 70%)

---

## 💻 구현 로드맵

### Week 1-2: Core Components
```python
# New modules to implement
src/sentence_reranker.py         # Stage 1
src/selective_compressor.py      # Stage 2
src/fl_compression_aware.py      # Stage 3
src/rcs_pipeline.py              # Integration
```

### Week 3: Integration
```python
# Modify existing
src/unified_optimizer.py         # Add 'rcs' method
src/config.py                    # RCS config
```

### Week 4: Experiments
```bash
python experiment_rcs_rag.py --dataset hotpotqa --method rcs
python experiment_rcs_rag.py --dataset musique --method rcs
python experiment_rcs_rag.py --ablation  # Ablation study
```

---

## 📝 논문 기여도 (Contribution)

### 1. 새로운 통합 프레임워크
> "We propose RCS-RAG, a novel three-stage framework that integrates re-ranking, compression, and set selection for retrieval-augmented generation."

### 2. Compression-Aware Set Selection
> "Unlike existing methods, our approach considers compression quality in set selection, optimizing for information density rather than raw document count."

### 3. Multi-Granularity Optimization
> "By operating at multiple granularities (document → sentence → compressed → set), RCS-RAG achieves superior performance with 50% fewer tokens."

### 4. 실험적 검증
- HotpotQA: SF Recall +100%, Token -50%
- MuSiQue: F1 +15%
- ASQA: Comprehensive answer quality +20%

---

## 🔗 관련 연구 비교

| Method | Year | Re-rank | Compress | Select | Limitation |
|--------|------|---------|----------|--------|------------|
| **Top-k** | - | ✗ | ✗ | ✗ | Redundancy |
| **RECOMP** | 2024 | ✗ | ✅ | ✗ | No diversity |
| **DSLR** | 2024 | ✅ | (Partial) | ✗ | No coverage optimization |
| **SetR** | 2024 | ✗ | ✗ | ✅ | Low recall, inefficient |
| **RCS-RAG** | 2025 | ✅ | ✅ | ✅ | **Unified solution** |

---

## 📚 References

1. **RECOMP**: Xu et al., "RECOMP: Improving Retrieval-Augmented LMs with Context Compression and Selective Augmentation", ICLR 2024
2. **DSLR**: Hwang et al., "DSLR: Document Refinement with Sentence-Level Re-ranking and Reconstruction to Enhance Retrieval-Augmented Generation", ACL 2024 Workshop
3. **SetR**: "Shifting from Ranking to Set Selection for Retrieval Augmented Generation", 2024

---

## ✅ Next Steps

1. **Implement Stage 1**: Sentence-level re-ranking with SF prediction
2. **Implement Stage 2**: Extractive compression first, then abstractive
3. **Modify Stage 3**: Add compression-awareness to FL
4. **Integration**: Build RCS pipeline
5. **Experiments**: Run on HotpotQA, MuSiQue, ASQA
6. **Paper Writing**: Document results and contributions

---

**Status**: Design Complete ✅
**Ready for Implementation**: Yes
**Estimated Timeline**: 4-6 weeks
**Expected Impact**: High (novel integration, significant improvements)
