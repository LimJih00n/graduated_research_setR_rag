# Document Selection Algorithm Implementations

This document describes all document selection algorithms implemented in this project.

---

## 1. Baseline Methods

### 1.1 Top-K (Relevance Only)
**File**: `experiment_multihop_rag.py:run_top_k()`

**Algorithm**:
```
Input: documents D, k
Output: top k documents by relevance

1. Sort D by relevance_score (BM25/retriever score)
2. Return D[:k]
```

**Complexity**: O(n log n) for sorting

**When to use**: Simple baseline, works well when all gold documents have high relevance.

---

### 1.2 Top-K Rerank
**File**: `experiment_multihop_rag.py:run_top_k_rerank()`

**Algorithm**:
```
Input: documents D, query Q, IRI, k
Output: reranked top k documents

1. For each document d in D:
   - Split into sentences
   - Score each sentence: entity_overlap + query_similarity
   - doc_score = 0.7 * max(sent_scores) + 0.3 * mean(sent_scores)
2. Sort D by doc_score
3. Return D[:k]
```

**Key insight**: Sentence-level scoring captures fine-grained relevance.

**Best for**: Stable performance across all datasets.

---

## 2. Coverage-Based Methods

### 2.1 FL Greedy (Facility Location)
**File**: `src/fl_greedy.py:FacilityLocationGreedy`

**Mathematical Formulation**:
```
max F(S) = Σ_j∈C max_{i∈S} b_ij - Σ_{i∈S} f_i

where:
- C: clients (query aspects from IRI)
- S: facilities (selected documents)
- b_ij: benefit = similarity(doc_i, aspect_j)
- f_i: opening cost = document token length
```

**Algorithm**:
```
Input: documents D, IRI, k
Output: selected set S

1. Create facilities from documents (with embeddings)
2. Extract clients from IRI (entities, attributes, operations)
3. Compute benefit matrix B[i,j] = similarity(doc_i, aspect_j)
4. Greedy selection with lazy evaluation:
   While |S| < k and marginal_gain > threshold:
     - Select doc with highest marginal gain
     - Update coverage of clients
5. Return S
```

**Parameters**:
- `sigma = 0.5`: RBF kernel bandwidth
- `alpha = 0.3`: Redundancy decay factor
- `diversity_weight = 0.25`: Diversity penalty

**Best for**: General multi-hop QA (highest overall EM 52.4%)

---

### 2.2 Simple ICAS (Information Coverage Adaptive Selection)
**File**: `src/iri_coverage_selector.py:SimpleRFICAS`

**Algorithm**:
```
Input: documents D, IRI, query Q, k
Output: selected set S

1. Extract requirements from IRI (entities, attributes, query keywords)
2. Initialize covered_items = {}
3. Greedy selection:
   For each round until |S| = k:
     For each candidate doc d:
       - relevance = d.relevance_score
       - marginal_coverage = |new_items_covered| / |requirements|
       - score = 0.5 * relevance + 0.5 * marginal_coverage
     Select doc with highest score
     Update covered_items
     Early stop if: new_coverage == 0 AND score < 0.3
4. Return S
```

**Key insight**: Simple scoring (0.5/0.5 balance) generalizes better than complex heuristics.

**Best for**: Token efficiency (60% reduction), HotpotQA k=5

**Limitation**: Poor on complex multi-hop (MuSiQue)

---

### 2.3 RF-ICAS v3 (Relevance-First ICAS)
**File**: `src/iri_coverage_selector.py:RelevanceFirstICAS`

**Algorithm**:
```
Input: documents D, IRI, query Q, k
Output: selected set S

1. Extract requirements from IRI
2. Early stop conditions (multiple heuristics):
   - Coverage >= 95%
   - 2 consecutive docs with no new info AND coverage >= 70%
   - Relevance < 0.3 AND coverage >= 80%
3. Score = 0.4 * relevance + 0.4 * coverage + 0.2 * marginal_gain
4. Greedy selection with early stopping
```

**Limitation**: Overfits to HotpotQA, poor generalization.

---

## 3. Diversity-Based Methods

### 3.1 RDS (Relevance-Diversity Selection)
**File**: `src/rds_selector.py:RelevanceDiversitySelector`

**Algorithm**:
```
Input: documents D, query Q, k
Output: selected set S

1. Compute document embeddings
2. For each doc d:
   - relevance = reranker_score(d)
   - diversity = 1 - max_similarity(d, S)
   - score = α * relevance + β * diversity
   where α=0.6, β=0.4
3. Greedy selection maximizing score
```

**Key insight**: Avoid redundancy by penalizing similar documents.

**Best for**: Queries with diverse aspects.

---

### 3.2 RGSS (Recall-Guided Submodular Selection)
**File**: `src/rgss_selector.py:RecallGuidedSubmodularSelector`

**Two-Phase Algorithm**:
```
Phase 1: Coverage Guarantee
  - Identify query entities and bridge entities
  - Select minimum set to cover all entities
  - Prioritize high-relevance documents

Phase 2: Submodular Refinement
  - f(S) = α·Relevance + β·Coverage + γ·Diversity
  - α=0.35, β=0.45, γ=0.20
  - Greedy optimization with marginal gain
```

**Best for**: High recall requirements.

---

## 4. Bridge-Based Methods (Multi-hop Specific)

### 4.1 BADS (Bridge-Aware Document Selection)
**File**: `src/bads_selector.py:BridgeAwareDocumentSelector`

**Key Insight**: Gold supporting facts are connected via "bridge entities".

**Algorithm**:
```
Input: documents D, query Q, k
Output: selected set S

1. Extract entities from query and all documents
2. Build Entity-Document bipartite graph
3. For each doc d:
   - bridge_score = count of shared entities with other docs
   - chain_score = contains query entity? + connected to high-rel docs?
   - score = 0.4*relevance + 0.4*bridge_score + 0.2*chain_score
4. Greedy selection
```

**Best for**: k=3, achieves EM 80% on MultiHop-RAG (highest!)

---

### 4.2 BADS Enhanced
**File**: `src/bads_selector.py:BADSEnhancedSelector`

**Enhancement**: Chain-aware selection that tracks reasoning paths.

---

## 5. Compression-Based Methods

### 5.1 TBSC (Token-Budget Submodular Coverage)
**File**: `src/tbsc_selector.py:TBSCSelector`

**Algorithm**:
```
Input: documents D, IRI, token_budget B
Output: selected sentences/documents

1. Split documents into sentences
2. Extract query aspects from IRI
3. Submodular Mutual Information (SMI) optimization:
   max I_f(S; Q) subject to Σ tokens(s) ≤ B
4. Use gain-per-token ratio for selection
5. CELF-style lazy evaluation for efficiency
```

**Parameters**:
- `eta = 0.5`: Balance coverage vs relevance
- `coverage_threshold = 0.85`: Early stop threshold

**Best for**: Token efficiency (44% reduction while maintaining EM)

---

### 5.2 SCS (Submodular Coverage Selection)
**File**: `src/scs_selector.py:SubmodularCoverageSelector`

**Objective Function**:
```
f(S) = α·Relevance(S) + β·Coverage(S) + γ·Diversity(S)

where α=0.4, β=0.4, γ=0.2
```

---

### 5.3 SLER (Sentence-Level Extraction with Re-ranking)
**File**: `experiment_multihop_rag.py:run_sler()`

**Algorithm**:
```
1. Re-rank ALL sentences globally
2. Select top-k documents by max sentence score
3. Extract ONLY top sentences from each doc (compression)
4. Return k compressed documents within token budget
```

**Best for**: Highest SP_Recall (88.8%) at k=3

---

## 6. Performance Summary

### By Accuracy (k=3, MultiHop-RAG, 20 samples)

| Rank | Method | EM | F1 | SP_Recall |
|------|--------|----|----|-----------|
| 1 | **BADS Enhanced** | **80%** | 83.3% | 82.1% |
| 2 | SLER | 75% | 81.7% | **88.8%** |
| 3 | top_k_rerank | 75% | 81.7% | 86.3% |
| 4 | FL Greedy | 70% | 80.0% | 79.6% |
| 5 | top_k | 65% | 75.0% | 74.6% |

### By Token Efficiency (k=5)

| Rank | Method | EM | Tokens | Savings |
|------|--------|----|----|---------|
| 1 | TBSC | 75% | 116 | -44% |
| 2 | Simple ICAS | 69% | 113 | -45% |
| 3 | top_k | 75% | 207 | baseline |

### By Generalization (100 samples × 3 datasets × 3 k-values)

| Rank | Method | Overall EM | Std EM |
|------|--------|------------|--------|
| 1 | FL Greedy | 52.4% | 20.9% |
| 2 | top_k_rerank | 52.0% | 19.5% |
| 3 | top_k | 51.3% | 20.9% |
| 4 | Simple ICAS | 46.9% | 23.8% |

---

## 7. Algorithm Selection Guide

| Scenario | Recommended | Reason |
|----------|-------------|--------|
| Small k (compression important) | BADS Enhanced | Highest EM at k=3 |
| High recall needed | SLER | Best SP_Recall |
| Token budget strict | TBSC | 44% savings |
| General multi-hop | FL Greedy | Best overall EM |
| Complex multi-hop (MuSiQue) | top_k_rerank | Most stable |
| Unknown query type | top_k_rerank | Safest default |

---

## 8. Code Locations

| Algorithm | File | Class/Function |
|-----------|------|----------------|
| top_k | experiment_multihop_rag.py | `run_top_k()` |
| top_k_rerank | experiment_multihop_rag.py | `run_top_k_rerank()` |
| fl_greedy | src/fl_greedy.py | `FacilityLocationGreedy` |
| simple_icas | src/iri_coverage_selector.py | `SimpleRFICAS` |
| rf_icas | src/iri_coverage_selector.py | `RelevanceFirstICAS` |
| bads | src/bads_selector.py | `BridgeAwareDocumentSelector` |
| bads_enhanced | src/bads_selector.py | `BADSEnhancedSelector` |
| rgss | src/rgss_selector.py | `RecallGuidedSubmodularSelector` |
| scs | src/scs_selector.py | `SubmodularCoverageSelector` |
| tbsc | src/tbsc_selector.py | `TBSCSelector` |
| rds | src/rds_selector.py | `RelevanceDiversitySelector` |
| sler | experiment_multihop_rag.py | `run_sler()` |
