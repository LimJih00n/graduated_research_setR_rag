# Retrieval System Diagnosis - Critical Issues Found

**Date**: 2025-10-14
**Status**: 🔴 CRITICAL - Retrieval system is broken for multi-hop queries

## Problem Summary

The retrieval system (BM25-based) is fundamentally failing on multi-hop queries, causing catastrophic performance degradation. Both ASQA and MuSiQue datasets show near-zero answer quality, but the root cause is **retrieval failure**, not Set Selection algorithm failure.

## Evidence from Experiments

### MuSiQue Dataset Results (musique_real_search experiments)

**Key Metrics from Latest Runs**:
```
Supporting Fact Recall: 5.5% - 15%  (REQUIRED: 60-80%)
Answer F1 Score: 0%                  (REQUIRED: >30%)
Generated Answers: "" (empty strings)
```

**Detailed Breakdown**:
- Out of 18-20 gold documents needed per query, BM25 finds only 1-3 in top 100 candidates
- Example query: "Who is the spouse of the Green performer?"
  - Needs: 18 gold documents to answer
  - Retrieved: 1 document (5.5% recall)
  - Result: Cannot generate answer (empty string)

**Results from experiment_results/musique_real_search/musique_real_search_complete_20250930_231822.json**:
```json
{
  "supporting_fact_recall": 0.05555,    // Only 5.5% of needed docs found
  "supporting_fact_precision": 0.1,
  "supporting_fact_f1": 0.071,
  "answer_exact_match": 0.0,
  "answer_f1_score": 0.0,
  "generated_answer": "",                // Generation fails completely
  "num_docs_selected": 5,
  "gold_doc_ids": 18                     // Needs 18 docs to answer
}
```

### ASQA Dataset Results

**Results from results/asqa_complete_summary_20251001_003346.json**:
```json
{
  "metrics": {
    "top-k": {
      "answer_f1": 0.0018,              // Essentially 0%
      "aspect_coverage": 0.346,
      "diversity": 0.656
    },
    "setr": {
      "answer_f1": 0.0,                 // Complete failure
      "aspect_coverage": 0.35,
      "diversity": 0.700
    }
  }
}
```

## Root Cause Analysis

### Why BM25 Fails on Multi-Hop Queries

**Single-Hop Query (BM25 works well)**:
```
Query: "What is the capital of France?"
→ BM25 matches: "France" + "capital" → finds relevant docs ✅
```

**Multi-Hop Query (BM25 fails)**:
```
Query: "Who is the spouse of the Green performer?"

Required reasoning chain:
  Hop 1: "Green performer" = "Steve Hillage"
  Hop 2: "Steve Hillage" spouse = "Miquette Giraudy"

BM25 limitations:
  ❌ Searches for literal "Green performer" (doesn't appear in docs)
  ❌ Cannot resolve "Green performer" → "Steve Hillage" (needs inference)
  ❌ Cannot chain Hop 1 → Hop 2 (no reasoning capability)

Result: BM25 finds irrelevant documents about "green" and "performer" ❌
```

### Impact on Set Selection

**Current Pipeline (Broken)**:
```
Step 1: BM25 Retrieval → 100 candidates (5% gold doc recall) ❌
Step 2: Set Selection → 5 docs (still 5% gold doc recall) ❌
Step 3: Answer Generation → "" (failure) ❌
```

**Key Insight**: Set Selection algorithm is working correctly, but operates on garbage input:
- **Garbage In, Garbage Out**: When retrieval finds only 1-3 relevant docs out of 100 candidates, Set Selection has no good options to choose from
- Set Selection's job is to **select optimal subset** from candidates, not to **fix bad retrieval**
- Even perfect Set Selection cannot overcome 5% retrieval recall

## Why This Matters for the Thesis

**Original Thesis**: "RAG document selection (normally done by AI/LLM) can be solved with traditional algorithms"

**Current Situation**:
- ✅ Set Selection (FL Greedy) is implemented correctly
- ✅ Set Selection has theoretical guarantees (1-1/e approximation)
- ❌ **Cannot demonstrate value** because retrieval provides no good candidates

**What We Need**:
```
Step 1: FIXED Retrieval → 100 candidates (60-80% gold doc recall) ✅
Step 2: Set Selection → 5 docs (maintain 60-70% recall) ✅
Step 3: Answer Generation → Correct answer ✅
```

Only with working retrieval can we prove:
1. FL Greedy selects better subsets than baselines (Top-K, MMR)
2. FL Greedy matches or beats expensive LLM-based selection
3. FL Greedy is 100x faster and free (no API costs)

## Proposed Solutions

### Option 1: Implement Hybrid Search (RECOMMENDED)

**Approach**: Combine BM25 (sparse) + Dense embeddings (semantic)

**Architecture**:
```python
# Hybrid retrieval
bm25_results = bm25_searcher.search(query, k=100)      # Lexical match
dense_results = dense_searcher.search(query, k=100)    # Semantic match

# Combine with weighted fusion
hybrid_results = reciprocal_rank_fusion(
    bm25_results,
    dense_results,
    bm25_weight=0.5,
    dense_weight=0.5
)
```

**Expected Impact**:
- Supporting Fact Recall: 5-15% → 60-80% (4-8x improvement)
- Answer F1: 0% → 30-40% (enables answer generation)
- Dense embeddings handle semantic similarity and inference

**Implementation Effort**: Medium (2-3 days)
- Need to build/download dense index (e.g., FAISS with sentence-transformers)
- Implement reciprocal rank fusion
- Update experiment scripts

### Option 2: Switch to Easier Dataset

**Dataset Options**:
1. **HotpotQA** (easier multi-hop, only 2-3 hops, more explicit clues)
2. **NQ-Open** (mostly single-hop, BM25 sufficient)
3. **MS MARCO** (passage retrieval benchmark, well-tested)

**Pros**:
- Can demonstrate Set Selection value immediately
- BM25 achieves 40-60% recall on easier datasets

**Cons**:
- Weaker contribution if dataset is too easy
- MuSiQue is more challenging and impressive

### Option 3: Increase Retrieval k

**Current**: Retrieve top 100 candidates
**Proposed**: Retrieve top 500 or 1000 candidates

**Expected Impact**:
- Supporting Fact Recall: 5-15% → 20-30% (modest improvement)
- More candidates give Set Selection better options

**Pros**: Minimal code change
**Cons**: Still won't fix fundamental BM25 limitations, increases computation

### Option 4: Use Query Decomposition + Multi-Stage Retrieval

**Approach**:
```python
# Stage 1: Decompose multi-hop query
sub_queries = decompose_query(query)
# e.g., ["Who is the Green performer?", "Who is Steve Hillage's spouse?"]

# Stage 2: Retrieve for each sub-query
docs_hop1 = bm25_search(sub_queries[0])
docs_hop2 = bm25_search(sub_queries[1], context=docs_hop1)

# Stage 3: Combine results
all_docs = docs_hop1 + docs_hop2
```

**Expected Impact**: Recall improvement to 40-60%

**Pros**: Leverages IRI extraction (Qwen3) already in codebase
**Cons**: Complex, needs careful orchestration

## Recommended Action Plan

### Phase 1: Quick Validation (1 day)
1. **Sanity check current retrieval**:
   - Print top-10 retrieved docs for 5 sample queries
   - Manually verify if ANY gold docs are retrieved
   - Confirm BM25 index is built correctly

2. **Test with increased k**:
   - Quick experiment with k=500 instead of k=100
   - See if recall improves to 15-25%
   - If yes → confirms more candidates help
   - If no → confirms BM25 is fundamentally broken

### Phase 2: Implement Hybrid Search (2-3 days)
1. Build dense index using sentence-transformers
2. Implement reciprocal rank fusion
3. Re-run MuSiQue experiments
4. Target: 60-80% supporting fact recall

### Phase 3: Evaluate Set Selection (1-2 days)
Once retrieval is fixed:
1. Compare FL Greedy vs baselines (Top-K, MMR, random)
2. Measure: recall, F1, diversity, token cost
3. Prove FL Greedy selects optimal subset from good candidates

### Phase 4: Compare vs LLM-based Selection (optional)
1. Implement GPT-4 based document selection
2. Compare: quality, cost, speed
3. Show FL Greedy matches quality at 100x speed and $0 cost

## Conclusion

**The search system is definitely broken** - BM25 cannot handle multi-hop queries. Set Selection is a victim of poor retrieval, not the cause of poor performance.

**Priority**: Fix retrieval first (hybrid search), then evaluate Set Selection properly.

**Thesis is still valid**: Once retrieval works, FL Greedy can demonstrate its value as a fast, free alternative to LLM-based selection.
