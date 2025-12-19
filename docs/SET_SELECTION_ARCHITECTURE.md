# Set Selection 시스템 아키텍처

## 🎯 시스템 개요

Set Selection은 기존 RAG의 Top-k ranking 방식을 대체하는 새로운 문서 선택 방법론입니다. Facility Location 문제로 모델링하여 최소한의 문서로 최대한의 정보를 커버합니다.

## 🏗️ 전체 아키텍처

```mermaid
graph TD
    A[User Query] --> B[IRI Extractor]
    B --> C[Information Requirements]

    A --> D[Hybrid Search]
    D --> E[BM25 Search]
    D --> F[Dense Search/FAISS]

    E --> G[Score Fusion/RRF]
    F --> G

    G --> H[Top-100 Candidates]

    H --> I[Unified Optimizer]
    C --> I

    I --> J[FL Greedy Algorithm]
    J --> K[Selected Documents 2-5]

    K --> L[Answer Generator]
    L --> M[Final Answer]
```

## 📦 핵심 컴포넌트

### 1. IRI Extractor (Information Requirement Intent)

**목적**: 질문에서 정보 요구사항을 구조화된 형태로 추출

```python
class IRI2025Extractor:
    def __init__(self):
        # Qwen3-1.7B 모델 사용 (4-bit 양자화)
        self.model = load_model("Qwen/Qwen3-1.7B")

    def extract(self, query: str) -> IRI:
        # 1. Entity Recognition
        entities = extract_entities(query)

        # 2. Attribute Identification
        attributes = identify_attributes(query)

        # 3. Operation Detection
        operations = detect_operations(query)

        return IRI(entities, attributes, operations)
```

**주요 기능**:
- **Entities**: 주요 개체 추출 (인물, 장소, 조직 등)
- **Attributes**: 속성 식별 (시간, 위치, 특성 등)
- **Operations**: 연산 감지 (비교, 결합, 분석 등)

### 2. Hybrid Search System

**목적**: 키워드 매칭과 의미 검색을 결합한 강력한 검색

#### 2.1 BM25 (Keyword Search)
```python
class BM25Searcher:
    def search(self, query: str, k: int):
        # 토큰화
        query_tokens = tokenize(query)

        # BM25 스코어 계산
        scores = self.bm25.get_scores(query_tokens)

        return top_k_documents
```

#### 2.2 FAISS (Dense Search)
```python
class FAISSSearcher:
    def search(self, query: str, k: int):
        # 임베딩 생성
        query_embedding = self.encoder.encode(query)

        # 유사도 검색 (IVF 인덱스 사용)
        distances, indices = self.index.search(query_embedding, k)

        return retrieved_documents
```

#### 2.3 Reciprocal Rank Fusion (RRF)
```python
def reciprocal_rank_fusion(rankings, k=60):
    combined_scores = defaultdict(float)

    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            combined_scores[doc_id] += 1.0 / (rank + k)

    return sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
```

### 3. Unified Optimizer

**목적**: 다양한 최적화 알고리즘을 통합 관리

```python
class UnifiedOptimizer:
    def __init__(self, config: OptimizationConfig):
        self.fl_solver = FacilityLocationGreedy(config)
        self.advanced_fl = AdvancedFLGreedy(config)
        self.rigorous_fl = RigorousFacilityLocationGreedy(config)

    def optimize(self, candidates, iri, method="rigorous_fl"):
        if method == "fl_greedy":
            return self.fl_solver.select(candidates, iri)
        elif method == "rigorous_fl":
            return self.rigorous_fl.select(candidates, iri)
```

### 4. Facility Location Algorithm

**핵심 아이디어**: 문서를 facilities, 쿼리 aspects를 clients로 모델링

```python
class FacilityLocationGreedy:
    def select(self, candidates, iri):
        """
        Submodular optimization with matroid constraints
        """
        selected = []
        covered_aspects = set()

        while len(selected) < max_k:
            best_gain = -inf
            best_doc = None

            for doc in candidates:
                if doc not in selected:
                    # Coverage gain 계산
                    coverage_gain = self.compute_coverage_gain(doc, iri, covered_aspects)

                    # Redundancy penalty 적용
                    redundancy_penalty = self.compute_redundancy(doc, selected)

                    # Diversity bonus 추가
                    diversity_bonus = self.compute_diversity(doc, selected)

                    # 최종 gain
                    gain = coverage_gain - redundancy_penalty + diversity_bonus

                    if gain > best_gain:
                        best_gain = gain
                        best_doc = doc

            if best_gain <= threshold:
                break  # Early stopping

            selected.append(best_doc)
            covered_aspects.update(get_aspects(best_doc))

        return selected
```

#### 4.1 Coverage Function
```python
def compute_coverage_gain(doc, iri, covered):
    """IRI aspects 커버리지 계산"""
    new_coverage = 0

    for aspect in iri.get_aspects():
        if aspect not in covered:
            similarity = cosine_similarity(doc.embedding, aspect.embedding)
            new_coverage += similarity * aspect.importance

    return new_coverage
```

#### 4.2 Redundancy Penalty
```python
def compute_redundancy(doc, selected):
    """선택된 문서와의 중복도 계산"""
    if not selected:
        return 0

    max_similarity = max(
        cosine_similarity(doc.embedding, s.embedding)
        for s in selected
    )

    return self.alpha * max_similarity  # alpha = 0.3
```

#### 4.3 Diversity Bonus
```python
def compute_diversity(doc, selected):
    """다양성 보너스 계산"""
    if not selected:
        return 0

    # MMR (Maximal Marginal Relevance) style
    avg_similarity = np.mean([
        cosine_similarity(doc.embedding, s.embedding)
        for s in selected
    ])

    return self.beta * (1 - avg_similarity)  # beta = 0.2
```

## 🔧 핵심 설정 및 파라미터

### Optimization Config
```python
@dataclass
class OptimizationConfig:
    objective_weights = {
        'coverage': 0.4,     # IRI coverage 중요도
        'redundancy': 0.2,   # 중복 페널티
        'history': 0.1,      # 대화 이력 고려
        'modality': 0.05,    # 모달리티 균형
        'cost': 0.25         # 토큰 비용
    }

    final_select_k: int = 5  # 최대 선택 문서 수
    optimization_method: str = "rigorous_fl"
    early_stopping: bool = True
    min_gain_threshold: float = 0.01
```

### Search Config
```python
class SearchConfig:
    initial_retrieval_k: int = 100  # 초기 검색 문서 수
    bm25_weight: float = 0.5        # BM25 가중치
    dense_weight: float = 0.5       # Dense search 가중치
    rrf_k: int = 60                 # RRF 파라미터
```

## 📊 성능 특징

### 시간 복잡도
- **검색**: O(n log n) - FAISS with IVF
- **선택**: O(k * m) - k: 선택 문서 수, m: 후보 문서 수
- **전체**: O(n log n + k * m)

### 공간 복잡도
- **BM25 인덱스**: O(n * v) - n: 문서 수, v: 어휘 크기
- **FAISS 인덱스**: O(n * d) - d: 임베딩 차원
- **메타데이터**: O(n)

### 최적화 특징
1. **Submodularity**: Diminishing returns 보장
2. **Monotonicity**: 항상 개선 또는 유지
3. **Approximation Ratio**: (1 - 1/e) ≈ 0.63 이론적 보장

## 🚀 실제 구현 최적화

### 1. Batch Processing
```python
# 임베딩 배치 처리
embeddings = encoder.encode(texts, batch_size=32)
```

### 2. Early Stopping
```python
if gain < min_threshold:
    break  # 더 이상 의미있는 개선 없음
```

### 3. Caching
```python
@lru_cache(maxsize=1000)
def compute_similarity(doc_id1, doc_id2):
    return cosine_similarity(embeddings[doc_id1], embeddings[doc_id2])
```

### 4. Index Optimization
```python
# IVF 인덱스로 대규모 검색 최적화
nlist = int(np.sqrt(num_docs))
index = faiss.IndexIVFFlat(quantizer, d, nlist)
index.nprobe = 10  # 검색할 클러스터 수
```

## 📈 성능 특징

*실제 실험 결과는 experiment_results/ 폴더를 참조하세요*

## 🔮 향후 개선 방향

### 1. Learned Selection
```python
class LearnedSelector:
    """학습 기반 문서 선택"""
    def __init__(self):
        self.model = TransformerModel()

    def predict_relevance(self, query, doc):
        return self.model(query, doc)
```

### 2. Cross-encoder Reranking
```python
class CrossEncoderReranker:
    """Cross-attention으로 정밀 재순위"""
    def rerank(self, query, documents):
        scores = self.cross_encoder.predict(
            [(query, doc.content) for doc in documents]
        )
        return sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
```

### 3. Adaptive k Selection
```python
def determine_optimal_k(query_complexity, iri):
    """질문 복잡도에 따른 동적 k 결정"""
    if query_complexity == "simple":
        return 2
    elif query_complexity == "multi_hop":
        return 4
    else:
        return 3
```

## 📚 이론적 배경

### Submodular Optimization
- **정의**: f(A ∪ {x}) - f(A) ≥ f(B ∪ {x}) - f(B) for A ⊆ B
- **의미**: 큰 집합에 추가할수록 marginal gain 감소
- **응용**: Document summarization, sensor placement

### Facility Location Problem
- **정의**: 최소 비용으로 모든 clients 커버
- **NP-hard**: 근사 알고리즘 필요
- **Greedy**: (1 - 1/e) approximation guarantee

---

*Architecture Version: 2.0*
*Last Updated: 2024-12-30*