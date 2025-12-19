# MuSiQue Multi-hop 실험 가이드

## 📋 개요

MuSiQue 데이터셋을 활용한 Set Selection 검증 실험으로, 137,587개의 실제 문서에서 검색하여 Top-k 방식과 Set Selection (FL Algorithm) 방식의 성능을 비교합니다.

## 🎯 핵심 목표

1. **실제 검색 환경 구현**: 137K 문서에서 실제 검색 수행
2. **Multi-hop 질문 처리**: 2-4 hop reasoning 질문에서 성능 검증
3. **효율성 검증**: Set Selection vs Top-k 비교 실험

## 📊 데이터셋

### MuSiQue Dataset
- **질문 수**: 24,814개 (train: 19,938, dev: 2,417, test: 2,859)
- **문서 수**: 137,587개 unique paragraphs
- **특징**: Multi-hop reasoning (2hop, 3hop, 4hop, comparison, bridge_comparison)

### 데이터 구조
```json
{
  "id": "2hop__460946_294723",
  "question": "Who is the spouse of the Green performer?",
  "answer": "Miquette Giraudy",
  "question_type": "2hop",
  "paragraphs": [
    {
      "title": "Green",
      "paragraph_text": "...",
      "idx": 0
    }
  ]
}
```

## 🏗️ 시스템 아키텍처

### 1. 데이터 준비 파이프라인

```
MuSiQue Raw Data → Corpus Extraction → Index Building → Search System
```

#### 주요 스크립트

1. **`build_musique_corpus.py`**
   - Train/Dev/Test에서 모든 unique 문서 추출
   - 중복 제거 및 문서 ID 생성
   - 질문-문서 매핑 저장

2. **`build_musique_search_index.py`**
   - BM25 인덱스 구축 (키워드 검색)
   - FAISS 인덱스 구축 (의미 검색)
   - IVF 인덱스 사용 (큰 코퍼스 최적화)

### 2. 검색 시스템

#### 하이브리드 검색 (BM25 + Dense)
```python
def search_hybrid(query, k=100):
    # 1. BM25 검색 (키워드 매칭)
    bm25_scores = bm25.get_scores(query_tokens)

    # 2. Dense 검색 (의미 유사도)
    query_embedding = encoder.encode(query)
    dense_scores, indices = faiss_index.search(query_embedding, k)

    # 3. Reciprocal Rank Fusion
    combined_scores = RRF(bm25_scores, dense_scores)

    return top_k_documents
```

### 3. Set Selection 알고리즘

#### Facility Location (FL) Greedy Algorithm
```python
def fl_greedy_selection(candidates, iri):
    # Documents = Facilities
    # Query aspects = Clients

    selected = []
    while gain > threshold:
        # 1. Coverage gain 계산
        # 2. Redundancy penalty 적용
        # 3. Diversity bonus 추가
        best_doc = argmax(gain_function)
        selected.append(best_doc)

    return selected
```

## 🔬 실험 설정

### 실험 파라미터

| 파라미터 | 값 | 설명 |
|---------|-----|------|
| Corpus Size | 137,587 | 전체 문서 수 |
| Initial Retrieval | 100 | 초기 검색 문서 수 |
| Top-k Baseline | 10 | 기존 방식 선택 문서 수 |
| Set Selection | Adaptive (2-5) | FL 알고리즘 적응형 선택 |

### 평가 메트릭

1. **Supporting Fact Metrics**
   - Recall: 정답 문서 재현율
   - Precision: 정답 문서 정밀도
   - F1: 조화평균

2. **Efficiency Metrics**
   - 문서 수 감소율
   - 토큰 사용량 감소
   - 처리 시간

3. **Quality Metrics**
   - Answer F1/EM
   - Information Diversity
   - Aspect Coverage

## 🚀 실행 방법

### 1. 환경 설정
```bash
# 필요 패키지 설치
pip install -r requirements.txt

# NLTK 데이터 다운로드
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 2. 데이터 준비
```bash
# 1. MuSiQue 데이터 다운로드 (Google Drive)
python download_musique_fixed.py

# 2. 코퍼스 추출 (137K 문서)
python build_musique_corpus.py

# 3. 검색 인덱스 구축
python build_musique_search_index.py
```

### 3. 실험 실행
```bash
# 빠른 테스트 (시스템 확인)
python quick_test_musique.py

# 소규모 실험 (10개 샘플)
python experiment_musique_real_search.py --num_samples 10

# 전체 실험 (100개 샘플)
python experiment_musique_real_search.py --num_samples 100
```

## 📈 실험 결과

*실험 진행 중 - 결과는 experiment_results/musique_real_search/ 폴더에 저장됩니다*

## 🛠️ 핵심 구현 세부사항

### 1. Document 클래스 구조
```python
@dataclass
class Document:
    doc_id: str
    content: str  # 문서 텍스트
    modality: ModalityType  # TEXT
    metadata: Dict  # title, source 등
    relevance_score: float
```

### 2. IRI (Information Requirement Intent)
```python
@dataclass
class IRI:
    entities: List[str]  # 주요 엔티티
    attributes: List[str]  # 속성
    operations: List[str]  # 연산 (compare, combine)
    modalities: Dict[str, float]  # 모달리티 가중치
```

### 3. Optimizer 가중치 설정
```python
objective_weights = {
    'coverage': 0.4,    # IRI coverage 중요
    'redundancy': 0.2,  # 중복 최소화
    'history': 0.1,
    'modality': 0.05,   # Text only
    'cost': 0.25        # Token 효율성
}
```

## 📁 파일 구조

```
SetSelection_MultiModal_RAG/
├── datasets/
│   └── musique/
│       └── data/
│           ├── musique_ans_v1.0_*.jsonl
│           └── musique_full_v1.0_*.jsonl
├── corpus/
│   └── musique_full/
│       ├── musique_corpus.jsonl
│       ├── musique_corpus.pkl
│       └── question_doc_mapping.json
├── indices/
│   └── musique_full/
│       ├── bm25_index.pkl (135MB)
│       ├── faiss_index.bin (203MB)
│       └── metadata.pkl (78MB)
├── experiment_results/
│   └── musique_real_search/
│       └── *.json
└── src/
    ├── fl_greedy.py
    ├── unified_optimizer.py
    └── iri_extractor_2025.py
```

## 🐛 문제 해결

### 1. NLTK 토큰화 오류
```bash
python -c "import nltk; nltk.download('punkt_tab')"
```

### 2. 메모리 부족
- batch_size 줄이기 (500 → 100)
- 샘플 수 줄이기 (100 → 50)

### 3. GPU 메모리 부족
```bash
python experiment_musique_real_search.py --no_gpu
```

## 📊 결과 분석

### 결과 파일 형식
```json
{
  "method": "set-selection",
  "query_id": "2hop__460946_294723",
  "num_docs_selected": 3,
  "supporting_fact_recall": 0.85,
  "total_tokens": 1547,
  "selected_doc_titles": ["Green", "Steve Hillage", "..."]
}
```

### 시각화 스크립트
```python
# 결과 분석 및 그래프 생성
python analyze_results.py --input experiment_results/musique_real_search/
```

## 🎯 실험 목표

1. **실제 검색 환경**: 137K 문서에서 실제 검색 수행
2. **효율성 검증**: 문서 수 및 토큰 사용량 감소 측정
3. **품질 평가**: Supporting Fact Recall/Precision 측정
4. **Multi-hop 최적화**: Question type별 성능 분석

## 📚 참고 문헌

- MuSiQue Paper: "MuSiQue: Multihop Questions via Single-hop Question Composition" (TACL 2022)
- Set Selection Paper: "From Ranking to Set Selection for Retrieval-Augmented Generation" (2024)
- Facility Location: "Submodular Optimization for Document Summarization" (2011)

## 💡 향후 개선 방향

1. **Cross-encoder Reranking**: 정확도 추가 향상
2. **Dynamic k Selection**: 질문 복잡도에 따른 동적 k 값
3. **Multi-modal Extension**: 이미지/테이블 포함
4. **Real-time Optimization**: 온라인 학습 적용

---

*Last Updated: 2024-12-30*
*Author: Set Selection Team*