# Multi-Aspect Retrieval을 위한 추천 데이터셋 및 Corpus 🎯

## 📌 핵심 발견: QA보다 Multi-Aspect 평가에 적합한 데이터셋

### 1. **ASQA (Ambiguous & Multi-Aspect QA)** ⭐ 최우선 추천
```python
특징:
- 크기: 6,316개 질문 (관리 가능!)
- corpus: Wikipedia (단일 도메인)
- 특별함: 모호한 질문 → 다양한 해석 필요
- 평가: 정답 + 유창성 동시 측정

예시:
Q: "What is the capital?"
필요 정보:
- 어느 나라? (모호성)
- 여러 국가의 수도들
- 역사적 수도 변경
→ 다양한 측면 커버 필요!
```

### 2. **BEIR 중 작은 데이터셋들** ✅

#### a) **NFCorpus** (의료 정보)
```python
크기: 323 queries, 3.6K documents (매우 작음!)
특징: 의료/영양 정보 - 자연스럽게 multi-aspect
예: "당뇨병" → 증상/원인/치료/예방 등
```

#### b) **ArguAna** (논증 검색)
```python
크기: 1,406 queries, 8.7K documents
특징: 찬반 논증 - 다양한 관점 필수
예: "원자력 에너지" → 장점/단점/대안 등
```

#### c) **SciFact** (과학 사실 확인)
```python
크기: 300 queries, 5K documents
특징: 과학적 주장 검증 - 증거 종합 필요
예: "백신 효과" → 연구들/통계/부작용 등
```

#### d) **FiQA** (금융 Q&A)
```python
크기: 648 queries, 57K documents
특징: 금융 조언 - 포괄적 정보 필요
예: "투자 전략" → 위험/수익/세금/대안 등
```

### 3. **ELI5 (Explain Like I'm Five)** - 부분 사용
```python
원본: 270K (너무 큼)
제안: 1000개 샘플링
특징: 복잡한 개념 → 다각도 설명 필요
corpus: Reddit + Web (다양한 출처)
```

## 🚀 즉시 실험 가능한 설정

### **Option 1: ASQA + Wikipedia Subset** (최적 균형)
```python
config = {
    'dataset': 'ASQA',
    'queries': 6316,
    'corpus': 'Wikipedia 100K articles',
    'evaluation': {
        'correctness': 'EM Recall',
        'completeness': 'DR Score',
        'diversity': 'Aspect Coverage'
    },
    'download': 'Hugging Face: google/ASQA'
}
```

### **Option 2: BEIR Small Mix** (매우 빠름)
```python
config = {
    'datasets': ['NFCorpus', 'ArguAna', 'SciFact'],
    'total_queries': ~2000,
    'total_docs': ~17K,
    'domains': ['medical', 'argument', 'science'],
    'time': '30분 이내'
}
```

### **Option 3: Custom Multi-Aspect** (직접 구성)
```python
# BEIR 데이터셋에서 multi-aspect 쿼리만 선별
selected_queries = [
    "climate change effects",  # 다양한 영향
    "COVID-19 treatments",     # 여러 치료법
    "renewable energy pros and cons",  # 장단점
    "cryptocurrency investment risks"  # 복합 위험
]
```

## 💡 SETR 평가에 특히 적합한 이유

### 1. **정보 완전성 평가 가능**
- ASQA: 모호한 질문의 모든 해석 커버했는지
- ArguAna: 찬반 논점 균형있게 포함했는지
- NFCorpus: 의료 정보 측면들 충분한지

### 2. **작은 크기로 빠른 실험**
- NFCorpus: 3.6K 문서 (35M의 0.01%!)
- 전체 실험 10-30분
- 반복 실험 용이

### 3. **실제 사용 시나리오 반영**
- 단순 정답 찾기 ❌
- 종합적 정보 제공 ✅

## 📊 구체적 실험 계획

### Phase 1: Proof of Concept
```python
# 1. NFCorpus로 시작 (가장 작음)
dataset = load_beir("nfcorpus")
queries = dataset['queries'][:100]  # 100개만

# 2. Top-k vs SETR 비교
topk_results = top_k_retrieval(k=5)
setr_results = set_selection(target=5)

# 3. 평가
metrics = {
    'aspect_coverage': measure_aspects_covered(),
    'redundancy': measure_information_overlap(),
    'completeness': measure_query_satisfaction()
}
```

### Phase 2: Scale Up
```python
# ASQA로 확장
dataset = load_dataset("google/ASQA")
# 모호한 질문 → 다양한 문서 필요 → SETR 장점 극대화
```

## 🎯 핵심 추천

**즉시 시작하려면:**
1. **NFCorpus** (3.6K docs) - 30분 실험
2. **ArguAna** (8.7K docs) - 1시간 실험
3. **ASQA** (Wikipedia subset) - 본격 평가

**이유:**
- 작은 크기 ✅
- Multi-aspect 자연스럽게 필요 ✅
- 실제 정보 요구 반영 ✅
- QA의 한계 극복 ✅

이제 실제로 SETR의 가치를 제대로 평가할 수 있습니다!