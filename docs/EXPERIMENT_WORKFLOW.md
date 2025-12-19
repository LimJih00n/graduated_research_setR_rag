# Set Selection 실험 워크플로우

## 🎯 실험 목적

Top-k ranking 대비 Set Selection의 효과를 실제 대규모 검색 환경에서 검증

## 📊 실험 데이터셋

### 1. ASQA (Ambiguous Questions)
- **특징**: 모호한 질문, 다양한 관점 필요
- **규모**: 4,353 train + 948 dev
- **평가**: Answer F1, Diversity

### 2. MuSiQue (Multi-hop Reasoning)
- **특징**: 2-4 hop reasoning 필요
- **규모**: 24,814 questions, 137,587 documents
- **평가**: Supporting Fact Recall/Precision

### 3. HotpotQA (Multi-hop QA)
- **특징**: 2-hop reasoning, supporting facts
- **규모**: 90,564 train + 7,405 dev
- **평가**: Answer EM/F1, Supporting Facts EM/F1

## 🔄 실험 파이프라인

```mermaid
graph LR
    A[데이터 준비] --> B[코퍼스 구축]
    B --> C[인덱스 생성]
    C --> D[실험 실행]
    D --> E[결과 분석]
    E --> F[시각화]
```

## 📝 단계별 실행 가이드

### Step 1: 데이터 다운로드

#### MuSiQue
```bash
# Google Drive에서 다운로드
python download_musique_fixed.py

# 또는 수동 다운로드
# https://drive.google.com/file/d/1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h/view
```

#### HotpotQA
```bash
python download_hotpotqa_corpus.py
```

### Step 2: 코퍼스 구축

```bash
# MuSiQue 코퍼스 추출 (137K 문서)
python build_musique_corpus.py

# 결과:
# - corpus/musique_full/musique_corpus.jsonl
# - corpus/musique_full/musique_corpus.pkl
# - corpus/musique_full/question_doc_mapping.json
```

### Step 3: 인덱스 생성

```bash
# BM25 + FAISS 인덱스 구축
python build_musique_search_index.py

# 결과:
# - indices/musique_full/bm25_index.pkl (135MB)
# - indices/musique_full/faiss_index.bin (203MB)
# - indices/musique_full/metadata.pkl (78MB)
```

### Step 4: 시스템 검증

```bash
# 검색 시스템 테스트
python quick_test_musique.py

# Expected output:
# ✅ BM25 인덱스: 137,587 문서
# ✅ FAISS 인덱스: 137,587 벡터
# ✅ 검색 성공: 10 문서 반환
```

### Step 5: 실험 실행

#### 빠른 테스트 (10 샘플)
```bash
python experiment_musique_real_search.py \
    --num_samples 10 \
    --initial_k 100 \
    --no_gpu  # GPU 없이 실행
```

#### 표준 실험 (50 샘플)
```bash
python experiment_musique_real_search.py \
    --num_samples 50 \
    --initial_k 100
```

#### 전체 실험 (100+ 샘플)
```bash
# 배치 파일 사용
run_musique_real_search.bat
```

## 📊 실험 결과 형식

### JSON 출력 구조
```json
{
  "method": "set-selection",
  "query_id": "2hop__460946_294723",
  "query_text": "Who is the spouse of the Green performer?",
  "question_type": "2hop",

  // IRI 정보
  "iri_entities": ["Green", "performer", "spouse"],
  "iri_operations": ["search", "combine"],
  "iri_attributes": ["person", "relationship"],

  // 검색 결과
  "initial_retrieval_k": 100,
  "final_k": 3,
  "num_docs_selected": 3,
  "selected_doc_titles": ["Green", "Steve Hillage", "Miquette Giraudy"],

  // 평가 메트릭
  "supporting_fact_recall": 0.85,
  "supporting_fact_precision": 0.67,
  "supporting_fact_f1": 0.75,

  // 효율성
  "total_tokens": 1547,
  "search_time_ms": 125.3,
  "optimization_time_ms": 45.2,
  "total_time_ms": 170.5
}
```

## 📈 결과 분석

### 1. 기본 통계
```python
import json
import pandas as pd

# 결과 로드
with open('experiment_results/musique_real_search/results.json') as f:
    results = json.load(f)

# DataFrame 변환
df = pd.DataFrame(results)

# Method별 그룹화
grouped = df.groupby('method')

# 핵심 메트릭 계산
metrics = grouped.agg({
    'num_docs_selected': 'mean',
    'total_tokens': 'mean',
    'supporting_fact_recall': 'mean',
    'supporting_fact_f1': 'mean',
    'total_time_ms': 'mean'
})

print(metrics)
```

### 2. Question Type별 분석
```python
# Question type별 성능
for q_type in ['2hop', '3hop', '4hop']:
    type_data = df[df['question_type'].str.contains(q_type)]

    print(f"\n{q_type} Questions:")
    print(f"  Top-k Recall: {type_data[type_data['method']=='top-k']['supporting_fact_recall'].mean():.3f}")
    print(f"  SETR Recall: {type_data[type_data['method']=='set-selection']['supporting_fact_recall'].mean():.3f}")
```

### 3. 시각화
```python
import matplotlib.pyplot as plt

# 문서 수 vs Recall 플롯
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# 문서 수 비교
methods = ['Top-k', 'Set Selection']
doc_counts = [
    df[df['method']=='top-k']['num_docs_selected'].mean(),
    df[df['method']=='set-selection']['num_docs_selected'].mean()
]

ax1.bar(methods, doc_counts)
ax1.set_ylabel('Average Documents')
ax1.set_title('Document Reduction')

# Recall 비교
recalls = [
    df[df['method']=='top-k']['supporting_fact_recall'].mean(),
    df[df['method']=='set-selection']['supporting_fact_recall'].mean()
]

ax2.bar(methods, recalls)
ax2.set_ylabel('Supporting Fact Recall')
ax2.set_title('Retrieval Quality')

plt.tight_layout()
plt.savefig('results_comparison.png')
```

## 🎯 평가 지표

### Primary Metrics
| 지표 | 측정 방법 | 목표 |
|------|-----------|------|
| 문서 수 감소 | (Top-k - Set Selection) / Top-k | 50-70% |
| 토큰 감소 | Total tokens 비교 | 50-70% |
| SF Recall | 정답 문서 재현율 | 유지/향상 |

### Secondary Metrics
| 지표 | 목표 | 중요도 |
|------|------|--------|
| Latency 증가 | <50ms | Medium |
| Answer F1 | 유지/향상 | High |
| Diversity | +20% | Medium |

## 🐛 트러블슈팅

### 문제 1: NLTK 토큰화 오류
```bash
# 해결
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 문제 2: CUDA Out of Memory
```bash
# 해결 1: CPU 모드 사용
python experiment_musique_real_search.py --no_gpu

# 해결 2: 배치 크기 줄이기
# build_musique_search_index.py에서 batch_size=500 → 100
```

### 문제 3: Document 클래스 오류
```python
# 오류: Document.__init__() got an unexpected keyword argument 'id'

# 해결: 올바른 필드 사용
Document(
    doc_id=doc_id,  # 'id' 대신 'doc_id'
    content=text,    # 'text' 대신 'content'
    modality=ModalityType.TEXT,
    metadata={'title': title},
    relevance_score=score  # 'score' 대신 'relevance_score'
)
```

### 문제 4: 느린 검색 속도
```python
# 해결: IVF 인덱스 파라미터 조정
index.nprobe = 5  # 기본 10에서 5로 줄여 속도 향상
```

## 📊 실험 체크리스트

### 실험 전
- [ ] 데이터셋 다운로드 완료
- [ ] 코퍼스 추출 완료
- [ ] 인덱스 생성 완료
- [ ] 시스템 테스트 통과
- [ ] GPU 메모리 확인 (>4GB)

### 실험 중
- [ ] 초기 10 샘플 테스트
- [ ] 결과 중간 저장 확인
- [ ] 메모리 사용량 모니터링
- [ ] 오류 로그 확인

### 실험 후
- [ ] 결과 파일 백업
- [ ] 메트릭 계산 완료
- [ ] 시각화 생성
- [ ] 보고서 작성

## 📈 예상 타임라인

| 작업 | 소요 시간 | 비고 |
|------|-----------|------|
| 데이터 다운로드 | 10-30분 | 네트워크 속도 의존 |
| 코퍼스 추출 | 5-10분 | 137K 문서 |
| 인덱스 생성 | 8-10분 | BM25 + FAISS |
| 실험 (10 샘플) | 2-3분 | 빠른 테스트 |
| 실험 (50 샘플) | 10-15분 | 표준 |
| 실험 (100 샘플) | 20-30분 | 전체 |
| 결과 분석 | 5-10분 | 자동화 |

**총 예상 시간**: 1-2시간 (전체 파이프라인)

## 📊 실험 현황

### MuSiQue 실험 설정
- **코퍼스**: 137,587 문서 (구축 완료)
- **인덱스**: BM25 + FAISS (구축 완료)
- **실험 스크립트**: experiment_musique_real_search.py (준비 완료)
- **상태**: 실험 준비 완료

### 다음 단계
1. 실험 실행: `python experiment_musique_real_search.py`
2. 결과 수집 및 분석
3. 보고서 작성

---

*Workflow Version: 1.0*
*Last Updated: 2024-12-30*
*Author: Set Selection Team*