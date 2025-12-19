# Set Selection 기반 RAG 문서 선택 최적화

**POSTECH 컴퓨터공학과 과제연구 (2025 가을학기)**

> Set Selection 패러다임을 적용한 Retrieval-Augmented Generation 문서 선택 최적화 연구

## 연구 개요

기존 RAG 시스템의 Top-k Ranking 방식은 개별 문서의 관련성만 고려하여 정보 중복과 핵심 정보 누락 문제가 발생한다. 본 연구는 **Set Selection** 패러다임을 적용하여 문서 집합 전체의 정보 커버리지를 최적화하는 방법을 구현하고 검증하였다.

### 핵심 아이디어

```
Top-k: argmax_{|S|=k} Σ sim(q, d)     # 개별 문서 점수 합 최대화
SetR:  argmax_{|S|≤k} f(S)            # 집합 전체 품질 함수 최대화
```

## 실험 결과 (실제 측정값)

### 전체 성능 요약 (HotpotQA 1,000 샘플)

| 메트릭 | Top-k | SetR | 변화 |
|--------|-------|------|------|
| SF Recall | 0.846 | 0.783 | -7.5% |
| SF Precision | 0.201 | 0.238 | **+18.1%** |
| SF F1 Score | 0.314 | 0.360 | **+14.6%** |
| Answer EM | 0.430 | 0.403 | -2.8% |
| 토큰 사용량 | 848.5 | 622.4 | **-26.7%** |

### k값별 상세 결과

| k | 방법 | SF Recall | SF Precision | Avg Docs | Avg Tokens |
|---|------|-----------|--------------|----------|------------|
| 5 | Top-k | 0.785 | 0.314 | 5.0 | 390 |
| 5 | SetR | 0.743 | 0.341 | 4.4 | 359 |
| 10 | Top-k | 0.858 | 0.172 | 10.0 | 844 |
| 10 | SetR | 0.790 | 0.226 | 7.0 | 576 |
| 15 | Top-k | 0.895 | 0.119 | 15.0 | 1,311 |
| 15 | SetR | 0.815 | 0.148 | 11.0 | 932 |

### 데이터셋별 성능 (기말보고서 결과, 각 100샘플 × 3 k값)

| 데이터셋 | 알고리즘 | EM | 특이사항 |
|----------|----------|-----|----------|
| **MuSiQue** | Top-k | 22.0% | 복잡한 2-4 hop 추론 |
| | FL-Greedy | **27.7%** | **+5.7%p** (p=0.009) |
| HotpotQA | Top-k | 57.0% | 2-hop, 10개 문서 |
| | FL-Greedy | 56.3% | -0.7%p |
| MultiHop-RAG | Top-k | 73.3% | 뉴스 기사 기반 |
| | Simple-ICAS | 70.7% | -2.7%p, **토큰 44% 절감** |

**핵심 발견**: MuSiQue에서 FL-Greedy가 통계적으로 유의한 성능 향상 (p=0.009)

## 프로젝트 구조

```
SetSelection_MultiModal_RAG/
│
├── src/                          # 핵심 소스 코드
│   ├── fl_greedy.py              # Facility Location Greedy 알고리즘
│   ├── fl_greedy_rigorous.py     # 개선된 FL-Greedy (Submodular 최적화)
│   ├── iri_extractor.py          # Information Requirement 추출기
│   ├── iri_extractor_gpt5.py     # GPT-4o-mini 기반 IRI 추출
│   ├── retriever.py              # BM25 기반 문서 검색기
│   ├── retriever_enhanced.py     # 향상된 하이브리드 검색기
│   ├── answer_generator.py       # LLM 답변 생성기
│   ├── evaluation_harness.py     # 평가 프레임워크
│   ├── data_loaders.py           # 데이터셋 로더
│   ├── data_structures.py        # 데이터 구조 정의
│   ├── objective_function_v2.py  # SetR 목적 함수
│   └── unified_optimizer.py      # 통합 최적화기
│
├── exp_real/                     # 실험 환경 및 결과
│   ├── colab_bge_experiment_FIXED/  # Colab 실험 패키지
│   │   ├── notebooks/            # 실험 노트북
│   │   ├── src_package/          # 배포용 소스 패키지
│   │   └── configs/              # 실험 설정
│   └── results_recent/           # 최신 실험 결과
│
├── results/                      # 전체 실험 결과
│   ├── checkpoint_k*.json        # k값별 실험 결과
│   ├── publication/              # 논문용 그래프
│   └── generalization/           # 일반화 실험 결과
│
├── record/                       # 연구 기록
│   ├── 기말보고서_*.md           # 최종 보고서
│   ├── fig*.png                  # 보고서용 그래프
│   └── 2025-*_*.md               # 분석 리포트
│
├── datasets/                     # 데이터셋
│   └── multihop_rag/             # MultiHop-RAG 데이터
│
├── worklog/                      # 작업 로그
├── plan/                         # 실험 계획
└── papers/                       # 참고 논문
```

## 실험 워크플로우

### 1단계: 환경 설정

```bash
# 의존성 설치
pip install torch transformers rank-bm25 loguru datasets pillow numpy

# OpenAI API 키 설정 (GPT-4o-mini IRI 추출용)
export OPENAI_API_KEY="your-api-key"
```

### 2단계: 데이터셋 준비

```bash
# HotpotQA, MuSiQue 데이터셋은 HuggingFace에서 자동 로드
# MultiHop-RAG는 수동 다운로드 필요
python download_evaluation_datasets.py
```

### 3단계: 실험 실행

```bash
# 기본 실험 (HotpotQA)
python run_experiment_20251028_reproduce.py

# MuSiQue 데이터셋 실험
python experiment_musique_complete.py

# 통계적 유의성 포함 실험
python experiment_with_statistics.py
```

### 4단계: 결과 분석

```bash
# 결과 분석 및 시각화
python analyze_results_1000samples.py

# 논문용 그래프 생성
python create_publication_figures.py
```

## 구현된 알고리즘

### 1. FL-Greedy (Facility Location Greedy)

Submodular 최적화 기반 문서 선택. 정보 커버리지 최대화.

```python
# src/fl_greedy_rigorous.py
f(S) = Σ_q max_{d∈S} sim(q, d)  # 각 IRI 요구사항의 최대 커버리지 합
```

### 2. Simple-ICAS (IRI Coverage-Aware Selection)

효율성 중심의 조기 종료 전략. 토큰 사용량 최소화.

```python
# 커버리지가 threshold 이상이면 조기 종료
if coverage >= threshold or marginal_gain < epsilon:
    break
```

### 3. Top-k Baseline

기존 방식. 유사도 상위 k개 문서 선택.

## 주요 발견

1. **복잡한 Multi-hop 질문에서 효과적**: MuSiQue에서 FL-Greedy가 5.7%p 향상 (p=0.009)

2. **효율성-성능 트레이드오프**: Simple-ICAS는 토큰 29.5% 절감, 성능 1.9%p 하락

3. **최적 운용점**: k=10에서 가장 균형잡힌 성능 (토큰 31.8% 절감, 성능 유지)

4. **후보 문서 풀 크기의 중요성**: 문서 풀이 작으면 (HotpotQA 10개) Set Selection 효과 제한적

## 참고 문헌

- Lee, H., et al. (2025). "Shifting from Ranking to Set Selection for Retrieval Augmented Generation"
- Yang, Z., et al. (2018). "HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering"
- Trivedi, H., et al. (2022). "MuSiQue: Multihop Questions via Single-hop Question Composition"

## 연구자 정보

- **이름**: 임지훈
- **학번**: 20200071
- **소속**: POSTECH 컴퓨터공학과
- **지도교수**: 유환조 교수님

---

**Last Updated**: 2025-12-19
