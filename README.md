# 🚀 SetSelection MultiModal RAG

**Set Selection 기반 다중모달 검색 증강 생성 시스템**

> ⚠️ **먼저 읽어보세요!**
>
> 📋 **최신 작업 로그**: **[`worklog/`](./worklog/)** 폴더에서 최근 작업 내용을 확인하세요!
>
> 📅 프로젝트의 실험 계획과 진행 상황은 **[`plan/`](./plan/)** 폴더를 확인하세요.


## 📌 프로젝트 개요

SETR (Shifting from Ranking to Set Selection for Retrieval Augmented Generation) 논문을 기반으로 한 차세대 MultiModal RAG 시스템입니다. 전통적인 Top-k 랭킹 방식을 넘어서 정보 요구사항 기반 집합 선택을 통해 검색 품질과 효율성을 극대화합니다.

## ✨ 핵심 특징

- **🔍 Enhanced Hybrid Retrieval**: BM25 + ModernBERT + SigLIP 통합 검색
- **🎯 IRI System**: Information Requirement Identification (Qwen3-1.7B)
- **📊 Set Selection**: 5가지 Facility Location 알고리즘
- **🖼️ MultiModal Support**: 텍스트 + 이미지/차트 동시 검색
- **⚡ GPU Optimized**: 4GB 메모리 제약 대응

## 🏗️ 시스템 아키텍처

```
Query → IRI Extractor → Enhanced Retriever → Set Selection → Optimized Results
          ↓                    ↓                   ↓
      Qwen3-1.7B        BM25+ModernBERT      FL Algorithms
```

## 📦 데이터셋

### 현재 데이터
- **QReCC**: 63,501개 대화형 질답
- **ChartQA**: 32,719개 차트 이미지-질문 쌍

### SETR 벤치마크 데이터
- **HotpotQA**: 97,852개 다중홉 질문
- **MuSiQue**: 74,963개 추론 질문
- **2WikiMultiHopQA**: Wikipedia+Wikidata

## 🔧 설치 방법

```bash
# 의존성 설치
py -m pip install torch transformers rank-bm25 loguru datasets pillow numpy chromadb

# SETR 데이터셋 다운로드
py download_setr_fixed.py
py download_musique.py
```

## 🧪 테스트 실행

```bash
# 기본 검색 테스트
py test_search_simple.py

# Enhanced 시스템 테스트
py test_enhanced_simple.py

# 전체 기능 테스트
py test_core_functionality.py
```

## 📊 예상 성능 향상

| 메트릭 | Top-k Ranking | Set Selection | 개선율 |
|--------|--------------|---------------|--------|
| F1 Score | 0.65 | 0.72 | +10.8% |
| Diversity | 0.45 | 0.61 | +35.6% |
| Avg Docs | 5.0 | 2.9 | -42% |
| Token Usage | 2,672 | 1,240 | -54% |

## 📁 프로젝트 구조

```
SetSelection_MultiModal_RAG/
├── src/                # 핵심 소스 코드
│   ├── rl_policy.py    # RL Policy Network
│   ├── rl_agent.py     # RL Training Agent
│   ├── fl_greedy.py    # Facility Location Greedy
│   └── ...
├── plan/              # 📋 실험 계획 및 분석 (먼저 확인!)
│   
│   
├── datasets/          # 데이터셋
├── results/           # 실험 결과
├── models/            # 학습된 모델
├── worklog/           # 작업 문서 및 로그
├── train_rl_selector.py      # RL 학습 스크립트
├── split_musique_data.py     # 데이터 분할
├── compare_fixed_vs_rl.py    # 성능 비교
└── README.md          # 이 파일
```

## 📚 참고 자료

- [SETR 논문](https://github.com/LGAI-Research/SetR)
- [프로젝트 문서](./worklog/)

## 🤝 기여

이 프로젝트는 연구 목적으로 개발되었습니다.

---

**Last Updated**: 2024-09-25
**Status**: 95% Complete - 비교 실험 준비 완료