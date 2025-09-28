# 🔬 비교 실험 가이드

## 📋 실험 개요

SETR 논문 방법론에 따라 **Top-k Ranking vs Set Selection** 성능을 비교하는 실험입니다.

## 🎯 실험 목표

1. **Set Selection이 Top-k보다 우수함을 증명**
2. **더 적은 문서로 더 높은 성능 달성 확인**
3. **다양성과 커버리지 개선 검증**

## 🏗️ 실험 구조

```
실험 파이프라인:
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  데이터 로드   │ →  │   검색 수행    │ →  │  메트릭 계산   │
└──────────────┘     └──────────────┘     └──────────────┘
                            ↓
                    ┌────────────────┐
                    │  Top-k Ranking  │
                    └────────────────┘
                            vs
                    ┌────────────────┐
                    │  Set Selection  │
                    └────────────────┘
```

## 📊 실험 방법

### **1단계: 간단한 시뮬레이션 실험**
```bash
# 시뮬레이션으로 전체 프로세스 확인
py experiment_comparison.py
```

이 실험은:
- HotpotQA, MuSiQue, QReCC 데이터 각 100개 샘플
- Top-k (k=5) vs Set Selection 비교
- F1, Diversity, Coverage 등 메트릭 계산

### **2단계: 실제 모델 연결 실험**

`experiment_real.py` 생성:

```python
# 실제 모델 연결 버전
from src.retriever_enhanced import EnhancedHybridRetriever
from src.iri_extractor_2025 import IRIExtractor
from src.unified_optimizer import UnifiedOptimizer

class RealExperiment:
    def __init__(self):
        self.retriever = EnhancedHybridRetriever()
        self.iri_extractor = IRIExtractor()
        self.optimizer = UnifiedOptimizer()

    def run_real_comparison(self, query):
        # 1. IRI 추출
        iri = self.iri_extractor.extract(query)

        # 2. 후보 검색 (Top-20)
        candidates = self.retriever.retrieve(query, k=20)

        # 3. Top-k 선택
        topk_results = candidates[:5]

        # 4. Set Selection
        ss_results = self.optimizer.select_set(
            candidates, iri, max_k=5
        )

        return topk_results, ss_results
```

### **3단계: 대규모 벤치마킹**

```python
# 전체 데이터셋에 대한 벤치마킹
def benchmark_full_dataset():
    datasets = {
        "hotpotqa": 7405,     # validation set
        "musique": 2417,      # dev set
        "qrecc": 1000         # sample
    }

    for dataset, num_samples in datasets.items():
        run_benchmark(dataset, num_samples)
```

## 📈 평가 메트릭

### **주요 메트릭**

1. **Answer Quality**
   - F1 Score: 답변의 정확도
   - Exact Match: 완전 일치 비율

2. **Retrieval Quality**
   - Precision: 검색 정확도
   - Recall: 검색 재현율
   - Coverage: 정보 커버리지

3. **Efficiency**
   - Avg Documents: 평균 문서 수
   - Token Usage: 토큰 사용량
   - Processing Time: 처리 시간

4. **Diversity**
   - Diversity Score: 문서 간 다양성
   - Redundancy: 중복도 (낮을수록 좋음)

## 🔧 실험 커스터마이징

### **파라미터 조정**

```python
# experiment_comparison.py 수정

# Top-k 파라미터
K_VALUES = [3, 5, 7, 10]  # 다양한 k 값 테스트

# Set Selection 파라미터
FL_ALGORITHMS = [
    "greedy",      # 빠른 탐욕 알고리즘
    "rigorous",    # 정확한 수학적 최적화
    "clustered",   # 클러스터 기반
    "hybrid",      # 복합 접근
    "adaptive"     # 적응적 선택
]

# 실험 설정
EXPERIMENT_CONFIG = {
    "num_samples": 100,      # 샘플 수
    "num_candidates": 20,    # 후보 문서 수
    "max_selection": 5,      # 최대 선택 수
    "random_seed": 42        # 재현성을 위한 시드
}
```

### **실제 검색 모델 연결**

```python
# src/retriever_enhanced.py의 함수 임포트
from src.retriever_enhanced import EnhancedHybridRetriever

# experiment_comparison.py 수정
def baseline_topk_retrieval(self, query: str, k: int = 5):
    """실제 Enhanced Retriever 사용"""
    retriever = EnhancedHybridRetriever()
    results = retriever.retrieve_multimodal(query, k=20)
    return results[:k]  # Top-k 선택

def set_selection_retrieval(self, query: str, k: int = 5):
    """실제 Set Selection 사용"""
    retriever = EnhancedHybridRetriever()
    iri_extractor = IRIExtractor()
    optimizer = UnifiedOptimizer()

    # IRI 기반 집합 선택
    iri = iri_extractor.extract(query)
    candidates = retriever.retrieve_multimodal(query, k=20)
    selected = optimizer.optimize_set(candidates, iri, k)

    return selected
```

## 📊 예상 실험 결과

### **시뮬레이션 결과 (experiment_comparison.py)**
```
HOTPOTQA
- F1 Score: 0.620 → 0.720 (+16.1%)
- Diversity: 0.400 → 0.600 (+50.0%)
- 평균 문서 수: 5.0 → 3.0 (-40.0%)

MUSIQUE
- F1 Score: 0.615 → 0.695 (+13.0%)
- Diversity: 0.420 → 0.580 (+38.1%)
- 평균 문서 수: 5.0 → 2.8 (-44.0%)
```

### **실제 모델 예상 결과**
```
성능 개선:
- F1: +10-15%
- Diversity: +35-45%
- Efficiency: -40-50% 문서 수
- Token Usage: -50-60%
```

## 🚀 실행 명령어

### **1. 빠른 시작 (시뮬레이션)**
```bash
# 기본 실험 실행
py experiment_comparison.py

# 결과 확인
cat experiment_results.json
```

### **2. 실제 모델 실험**
```bash
# 의존성 확인
py -c "from src.retriever_enhanced import EnhancedHybridRetriever; print('✅ Ready')"

# 실제 실험 실행
py experiment_real.py
```

### **3. 결과 시각화**
```python
import json
import matplotlib.pyplot as plt

# 결과 로드
with open('experiment_results.json') as f:
    results = json.load(f)

# 그래프 생성
# ... (시각화 코드)
```

## 📝 보고서 생성

실험 완료 후 자동으로 생성되는 파일들:
- `experiment_results.json`: 원시 실험 데이터
- `experiment_report.md`: 요약 보고서
- `figures/`: 그래프 및 차트 (선택사항)

## ⚡ 최적화 팁

1. **GPU 사용**: CUDA 가능 시 자동 활용
2. **배치 처리**: 여러 쿼리 동시 처리
3. **캐싱**: 임베딩 결과 캐싱으로 속도 향상
4. **병렬 처리**: 멀티프로세싱 활용

## 🎯 성공 기준

실험이 성공적이려면:
- ✅ Set Selection F1 > Top-k F1 (+10% 이상)
- ✅ 평균 문서 수 40% 이상 감소
- ✅ Diversity 30% 이상 개선
- ✅ 재현 가능한 결과

---

**지금 바로 `py experiment_comparison.py` 실행해서 실험을 시작하세요!**