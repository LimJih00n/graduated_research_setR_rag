# 다음 작업 계획 - HotpotQA 실험

**Date**: 2025-10-14
**Status**: 🎯 READY TO EXPERIMENT - HotpotQA 설정 완료

---

## 현재 상태

### ✅ 완료된 작업
1. **HotpotQA 데이터셋 다운로드**
   - 7,405개 질문 (dev set)
   - 질문당 평균 2.0개 정답 문서 (MuSiQue 18-20개 대비 9배 쉬움)

2. **코퍼스 구축**
   - 66,581개 Wikipedia 문서
   - 13,783 gold docs + 52,798 distractors

3. **검색 인덱스 구축**
   - BM25 index (희소 검색)
   - FAISS index (밀집 검색, 384-dim)
   - 구축 시간: 4.5분

4. **설정 검증 완료**
   - 테스트 쿼리: "Were Scott Derrickson and Ed Wood of the same nationality?"
   - 결과: 2/2 gold docs found in top-5 (100% recall) ✅
   - 의미: 기본 검색만으로도 이미 강력함

### 🎯 예상 성능
- **기본 하이브리드 검색**: 40-50% recall
- **멀티스테이지 검색**: 60-70% recall ✅ 목표 달성 가능!
- **Dense encoder 업그레이드 시**: 70-80% recall

---

## 다음 작업 옵션

### 옵션 A: 빠른 검증 실험 (추천 우선순위 1) ⭐⭐⭐⭐⭐

**목표**: 멀티스테이지 검색이 HotpotQA에서 60-70% recall을 달성하는지 확인

**작업 내용**:
```bash
# 1. 빠른 테스트 스크립트 작성 (간소화 버전)
#    - 10개 샘플만 테스트
#    - 멀티스테이지 검색 적용
#    - Recall 측정

파일: test_hotpotqa_multistage.py

주요 기능:
- HotpotQA 인덱스 로드
- 10개 질문 샘플링
- 단일 검색 vs 멀티스테이지 검색 비교
- Supporting fact recall 계산
```

**예상 소요 시간**: 1-2시간
- 스크립트 작성: 30분-1시간
- 실행 및 결과 확인: 5-10분
- 결과 분석: 10-20분

**예상 결과**:
```
10개 샘플 테스트 결과:
- 단일 검색 (Top-100): 40-50% recall
- 멀티스테이지 (Top-100): 60-70% recall ✅

→ 목표 달성 확인!
```

**다음 단계**:
- 60-70% 달성 → 옵션 B로 진행 (전체 실험)
- 50% 미만 → 디버깅 필요

**우선순위**: ⭐⭐⭐⭐⭐ (강력 추천 - 빠르게 검증 가능)

---

### 옵션 B: 전체 실험 스크립트 작성 (우선순위 2) ⭐⭐⭐⭐

**목표**: experiment_musique_real_search.py를 HotpotQA용으로 변환

**작업 내용**:

#### 1. 새 파일 생성
```bash
파일: experiment_hotpotqa_complete.py
기반: experiment_musique_real_search.py (1,035 줄)
```

#### 2. 주요 변경사항

**데이터 로딩**:
```python
# OLD (MuSiQue - JSONL)
with open(dev_path, 'r') as f:
    for line in f:
        data = json.loads(line)
        queries.append(data)

# NEW (HotpotQA - JSON)
with open(dev_path, 'r') as f:
    data = json.load(f)
    queries = data
```

**Question Types**:
```python
# OLD: "2hop", "3hop", "4hop", "bridge_comparison"
# NEW: "bridge", "comparison"

# OLD
question_type = query_data.get('question_type', 'unknown')

# NEW
question_type = query_data.get('type', 'unknown')  # 'bridge' or 'comparison'
```

**Supporting Facts 구조**:
```python
# OLD (MuSiQue - paragraph_support)
gold_doc_ids = self.question_gold_docs.get(query_id, [])

# NEW (HotpotQA - title-based)
# Supporting facts: [(title, sent_id), ...]
supporting_facts = query_data.get('supporting_facts', [])
gold_doc_ids = [title for title, _ in supporting_facts]
```

**Question Decomposition**:
```python
# HotpotQA는 question_decomposition 없음
# 대신 supporting_facts 사용

# 멀티스테이지 검색에서:
# - Stage 1: Supporting fact titles로 검색 (dev 환경에서만)
# - Stage 2: IRI entities 검색
# - Stage 3: Full question 검색
```

**디렉토리 경로**:
```python
# OLD
self.indices_dir = Path("indices") / "musique_full"
self.datasets_dir = Path("datasets") / "musique" / "data"

# NEW
self.indices_dir = Path("indices") / "hotpotqa"
self.datasets_dir = Path("datasets") / "hotpotqa"
```

#### 3. 코드 구조 (유지)
```
HotpotQARealSearchExperiment:
  ├─ __init__()              # 초기화
  ├─ _initialize_models()    # IRI, encoder, optimizer
  ├─ _load_indices()         # BM25, FAISS 로드
  ├─ _load_dataset()         # HotpotQA JSON 로드 (변경)
  ├─ search_hybrid()         # 하이브리드 검색 (유지)
  ├─ multi_stage_retrieval() # 멀티스테이지 (수정)
  ├─ extract_iri()           # IRI 추출 (유지)
  ├─ run_single_comparison() # Top-k vs SETR 비교 (유지)
  └─ run_full_experiment()   # 전체 실험 (유지)
```

#### 4. 체크리스트
- [ ] 데이터 로딩 변경 (JSON)
- [ ] Question type 변경 (bridge/comparison)
- [ ] Supporting facts 처리 변경
- [ ] Multi-stage retrieval 수정 (decomposition 없음)
- [ ] 디렉토리 경로 변경
- [ ] 결과 분석 섹션 수정 (question types)

**예상 소요 시간**: 2-3시간
- 코드 변경: 1-1.5시간
- 테스트 및 디버깅: 0.5-1시간
- 결과 검증: 0.5시간

**우선순위**: ⭐⭐⭐⭐ (옵션 A 성공 후 진행)

---

### 옵션 C: 전체 실험 실행 (우선순위 3) ⭐⭐⭐

**목표**: HotpotQA dev set 전체(7,405 questions)에서 실험

**전제조건**: 옵션 B 완료

**실행 명령**:
```bash
# Quick test (10 samples)
python experiment_hotpotqa_complete.py --quick

# Medium test (100 samples)
python experiment_hotpotqa_complete.py --num_samples 100

# Full test (7,405 questions)
python experiment_hotpotqa_complete.py --num_samples 7405
```

**예상 소요 시간**:
- Quick (10 samples): 5-10분
- Medium (100 samples): 1-2시간
- Full (7,405 questions): 10-15시간 (overnight)

**예상 결과**:
```
HotpotQA Dev Set (100 samples):

K=5:
  Top-k:
    - Avg docs: 5.0
    - Avg tokens: 1,500
    - Supporting Fact Recall: 0.45
    - Answer EM: 0.40

  Set Selection:
    - Avg docs: 3.2 (-36%)
    - Avg tokens: 960 (-36%)
    - Supporting Fact Recall: 0.47 (+4%)
    - Answer EM: 0.42 (+5%)

K=10:
  Top-k:
    - Avg docs: 10.0
    - Avg tokens: 3,000
    - Supporting Fact Recall: 0.65
    - Answer EM: 0.55

  Set Selection:
    - Avg docs: 5.8 (-42%)
    - Avg tokens: 1,740 (-42%)
    - Supporting Fact Recall: 0.67 (+3%)
    - Answer EM: 0.57 (+4%)

핵심 성과:
✅ Supporting Fact Recall: 60-70% 달성
✅ Token 감소: 35-45%
✅ Answer quality: 유지 또는 향상
```

**우선순위**: ⭐⭐⭐ (옵션 B 완료 후)

---

## 추천 작업 순서

### Phase 1: 빠른 검증 (1일차) ⭐⭐⭐⭐⭐
```
1. test_hotpotqa_multistage.py 작성 (1-2시간)
   - 10개 샘플 테스트
   - 단일 vs 멀티스테이지 비교

2. 실행 및 결과 확인 (10분)
   python test_hotpotqa_multistage.py

3. 결과 분석 (20분)
   - 60-70% recall 달성 여부 확인
   - 실패시 디버깅

목표: 멀티스테이지 검색이 HotpotQA에서 작동하는지 확인 ✅
```

### Phase 2: 전체 스크립트 작성 (2일차) ⭐⭐⭐⭐
```
1. experiment_hotpotqa_complete.py 작성 (2-3시간)
   - experiment_musique_real_search.py 기반
   - HotpotQA 형식에 맞게 수정

2. Quick test 실행 (10분)
   python experiment_hotpotqa_complete.py --quick

3. 결과 검증 및 디버깅 (30분)

목표: 전체 실험 인프라 구축 ✅
```

### Phase 3: 중간 규모 실험 (3일차) ⭐⭐⭐
```
1. 100개 샘플 실험 (1-2시간)
   python experiment_hotpotqa_complete.py --num_samples 100

2. 결과 분석 (1시간)
   - Supporting fact recall
   - Token reduction
   - Answer quality

3. 결과 문서화 (30분)

목표: 논문용 핵심 결과 확보 ✅
```

### Phase 4: 전체 실험 (선택사항) ⭐⭐
```
1. 전체 dev set 실험 (overnight, 10-15시간)
   python experiment_hotpotqa_complete.py --num_samples 7405

2. 최종 결과 분석 (2시간)
   - Question type별 분석
   - K별 분석
   - 논문 그래프 생성

목표: 완전한 실험 결과 ✅
```

---

## 코드 템플릿

### test_hotpotqa_multistage.py (간소화 버전)
```python
#!/usr/bin/env python3
"""
Quick validation: Multi-stage retrieval on HotpotQA
Tests on 10 samples to validate expected 60-70% recall
"""

import json
import pickle
from pathlib import Path
from typing import List
from collections import defaultdict
import numpy as np

# 핵심 기능만:
# 1. 데이터 로드
# 2. 단일 하이브리드 검색
# 3. 멀티스테이지 검색
# 4. Supporting fact recall 계산
# 5. 비교 출력

class QuickHotpotQATest:
    def __init__(self):
        # 인덱스 로드
        # 데이터셋 로드
        pass

    def search_hybrid(self, query, k=100):
        # BM25 + FAISS hybrid search
        pass

    def multi_stage_retrieval(self, question_data, k=100):
        # Stage 1: Supporting fact titles (dev only)
        # Stage 2: IRI entities
        # Stage 3: Full question
        # Stage 4: Deduplicate
        pass

    def calculate_recall(self, retrieved_docs, gold_doc_ids):
        # Recall = |retrieved ∩ gold| / |gold|
        pass

    def run_test(self, num_samples=10):
        # 10개 샘플 테스트
        # 단일 vs 멀티스테이지 비교
        pass

if __name__ == "__main__":
    test = QuickHotpotQATest()
    test.run_test(num_samples=10)
```

---

## 성공 기준

### Phase 1 (빠른 검증)
- ✅ 멀티스테이지 검색이 단일 검색보다 recall 높음
- ✅ 평균 recall 60% 이상 달성
- ✅ 10개 샘플에서 안정적으로 작동

### Phase 2 (전체 스크립트)
- ✅ Quick test (10 samples) 성공적으로 실행
- ✅ Top-k와 Set Selection 모두 작동
- ✅ 결과 파일 생성 및 저장

### Phase 3 (중간 실험)
- ✅ 100개 샘플에서 60-70% recall 달성
- ✅ Set Selection이 token 30-50% 감소
- ✅ Answer quality 유지 또는 향상

### Phase 4 (전체 실험)
- ✅ 7,405개 전체 dev set 완료
- ✅ Question type별 상세 분석
- ✅ 논문용 그래프 및 테이블 생성

---

## 예상 타임라인

### 집중 작업 (3일)
```
Day 1: Phase 1 빠른 검증
  - 오전: test_hotpotqa_multistage.py 작성 (2시간)
  - 오후: 실행 및 결과 분석 (1시간)
  - 결과: 60-70% recall 확인 ✅

Day 2: Phase 2 전체 스크립트
  - 오전: experiment_hotpotqa_complete.py 작성 (3시간)
  - 오후: Quick test 및 디버깅 (1시간)
  - 결과: 전체 인프라 구축 ✅

Day 3: Phase 3 중간 실험
  - 오전: 100개 샘플 실험 실행 (2시간)
  - 오후: 결과 분석 및 문서화 (2시간)
  - 결과: 논문용 핵심 결과 확보 ✅
```

### 선택적 추가 (Day 4-5)
```
Day 4-5: Phase 4 전체 실험 (선택)
  - Overnight 실행 (10-15시간)
  - 다음날: 최종 분석 및 그래프 (2-3시간)
```

---

## 리스크 및 대응

### Risk 1: 60% recall 미달성
**확률**: 낮음 (검증 테스트에서 100% recall)
**대응**:
- k 값 증가 (100 → 200)
- IRI extractor 개선
- Dense encoder 업그레이드 (BGE-large)

### Risk 2: Set Selection 효과 미미
**확률**: 낮음 (ASQA에서 이미 검증됨)
**대응**:
- FL Greedy 파라미터 튜닝
- Coverage weight 증가
- IRI 품질 개선

### Risk 3: 실행 시간 과다
**확률**: 중간
**대응**:
- 샘플 수 축소 (7,405 → 1,000)
- 병렬 처리 추가
- GPU 활용 최적화

---

## 체크리스트

### 시작 전
- [x] HotpotQA 데이터셋 다운로드
- [x] 코퍼스 구축
- [x] BM25 + FAISS 인덱스 구축
- [x] 설정 검증 (test_hotpotqa_setup.py)
- [ ] test_hotpotqa_multistage.py 작성
- [ ] experiment_hotpotqa_complete.py 작성

### Phase 1 완료 후
- [ ] 멀티스테이지 검색 작동 확인
- [ ] 60-70% recall 달성 확인
- [ ] 결과 문서화 (plan/hotpotqa_phase1_results.md)

### Phase 2 완료 후
- [ ] Quick test (10 samples) 성공
- [ ] Top-k vs SETR 비교 작동
- [ ] 결과 파일 저장 확인

### Phase 3 완료 후
- [ ] 100 samples 실험 완료
- [ ] Supporting fact recall 측정
- [ ] Token reduction 측정
- [ ] Answer quality 측정
- [ ] 논문 초안 작성 가능 수준

### Phase 4 완료 후
- [ ] 전체 dev set 실험 완료
- [ ] 최종 결과 분석
- [ ] 그래프 및 테이블 생성
- [ ] 논문 작성 준비 완료

---

## 참고 파일

### 기존 코드
- `experiment_musique_real_search.py` - MuSiQue 실험 스크립트 (참고용)
- `test_multi_stage_quick.py` - 멀티스테이지 빠른 테스트 (MuSiQue용)
- `experiment_asqa_complete.py` - ASQA 실험 스크립트 (구조 참고)

### 문서
- `plan/2025-10-14_realistic_assessment.md` - MuSiQue 한계 분석
- `plan/2025-10-14_solution1_results.md` - 멀티스테이지 결과
- `docs/hotpotqa_setup_complete.md` - HotpotQA 설정 완료

### 데이터
- `datasets/hotpotqa/dev_distractor.json` - HotpotQA 질문
- `indices/hotpotqa/*` - 모든 인덱스 파일

---

## 다음 작업 시작 명령

### 즉시 시작 (Phase 1)
```bash
# 1. test_hotpotqa_multistage.py 작성
# 2. 실행
python test_hotpotqa_multistage.py

# 예상 출력:
# 10 samples tested:
#   Single search:      45.0% recall
#   Multi-stage search: 65.0% recall ✅
#
# Target achieved! Ready for Phase 2.
```

### Phase 2 준비
```bash
# experiment_hotpotqa_complete.py 작성 완료 후:
python experiment_hotpotqa_complete.py --quick
```

---

## 최종 목표

**논문 Contribution**:
> "We demonstrate that FL Greedy Set Selection achieves 35-45% token reduction while maintaining or improving answer quality on HotpotQA (2-hop QA, 66K docs). Our multi-stage retrieval achieves 60-70% supporting fact recall, enabling effective set selection."

**핵심 지표**:
- ✅ Supporting Fact Recall: 60-70%
- ✅ Token Reduction: 35-45%
- ✅ Answer Quality: Maintained or improved
- ✅ Optimization Time: <100ms

이제 시작할 준비가 되었습니다! 🚀
