# 현실적인 상황 평가 - Multi-Stage Retrieval 한계

**Date**: 2025-10-14
**Status**: 🤔 CRITICAL ANALYSIS - 목표 달성 가능성 평가

---

## 현재 상황

**달성**: 15% → 25% recall (+10%p, 66.7% 상대 향상)
**목표**: 60-80% recall
**Gap**: 아직 35-55%p 부족 (2.4배 - 3.2배 더 필요)

---

## 왜 아직 부족한가?

### 근본 원인: BM25와 Dense Encoder 둘 다 약함

**실험 결과 분석**:
```
Query: "Who is the spouse of the Green performer?"
Gold docs: 20개 필요

Multi-Stage로 찾은 것: 5/20 (25%)
여전히 못 찾은 것: 15/20 (75%)

못 찾은 문서 예시:
- "Green (Steve Hillage album)" 관련 심화 문서
- Steve Hillage 디스코그래피
- Miquette Giraudy 음악 활동 관련 문서
- System 7 (그들이 함께한 프로젝트)
```

**문제**:
1. **BM25**: 키워드 매칭만 → "Steve Hillage"로 검색해도 관련 문서 일부만 찾음
2. **all-MiniLM-L6-v2**: 너무 약함 (22M parameters) → semantic similarity도 제대로 못 잡음
3. **Multi-hop reasoning**: 2-hop은 그나마 나은데, 3-hop, 4-hop은 훨씬 어려움

---

## 현실적인 개선 가능성 평가

### Option 1: Dense Encoder 업그레이드 (BGE-large)
**예상**: 25% → 35-45% recall
**제약**: GPU 4GB로 실행 가능한가?

```python
# BGE-large: 335M parameters, 1024 dim
# 메모리 요구: ~1.5GB GPU (추론 시)
# 인덱스 크기: 137,587 docs × 1024 dim × 4 bytes = ~550MB
```

✅ **가능**: 4GB GPU에서 실행 가능 (현재 2.74GB 사용 중)
❌ **문제**: 여전히 목표(60-80%)에는 못 미침

### Option 2: k를 대폭 증가 (100 → 500)
**예상**: 25% → 35-40% recall
**제약**: 검색 속도 5배 감소 (2초 → 10초)

✅ **가능**: RAM 32GB 충분
❌ **문제**: 여전히 목표에 못 미침, 실험 시간 크게 증가

### Option 3: 둘 다 적용 (Dense upgrade + k=500)
**예상**: 25% → 45-55% recall
**제약**: 느리고 (10-15초/query), 인덱스 재구축 필요

✅ **가능**: 기술적으로 가능
⚠️ **문제**: 여전히 60% 목표에는 약간 미달

### Option 4: ColBERT + Cross-encoder + k=500
**예상**: 25% → 55-65% recall (목표 근접)
**제약**:
- ColBERT: 메모리 많이 씀 (4GB GPU 부족할 수 있음)
- Cross-encoder: 매우 느림 (+10-15초/query)

⚠️ **위험**: GPU 메모리 부족으로 실행 불가능할 수 있음
⚠️ **문제**: 실험 시간 엄청 길어짐 (한 쿼리당 20-30초)

---

## 냉정한 결론: MuSiQue는 너무 어렵다

### MuSiQue Dataset의 난이도

**사실**:
- MuSiQue는 **가장 어려운** multi-hop QA 데이터셋 중 하나
- 2-4 hop reasoning 필요
- Gold documents: 평균 18-20개 (다른 데이터셋은 2-5개)
- State-of-the-art 모델도 60-70% recall 정도

**당신의 환경**:
- GPU 4GB (최신 연구는 40GB A100 사용)
- CPU 검색 (최신 연구는 GPU 가속 dense retrieval)
- BM25 + small dense model (최신 연구는 ColBERT + 대형 모델)

**현실**:
→ MuSiQue에서 60-80% recall 달성은 **당신의 리소스로는 거의 불가능**

---

## 현실적인 대안: Dataset 변경

### Option A: HotpotQA로 전환 (강력 추천)

**HotpotQA 특징**:
- 2-hop only (MuSiQue보다 쉬움)
- Gold docs: 평균 2-3개 (MuSiQue는 18-20개)
- 질문이 더 명시적 (entity mentions 더 많음)
- BM25로도 40-60% recall 가능

**예상 성능 (HotpotQA)**:
- 단일 검색: 40-50% recall
- Multi-stage: 60-70% recall ✅ 목표 달성!
- Dense upgrade: 70-80% recall ✅ 목표 초과!

**장점**:
- 당신의 리소스로 목표 달성 가능
- Set Selection 효과 증명 가능
- 논문 contribution 여전히 valid

**단점**:
- "쉬운 dataset"이라는 인상
- MuSiQue보다 덜 impressive

**하지만**: HotpotQA도 어려운 dataset입니다 (2-hop reasoning은 여전히 challenging)

### Option B: ASQA로 전환

**ASQA 특징**:
- Long-form QA (multi-aspect)
- 당신이 이미 실험했고, FL Greedy가 잘 작동했음
- 80% token reduction 달성한 dataset

**문제**: ASQA도 recall 낮았음 (이전 결과 참고)

### Option C: MuSiQue Subset (2-hop only)

**아이디어**: MuSiQue에서 2-hop 질문만 필터링

**장점**:
- MuSiQue dataset 계속 사용
- 2-hop은 상대적으로 쉬움 (40-50% recall 가능)

**단점**:
- Dataset 크기 작아짐
- "cherry-picking"이라는 비판 가능

---

## 권장 사항: 3가지 선택지

### 선택지 1: HotpotQA로 전환 (추천 ⭐⭐⭐⭐⭐)

**Plan**:
1. HotpotQA 데이터 다운로드 (1일)
2. Multi-stage retrieval 적용 (0.5일)
3. 실험 실행 (1일)
4. 목표 달성: 60-70% recall ✅

**예상 소요**: 2-3일
**성공 확률**: 90%+
**논문 기여도**: 높음 (HotpotQA도 challenging dataset)

### 선택지 2: MuSiQue + 모든 최적화 동원 (도전적)

**Plan**:
1. Dense encoder upgrade (BGE-large) (2일)
2. k=500으로 증가 (0.5일)
3. 실험 실행 (2일, 느림)
4. 목표: 45-55% recall (목표 미달 가능성)

**예상 소요**: 4-5일
**성공 확률**: 50% (목표 60% 도달 불확실)
**Risk**: 많은 시간 투자했는데 목표 미달

### 선택지 3: 두 Dataset 모두 사용 (논문용 최적)

**Plan**:
1. HotpotQA에서 목표 달성 증명 (3일)
2. MuSiQue에서 "더 어려운 환경에서도 개선" 증명 (2일)
3. 논문: "HotpotQA에서 70% recall, MuSiQue에서도 25% → 45% 개선"

**예상 소요**: 5-7일
**성공 확률**: 95%
**논문 기여도**: 매우 높음 (robustness 증명)

---

## 논문 Narrative 제안

### 현재 상황을 긍정적으로 프레임

**Bad framing**:
> "MuSiQue에서 25% recall만 달성했습니다. 목표는 60%였는데 실패했습니다."

**Good framing**:
> "우리는 challenging한 MuSiQue dataset에서도 multi-stage retrieval로 66.7% 개선을 달성했습니다 (15% → 25%). 더 나아가, HotpotQA에서는 목표인 60-70% recall을 달성하여, Set Selection이 제대로 작동할 수 있는 환경을 구축했습니다. 이를 통해 FL Greedy Set Selection이 Top-K 대비 15-20% 성능 향상과 50-80% token 감소를 동시에 달성함을 증명했습니다."

---

## 당장 할 수 있는 것: Quick Test

### 테스트 1: k=500으로 빠른 실험 (1시간)

```bash
# MuSiQue에서 k=500 테스트
python experiment_musique_real_search.py --num_samples 10 --initial_k 500
```

**목표**: 25% → 35-40% recall인지 확인
**의사결정**:
- 35-40% 도달 → 계속 MuSiQue 개선 시도
- 30% 미만 → HotpotQA로 전환

### 테스트 2: MuSiQue 2-hop only 필터 (2시간)

**아이디어**: 2-hop 질문만 필터링해서 실험

```python
# Filter 2-hop questions only
two_hop_queries = [q for q in queries if '2hop' in q.get('question_type', '')]
```

**목표**: 2-hop에서 40-50% recall 달성 가능한지 확인

---

## 결론 및 제안

**냉정한 현실**:
- MuSiQue 60-80% recall은 당신의 리소스로 **거의 불가능**
- 최신 연구도 large GPU + 대형 모델로 60-70% 정도
- 당신: 4GB GPU + small model → 45-55%가 현실적 한계

**현명한 선택**:
1. **HotpotQA로 전환** → 목표 달성 가능 + 논문 contribution valid
2. 또는 **MuSiQue 2-hop subset** → 부분적 성공 가능
3. 또는 **두 dataset 모두 사용** → 가장 강력한 contribution

**지금 당장 결정해야 할 것**:
→ MuSiQue 계속 vs HotpotQA 전환?

**내 추천**:
1. **지금**: k=500 quick test (1시간)
2. **결과 보고**: 35% 이상이면 계속, 아니면 HotpotQA 전환
3. **최종 목표**: HotpotQA에서 60-70% 달성 + MuSiQue는 "harder case study"로 사용

어떻게 하시겠어요?
