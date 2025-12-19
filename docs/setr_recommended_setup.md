# SETR 연구를 위한 권장 데이터셋 및 Corpus 설정 🎯

## 📚 연구 배경
**SETR (Shifting from Ranking to Set Selection for RAG)**
- 기존 Top-k 랭킹 방식의 한계를 극복
- 정보 요구사항을 명시적으로 식별하여 최적 문서 집합 선택
- Multi-hop QA에서 3.8%-4.6% 높은 precision 달성

## 🎯 공식 벤치마크 데이터셋

### 1. **HotpotQA** ⭐ (가장 추천)
- **크기**: 113K QA 쌍
- **특징**: Multi-hop reasoning, Supporting facts 제공
- **설정**:
  - Distractor: 10개 문단 제공 (빠른 실험)
  - FullWiki: 전체 Wikipedia 검색 (실제 시나리오)
- **다운로드**:
  ```bash
  # Training set (535MB)
  wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json

  # Dev set - distractor (44MB) - 빠른 실험용
  wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json

  # Dev set - fullwiki (45MB) - 실제 검색
  wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_fullwiki_v1.json
  ```

### 2. **MuSiQue**
- **크기**: 25K QA 쌍
- **특징**: 2-4 hop reasoning, Connected reasoning chains
- **장점**: 추론 과정 설명 강조
- **Hugging Face**: `StonyBrookNLP/musique`

### 3. **2WikiMultiHopQA**
- **특징**: Wikipedia + Wikidata 통합
- **질문 유형**: comparison, inference, compositional, bridge
- **GitHub**: `Alab-NII/2wikimultihop`

### 4. **MultiHopRAG** (최신)
- **크기**: 2,556 queries
- **특징**: 2-4개 문서에 증거 분산
- **장점**: 실제 RAG 시나리오 반영
- **Hugging Face**: `yixuantt/MultiHopRAG`

## 💡 실험 설정 권장사항

### A. 빠른 개발/테스트 (추천) ✅
```python
config = {
    'dataset': 'HotpotQA-distractor',
    'corpus_size': '10 paragraphs per query',
    'num_samples': 1000,
    'retrieval': 'dense only (FAISS)',
    'expected_time': '10-30분'
}
```
**장점**:
- 빠른 반복 실험
- 제공된 distractor로 검색 부담 최소화
- Supporting facts로 정확한 평가

### B. 실제 시나리오 평가
```python
config = {
    'dataset': 'HotpotQA-fullwiki',
    'corpus_size': '5.2M Wikipedia passages',
    'num_samples': 7,405,  # Dev set
    'retrieval': 'hybrid (BM25 + Dense)',
    'expected_time': '수 시간'
}
```

### C. 균형잡힌 접근 (현실적) ⚖️
```python
config = {
    'dataset': 'MultiHopRAG',
    'corpus_size': 'Pre-indexed news articles',
    'num_samples': 2556,
    'retrieval': 'dense (Contriever)',
    'expected_time': '1-2시간'
}
```

## 🚀 구현 단계

### 1단계: HotpotQA Distractor로 시작
```bash
# 다운로드
python download_hotpotqa.py --setting distractor

# 실험 실행
python experiment_setr_comparison.py \
    --dataset hotpotqa \
    --setting distractor \
    --num_samples 100
```

### 2단계: 알고리즘 검증
- Distractor 설정에서 SETR vs Top-k 비교
- Set selection 알고리즘 튜닝
- IRI 추출 정확도 확인

### 3단계: 스케일업
- FullWiki나 MultiHopRAG로 확장
- 실제 검색 시나리오 평가

## 📊 평가 메트릭

### 필수 메트릭
1. **Answer F1/EM**: 답변 정확도
2. **Supporting Facts F1**: 근거 문서 식별
3. **Retrieval Precision@k**: 검색 정확도
4. **Diversity Score**: 문서 집합 다양성
5. **Token Efficiency**: 토큰 사용량

### SETR 특화 메트릭
- **Set Coverage**: 정보 요구사항 충족도
- **Redundancy Score**: 중복 정보 최소화
- **Joint Score**: Answer × Supporting Facts

## 🔥 즉시 시작 가능한 설정

```python
# quick_start_config.py
EXPERIMENT_CONFIG = {
    # 데이터
    'dataset': 'hotpotqa',
    'setting': 'distractor',  # 빠른 실험
    'train_file': None,  # Dev set만 사용
    'dev_file': 'hotpot_dev_distractor_v1.json',

    # 검색
    'retriever': 'sentence-transformers/all-MiniLM-L6-v2',
    'index_type': 'flat',  # 정확한 검색
    'max_candidates': 10,  # Distractor 수

    # Set Selection
    'target_k': [2, 3, 5],  # 선택할 문서 수
    'optimizer': 'fl_greedy',

    # 실험
    'num_samples': 100,  # 빠른 테스트
    'batch_size': 16,
    'seed': 42
}
```

## ⚡ 성능 최적화 팁

1. **캐싱 활용**: 검색 결과 재사용
2. **배치 처리**: 여러 쿼리 동시 처리
3. **GPU 활용**: Dense retrieval 가속
4. **조기 종료**: Statistical significance 도달시

## 📝 결론

**추천 워크플로우:**
1. **HotpotQA-distractor**로 알고리즘 개발/검증 (빠름)
2. **MultiHopRAG**로 실제 시나리오 테스트 (균형)
3. **HotpotQA-fullwiki**로 최종 평가 (완전함)

이 설정으로 SETR 논문의 결과를 재현하고 개선할 수 있습니다!