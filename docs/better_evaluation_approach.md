# SETR을 위한 더 나은 평가 접근법 🎯

## 문제: QA 데이터셋의 한계

QA 데이터셋은 SETR의 진정한 가치를 평가하기에 부적합:
- 정답이 미리 정해져 있음
- 특정 문서를 찾는 것이 목표
- Set Selection의 다양성/포괄성 장점 평가 어려움

## 더 적합한 평가 시나리오

### 1. **Open-Domain Information Seeking** ⭐
```python
예시 쿼리:
- "2024년 AI 발전 동향"
- "재생에너지 투자 전략"
- "코로나 이후 원격근무 변화"

평가 기준:
- Coverage: 주요 측면을 모두 다루는가?
- Diversity: 다양한 관점 포함하는가?
- Relevance: 관련성 있는 정보인가?
- Non-redundancy: 중복 최소화했는가?
```

### 2. **Multi-Aspect Retrieval Tasks**
```python
# MS MARCO처럼 하지만 다르게
쿼리: "전기차 구매 고려사항"

Top-k 방식 (문제):
1. 테슬라 모델3 리뷰
2. 테슬라 모델Y 리뷰
3. 테슬라 모델S 리뷰
→ 브랜드 편향, 반복적

SETR 방식 (해결):
1. 전기차 장단점 개요
2. 충전 인프라 현황
3. 정부 보조금 정책
4. 배터리 수명과 교체
5. 타브랜드 비교
→ 포괄적 정보 제공
```

### 3. **Research/Analysis Tasks**
```python
태스크: "경쟁사 분석 리포트 작성"

필요한 정보 집합:
- 시장 점유율 데이터
- 제품 라인업 비교
- 기술 특허 현황
- 재무 실적
- 미래 전략

평가: 얼마나 완전한 분석이 가능한가?
```

## 제안하는 평가 프레임워크

### A. **Wikipedia Multi-Aspect Dataset** (새로 만들기)
```python
{
    "query": "Climate change impacts",
    "required_aspects": [
        "environmental effects",
        "economic consequences",
        "social impacts",
        "mitigation strategies",
        "scientific evidence"
    ],
    "corpus": "Wikipedia subset (100K articles)",
    "evaluation": {
        "aspect_coverage": 0-1,
        "information_diversity": 0-1,
        "redundancy_score": 0-1
    }
}
```

### B. **User Study 기반 평가**
```python
# 실제 사용자에게 물어보기
task = "새로운 프로그래밍 언어 배우기"

user_evaluation = {
    "completeness": "정보가 충분한가?",
    "usefulness": "실제로 도움이 되는가?",
    "efficiency": "불필요한 반복이 적은가?",
    "satisfaction": "전반적 만족도"
}
```

### C. **Synthetic Tasks** (현실적)
```python
# LLM으로 다양한 정보 수요 생성
def generate_information_needs():
    categories = [
        "기술 조사",
        "시장 분석",
        "정책 리서치",
        "학술 연구"
    ]

    for category in categories:
        # GPT-4로 realistic queries 생성
        # 각 쿼리에 필요한 정보 측면 정의
        # 자동 평가 메트릭 설정
```

## 실용적 실험 설정

### 단계 1: Proof of Concept
```python
# 작은 corpus로 시작
corpus_size = 10000  # Wikipedia articles
queries = [
    "인공지능 윤리 이슈",
    "도시 농업 발전",
    "메타버스 비즈니스 모델"
]

# 각 쿼리에 대해:
# 1. 필요한 정보 측면 정의
# 2. Top-k vs SETR 검색
# 3. 정보 완전성/다양성 평가
```

### 단계 2: Scaling Up
```python
# 더 큰 corpus와 다양한 도메인
domains = ["tech", "health", "finance", "education"]
corpus_per_domain = 50000
evaluation_queries = 100 per domain
```

## 기존 데이터셋 활용 방법

### Natural Questions (수정 버전)
- 원래: 단일 정답 찾기
- 수정: "이 주제에 대해 포괄적으로 설명하는 문서 집합 찾기"

### MS MARCO (변형)
- 원래: Passage ranking
- 변형: Multi-aspect passage selection

### TREC Complex Answer Retrieval
- 이미 복잡한 정보 요구 포함
- SETR 평가에 더 적합

## 평가 메트릭 재정의

### 기존 메트릭 (부적절)
- Exact Match: 정답이 정해진 경우만
- F1 Score: 단일 정답 가정

### SETR용 메트릭 (적절)
```python
metrics = {
    # Coverage 메트릭
    "aspect_recall": "필요한 정보 측면 커버리지",
    "information_completeness": "정보 완전성",

    # Diversity 메트릭
    "viewpoint_diversity": "관점 다양성",
    "source_diversity": "출처 다양성",

    # Efficiency 메트릭
    "redundancy_rate": "중복 정보 비율",
    "information_density": "정보 밀도",

    # Utility 메트릭
    "task_completion_rate": "태스크 완수 가능성",
    "user_satisfaction": "사용자 만족도"
}
```

## 결론

**QA 데이터셋 대신:**
1. Multi-aspect retrieval tasks
2. Open-domain research scenarios
3. Real user information needs

**평가 초점:**
- 정답 맞추기 → 정보 완전성
- 순위 정확도 → 집합 품질
- F1 score → Coverage & Diversity

이렇게 하면 SETR의 진정한 가치를 제대로 평가할 수 있습니다!