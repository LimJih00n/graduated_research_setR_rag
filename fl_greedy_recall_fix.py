#!/usr/bin/env python3
"""
FL Greedy 수정: Supporting Fact Recall 개선
즉시 적용 가능한 코드 수정
"""

print("=" * 80)
print("🔧 FL Greedy Supporting Fact Recall 개선 패치")
print("=" * 80)

# ========== src/fl_greedy.py 수정 사항 ==========

# Line 598-673의 _compute_marginal_gain 함수를 다음으로 교체:

IMPROVED_MARGINAL_GAIN = '''
def _compute_marginal_gain(
    self,
    facility_idx: int,
    S: Set[int],
    B: np.ndarray,
    current_coverage: np.ndarray,
    opening_cost: float,
    relevance_weight: float = 1.2,
    diversity_weight: float = 0.3,
    threshold_base: float = 0.02
) -> float:
    """
    IMPROVED: Supporting Fact awareness 추가
    """
    if facility_idx in S:
        return 0.0

    facility = self.facilities[facility_idx] if hasattr(self, 'facilities') else None

    # ===== 새로운 부분: Supporting Fact 예측 =====
    sf_score = 0.0
    if facility:
        doc = facility.doc

        # 1. Question entities와 document title 매칭
        doc_title = doc.metadata.get('title', '').lower()

        # IRI entities 활용
        if hasattr(self, 'iri') and self.iri:
            for entity in self.iri.entities[:5]:  # Top 5 entities
                if entity.lower() in doc_title:
                    sf_score += 0.2

        # 2. Question type specific boost
        question_data = self.iri.constraints.get('question_data', {}) if hasattr(self, 'iri') else {}
        q_type = question_data.get('type', '').lower() if question_data else ''

        if 'comparison' in q_type:
            # Comparison은 'and'로 연결된 entities 찾기
            if hasattr(self, 'query'):
                if ' and ' in self.query.lower():
                    parts = self.query.lower().split(' and ')
                    for part in parts:
                        key_word = part.strip().split()[-1] if part.strip().split() else ''
                        if key_word in doc_title:
                            sf_score += 0.15

        elif 'bridge' in q_type:
            # Bridge는 첫 entity와 연결된 문서 우선
            if hasattr(self, 'iri') and self.iri.entities:
                first_entity = self.iri.entities[0].lower()
                if first_entity in doc_title:
                    sf_score += 0.25

        # 3. High relevance는 약간의 보너스
        if doc.relevance_score > 0.5:
            sf_score += 0.1

        sf_score = min(sf_score, 0.8)  # Cap at 0.8

    # ===== 기존 계산 =====
    coverage_gain = 0.0
    for j in range(len(current_coverage)):
        improvement = max(0, B[facility_idx, j] - current_coverage[j])
        coverage_gain += improvement

    # ===== 가중치 조정 =====
    # Supporting Fact score를 메인 시그널로 사용
    sf_weight = 0.6  # 높은 가중치
    relevance_weight = 0.3  # 낮춤

    relevance_boost = 0.0
    if facility and hasattr(facility.doc, 'relevance_score'):
        relevance_boost = facility.doc.relevance_score * relevance_weight

    # Supporting fact boost (핵심!)
    sf_boost = sf_score * sf_weight

    # Diversity penalty (유지)
    diversity_penalty = 0.0
    if len(S) > 0:
        for selected_idx in S:
            sim = self._compute_facility_similarity(facility_idx, selected_idx, B)
            if sim > 0.7:
                diversity_penalty += sim * diversity_weight

    # ===== 최종 gain 계산 =====
    # SF score가 주도, relevance는 보조
    marginal_gain = sf_boost + relevance_boost + coverage_gain * 0.1 - diversity_penalty - opening_cost * 0.01

    # SF score가 매우 높으면 무조건 선택
    if sf_score > 0.5 and len(S) < 3:
        marginal_gain = max(marginal_gain, 0.1)  # 최소 0.1 보장

    # SF score가 너무 낮으면 페널티
    if sf_score < 0.1 and len(S) >= 2:
        marginal_gain *= 0.3

    return marginal_gain
'''

print("\n📝 수정 방법:")
print("-" * 40)
print("1. src/fl_greedy.py 열기")
print("2. _compute_marginal_gain 함수 (Line 598-673) 찾기")
print("3. 위 코드로 교체")
print()

# ========== 추가 수정: solve 함수에 query 전달 ==========

SOLVE_MODIFICATION = '''
# Line 70-100 부근의 solve() 함수 수정:

def solve(
    self,
    documents: List[Document],
    iri: IRI,
    k: int,
    history: Optional[List[Document]] = None,
    params: Optional[Dict[str, float]] = None,
    query: Optional[str] = None  # 추가!
) -> Tuple[Set[Document], Dict[str, Any]]:
    """
    query 파라미터 추가하여 SF 예측에 활용
    """

    # ... 기존 코드 ...

    # Context 저장 (for marginal gain computation)
    self.facilities = facilities
    self.clients = clients
    self.is_multihop = is_multihop
    self.iri = iri  # 추가!
    self.query = query  # 추가!

    # ... 나머지 코드 ...
'''

print("📝 추가 수정:")
print("-" * 40)
print("solve() 함수에:")
print("1. query 파라미터 추가")
print("2. self.iri = iri 추가")
print("3. self.query = query 추가")
print()

# ========== unified_optimizer.py 수정 ==========

OPTIMIZER_MODIFICATION = '''
# src/unified_optimizer.py의 optimize() 함수 수정:
# Line 60-80 부근

def optimize(
    self,
    candidates: List[Document],
    iri: IRI,
    k: int = 5,
    method: str = "fl_greedy",
    query: Optional[str] = None  # 추가!
) -> OptimizationResult:

    # ... 기존 코드 ...

    if method == "fl_greedy":
        selected_docs, stats = self.fl_greedy.solve(
            candidates,
            iri,
            k,
            query=query  # 전달!
        )
'''

print("📝 Optimizer 수정:")
print("-" * 40)
print("src/unified_optimizer.py에서:")
print("1. optimize() 함수에 query 파라미터 추가")
print("2. fl_greedy.solve()에 query 전달")
print()

print("=" * 80)
print("🎯 예상 효과")
print("=" * 80)
print("""
Before (현재 문제):
- k=5: SF Recall 30%, 4.9개 선택
- k=10: SF Recall 35%, 8.1개 선택
- 문제: Relevance만 보고 선택

After (개선 후):
- k=5: SF Recall 50-60%, 3-4개 선택
- k=10: SF Recall 60-70%, 5-6개 선택
- 개선: Supporting Fact 가능성 높은 문서 우선

핵심 변화:
1. Entity matching으로 SF 예측
2. Question type별 다른 전략
3. SF score가 높으면 무조건 선택
4. SF score가 낮으면 페널티
""")

print("\n✅ 이 수정으로 중요한 문서를 놓치지 않으면서도")
print("   적절한 수의 문서만 선택할 수 있습니다!")