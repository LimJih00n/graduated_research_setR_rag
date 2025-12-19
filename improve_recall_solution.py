#!/usr/bin/env python3
"""
Solution to improve Supporting Fact Recall while maintaining selectivity
"""

import numpy as np
from typing import List, Dict, Set, Tuple

print("=" * 80)
print("🎯 Supporting Fact Recall 개선 솔루션")
print("=" * 80)

class ImprovedFLGreedy:
    """
    Recall을 개선한 FL Greedy
    핵심: Supporting Fact 예측을 추가
    """

    def __init__(self):
        # Balanced parameters for better recall
        self.relevance_weight = 0.3    # 낮춤 (relevance만 믿지 않음)
        self.sf_prediction_weight = 0.5  # 새로운! Supporting Fact 예측
        self.diversity_weight = 0.2     # 유지

        # Thresholds
        self.min_sf_score = 0.3  # Supporting fact 최소 점수
        self.adaptive_threshold = 0.03

    def predict_supporting_fact_score(self, doc, query, question_type):
        """
        문서가 Supporting Fact일 확률 예측

        실제로는 학습된 모델을 사용하지만, 여기서는 휴리스틱 사용
        """
        score = 0.0

        # 1. Title이 query entities에 포함되는지
        doc_title = doc.metadata.get('title', '').lower()
        query_lower = query.lower()

        # Entity overlap
        query_words = set(query_lower.split())
        title_words = set(doc_title.split())
        overlap = len(query_words & title_words) / len(query_words) if query_words else 0
        score += overlap * 0.3

        # 2. Question type specific patterns
        if question_type == 'comparison':
            # Comparison은 두 entity 모두 필요
            if 'and' in query_lower:
                entities = query_lower.split('and')
                for entity in entities:
                    if entity.strip() in doc_title:
                        score += 0.2
        elif question_type == 'bridge':
            # Bridge는 chain이 중요
            # First entity로 시작하거나 answer entity 포함
            first_entity = query_lower.split()[0:3]  # 첫 몇 단어
            if any(word in doc_title for word in first_entity):
                score += 0.3

        # 3. Content similarity (간단 버전)
        content_lower = doc.content[:500].lower()
        key_terms = extract_key_terms(query)
        for term in key_terms:
            if term in content_lower:
                score += 0.1

        # 4. Relevance score boost (but limited)
        score += min(doc.relevance_score * 0.2, 0.2)  # 최대 0.2 기여

        return min(score, 1.0)

    def compute_marginal_gain_with_sf(self, facility, query, question_type, selected):
        """
        Supporting Fact 예측을 포함한 marginal gain 계산
        """
        # 1. Supporting Fact 예측 점수
        sf_score = self.predict_supporting_fact_score(
            facility.doc, query, question_type
        )

        # 2. 기존 relevance
        relevance = facility.doc.relevance_score * self.relevance_weight

        # 3. SF 예측 점수 (가장 중요!)
        sf_gain = sf_score * self.sf_prediction_weight

        # 4. Diversity penalty
        diversity_penalty = 0
        for selected_doc in selected:
            similarity = compute_similarity(facility.doc, selected_doc)
            if similarity > 0.7:  # 너무 비슷하면
                diversity_penalty += similarity * self.diversity_weight

        # Total gain
        total_gain = relevance + sf_gain - diversity_penalty

        # SF score가 너무 낮으면 선택하지 않음
        if sf_score < self.min_sf_score and len(selected) >= 2:
            total_gain *= 0.1  # 크게 감소

        return total_gain, sf_score

    def select_with_sf_awareness(self, documents, query, question_type, k):
        """
        Supporting Fact를 고려한 선택
        """
        selected = []
        selected_sf_scores = []

        # 모든 문서에 대해 SF score 계산
        doc_sf_scores = []
        for doc in documents:
            sf_score = self.predict_supporting_fact_score(doc, query, question_type)
            doc_sf_scores.append((doc, sf_score))

        # SF score로 정렬
        doc_sf_scores.sort(key=lambda x: x[1], reverse=True)

        # Top SF candidates 우선 고려
        top_sf_candidates = [d for d, score in doc_sf_scores[:k*2] if score > self.min_sf_score]

        print(f"\n📊 SF Score 분석:")
        print(f"  High SF score (>{self.min_sf_score}): {len(top_sf_candidates)} documents")
        print(f"  Top 3 SF scores: {[score for _, score in doc_sf_scores[:3]]}")

        # Selection loop
        remaining = documents.copy()

        while len(selected) < k and remaining:
            best_gain = -float('inf')
            best_doc = None
            best_sf_score = 0

            # Compute gains for all remaining
            for doc in remaining:
                facility = create_facility(doc)
                gain, sf_score = self.compute_marginal_gain_with_sf(
                    facility, query, question_type, selected
                )

                # Bonus for high SF score documents in early selection
                if len(selected) < 2 and sf_score > 0.5:
                    gain *= 1.5  # Boost

                if gain > best_gain:
                    best_gain = gain
                    best_doc = doc
                    best_sf_score = sf_score

            # Selection decision
            if best_doc:
                # Adaptive threshold based on SF score
                threshold = self.adaptive_threshold
                if best_sf_score > 0.5:
                    threshold *= 0.5  # Lower threshold for high SF documents

                if best_gain > threshold or len(selected) < 2:
                    selected.append(best_doc)
                    selected_sf_scores.append(best_sf_score)
                    remaining.remove(best_doc)

                    print(f"  Selected {len(selected)}: SF={best_sf_score:.3f}, Gain={best_gain:.3f}")
                else:
                    # Stop if gains are too low
                    break

        print(f"\n✅ Selected {len(selected)} documents")
        print(f"   Avg SF score: {np.mean(selected_sf_scores):.3f}")

        return selected


def extract_key_terms(query: str) -> List[str]:
    """Extract key terms from query (simplified)"""
    import re

    # Remove common words
    stopwords = {'the', 'a', 'an', 'is', 'was', 'were', 'are', 'been',
                 'being', 'have', 'has', 'had', 'do', 'does', 'did',
                 'will', 'would', 'could', 'should', 'may', 'might',
                 'what', 'when', 'where', 'who', 'which', 'how', 'why'}

    words = query.lower().split()
    key_terms = []

    for word in words:
        word = re.sub(r'[^\w]', '', word)  # Remove punctuation
        if word and word not in stopwords and len(word) > 2:
            key_terms.append(word)

    return key_terms


def compute_similarity(doc1, doc2):
    """Compute similarity between documents (simplified)"""
    if hasattr(doc1, 'embedding') and hasattr(doc2, 'embedding'):
        if doc1.embedding is not None and doc2.embedding is not None:
            # Cosine similarity
            dot_product = np.dot(doc1.embedding, doc2.embedding)
            norm1 = np.linalg.norm(doc1.embedding)
            norm2 = np.linalg.norm(doc2.embedding)
            if norm1 > 0 and norm2 > 0:
                return dot_product / (norm1 * norm2)

    # Fallback: title similarity
    title1 = doc1.metadata.get('title', '').lower()
    title2 = doc2.metadata.get('title', '').lower()

    if title1 and title2:
        words1 = set(title1.split())
        words2 = set(title2.split())
        if words1 and words2:
            intersection = len(words1 & words2)
            union = len(words1 | words2)
            return intersection / union if union > 0 else 0

    return 0


def create_facility(doc):
    """Create facility object from document"""
    class Facility:
        def __init__(self, doc):
            self.doc = doc
    return Facility(doc)


print("\n" + "=" * 80)
print("💡 핵심 개선 사항")
print("=" * 80)

print("""
1. Supporting Fact 예측 모델 추가
   - 문서가 정답일 확률을 예측
   - Relevance score와 별개로 작동

2. 가중치 재조정
   - relevance_weight: 1.2 → 0.3 (과신하지 않음)
   - sf_prediction_weight: 0.5 (새로운 주요 시그널)
   - diversity_weight: 0.2 (유지)

3. Adaptive Selection
   - SF score가 높은 문서는 threshold 낮춤
   - SF score가 낮은 문서는 후반에만 선택

4. Question Type Awareness
   - Comparison: 두 entity 모두 찾기
   - Bridge: Chain의 시작과 끝 찾기

예상 효과:
- Supporting Fact Recall: 30% → 50-60%
- 문서 수: 4.9개 → 3-4개 (k=5)
- Precision도 함께 향상
""")

print("\n🔧 즉시 적용 가능한 수정:")
print("-" * 40)
print("""
src/fl_greedy.py의 _compute_marginal_gain() 함수에:

1. Supporting Fact 예측 점수 추가
2. 예측 점수를 gain 계산에 반영
3. 낮은 SF score 문서는 penalty

이렇게 하면 relevance가 낮아도
supporting fact일 가능성이 높은 문서를 선택합니다.
""")