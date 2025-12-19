#!/usr/bin/env python3
"""
Query Type Classifier for Adaptive Threshold Selection
Query 특성에 따라 최적 diversity threshold 선택
"""

from typing import Dict, List
from dataclasses import dataclass
import numpy as np

@dataclass
class QueryCharacteristics:
    """Query 특성"""
    type: str  # simple, multi_hop, domain_specific
    avg_doc_similarity: float  # 검색된 문서들의 평균 유사도
    entity_count: int  # Named entity 개수
    question_length: int  # 질문 길이
    recommended_threshold_range: tuple  # 추천 threshold 범위

class QueryTypeClassifier:
    """
    Query 특성을 분석하여 최적 diversity threshold 추천
    """

    def analyze_query_characteristics(
        self,
        query: str,
        candidate_docs: List,
        iri=None
    ) -> QueryCharacteristics:
        """Query 특성 분석"""

        # 1. Document similarity 분석
        if len(candidate_docs) >= 2:
            # Top-k 문서들 간의 평균 유사도 계산
            similarities = []
            for i in range(min(10, len(candidate_docs))):
                for j in range(i+1, min(10, len(candidate_docs))):
                    # Simplified: content overlap
                    doc1_words = set(candidate_docs[i].content.lower().split()[:100])
                    doc2_words = set(candidate_docs[j].content.lower().split()[:100])
                    if doc1_words and doc2_words:
                        sim = len(doc1_words & doc2_words) / len(doc1_words | doc2_words)
                        similarities.append(sim)

            avg_similarity = np.mean(similarities) if similarities else 0.5
        else:
            avg_similarity = 0.5

        # 2. Query type 추론
        query_lower = query.lower()

        # Multi-hop indicators
        multi_hop_keywords = ['who', 'what', 'where', 'when', 'which']
        hop_count = sum(1 for kw in multi_hop_keywords if kw in query_lower)

        # Domain-specific indicators
        domain_keywords = ['scientific', 'medical', 'technical', 'legal']
        is_domain = any(kw in query_lower for kw in domain_keywords)

        # 3. IRI 기반 분석
        entity_count = len(iri.entities) if iri else 1

        # 4. Query type 결정
        if hop_count >= 2 or entity_count >= 3:
            query_type = "multi_hop"
        elif is_domain or avg_similarity > 0.7:
            query_type = "domain_specific"
        else:
            query_type = "simple"

        # 5. Threshold 추천
        threshold_map = {
            "simple": (0.4, 0.6),  # 낮은 threshold (문서 다양함)
            "multi_hop": (0.5, 0.8),  # 중간 threshold (현재 설정)
            "domain_specific": (0.6, 0.9)  # 높은 threshold (유사 문서 많음)
        }

        # Similarity 기반 fine-tuning
        if avg_similarity < 0.4:
            # 문서들이 이미 다양함 → threshold 낮춰도 됨
            recommended_range = (
                max(0.3, threshold_map[query_type][0] - 0.1),
                max(0.5, threshold_map[query_type][1] - 0.1)
            )
        elif avg_similarity > 0.7:
            # 문서들이 매우 유사 → threshold 높여야 함
            recommended_range = (
                min(0.7, threshold_map[query_type][0] + 0.1),
                min(0.95, threshold_map[query_type][1] + 0.1)
            )
        else:
            recommended_range = threshold_map[query_type]

        return QueryCharacteristics(
            type=query_type,
            avg_doc_similarity=avg_similarity,
            entity_count=entity_count,
            question_length=len(query.split()),
            recommended_threshold_range=recommended_range
        )

    def get_adaptive_threshold(
        self,
        query: str,
        candidate_docs: List,
        base_relevance: float,
        iri=None
    ) -> float:
        """
        Query 특성에 맞는 adaptive threshold 계산

        Returns:
            float: Adaptive threshold (0.0-1.0)
        """
        chars = self.analyze_query_characteristics(query, candidate_docs, iri)

        # Recommended range에서 base_relevance에 따라 선택
        min_th, max_th = chars.recommended_threshold_range

        # High relevance → higher threshold (keep similar docs)
        # Low relevance → lower threshold (remove similar docs)
        adaptive_th = min_th + (base_relevance * (max_th - min_th))

        return adaptive_th