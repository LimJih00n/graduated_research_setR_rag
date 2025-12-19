"""
IRI Coverage-based Adaptive Selection (ICAS)

핵심 아이디어:
1. IRI의 entities/attributes 커버리지를 최우선으로
2. 필요한 만큼만 선택 (고정 k가 아님)
3. Coverage threshold 달성 시 조기 종료

목적함수:
Score(d) = α·Relevance(d) + β·IRI_Coverage(d) + γ·Marginal_Gain(d)

선택 조건:
- IRI coverage >= threshold (default 0.8) 이면 종료
- 또는 marginal gain이 threshold 이하면 종료
"""

import re
import numpy as np
from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from .data_structures import Document, IRI
from .config import OptimizationConfig


@dataclass
class ICASConfig:
    """Configuration for ICAS"""
    # Weights
    relevance_weight: float = 0.3
    coverage_weight: float = 0.5   # IRI coverage 중심
    marginal_weight: float = 0.2   # 새로운 정보 기여도

    # Adaptive stopping
    coverage_threshold: float = 0.9    # 90% 커버리지 달성 시 종료
    min_marginal_gain: float = 0.05    # 최소 marginal gain
    max_docs: int = 10                 # 최대 문서 수
    min_docs: int = 2                  # 최소 문서 수

    # Query-type weights
    comparison_coverage_boost: float = 0.2  # Comparison에서 coverage 더 중요


class IRICoverageSelector:
    """
    IRI Coverage-based Adaptive Selection

    핵심: 필요한 정보를 커버할 때까지만 문서 선택
    """

    def __init__(self, config: OptimizationConfig, icas_config: Optional[ICASConfig] = None):
        self.config = config
        self.icas_config = icas_config or ICASConfig()

        self.stopwords = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'of', 'in', 'to', 'for', 'with', 'on', 'at', 'by', 'from',
            'and', 'but', 'if', 'or', 'what', 'which', 'who', 'whom',
            'this', 'that', 'it', 'its', 'same', 'both', 'did', 'does'
        }

        self.comparison_keywords = {'same', 'both', 'compare', 'versus', 'either', 'common', 'share'}

    def extract_entities(self, text: str) -> Set[str]:
        """Extract entities from text"""
        entities = set()

        # Capitalized phrases
        for match in re.finditer(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', text):
            entity = match.group(1).lower()
            if entity not in self.stopwords and len(entity) > 2:
                entities.add(entity)

        # Acronyms
        for match in re.finditer(r'\b([A-Z]{2,})\b', text):
            entities.add(match.group(1).lower())

        # Years
        for match in re.finditer(r'\b(19|20)\d{2}\b', text):
            entities.add(match.group(0))

        return entities

    def get_iri_requirements(self, iri: IRI, query: str) -> Set[str]:
        """Get all IRI requirements as a set - IMPROVED VERSION"""
        requirements = set()

        # 1. IRI entities (from LLM extraction)
        for e in iri.entities:
            requirements.add(e.lower())
            for word in e.lower().split():
                if len(word) > 2 and word not in self.stopwords:
                    requirements.add(word)

        # 2. IRI attributes
        for attr in iri.attributes:
            if attr.lower() not in {'fact', 'general', 'text'}:
                requirements.add(attr.lower())

        # 3. Query keywords - CRITICAL IMPROVEMENT
        # Extract important words from query (not just capitalized)
        query_lower = query.lower()

        # Remove question words and common phrases
        noise_words = self.stopwords | {
            'who', 'what', 'when', 'where', 'why', 'how', 'does', 'did',
            'reported', 'according', 'based', 'following', 'regarding',
            'individual', 'person', 'company', 'organization'
        }

        # Extract all meaningful words (3+ chars, not stopwords)
        words = re.findall(r'\b([a-z]{3,})\b', query_lower)
        for word in words:
            if word not in noise_words:
                requirements.add(word)

        # 4. Extract quoted phrases or proper nouns
        # Look for capitalized sequences in original query
        for match in re.finditer(r'\b([A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*)\b', query):
            phrase = match.group(1).lower()
            if phrase not in noise_words and len(phrase) > 2:
                requirements.add(phrase)

        return requirements

    def is_comparison_query(self, query: str) -> bool:
        """Check if query is comparison type"""
        query_lower = query.lower()
        return any(kw in query_lower for kw in self.comparison_keywords)

    def compute_doc_coverage(self, doc_entities: Set[str], requirements: Set[str], doc_text: str = "") -> float:
        """Compute how much of requirements this doc covers (with fuzzy matching)"""
        if not requirements:
            return 0.5

        covered = 0
        doc_text_lower = doc_text.lower()

        for req in requirements:
            req_lower = req.lower()
            # Exact match
            if req_lower in doc_entities:
                covered += 1
            # Partial match in document text
            elif req_lower in doc_text_lower:
                covered += 0.8
            # Any word from requirement in doc
            elif any(word in doc_text_lower for word in req_lower.split() if len(word) > 3):
                covered += 0.5

        return covered / len(requirements)

    def compute_marginal_coverage(
        self,
        doc_entities: Set[str],
        covered_so_far: Set[str],
        requirements: Set[str],
        doc_text: str = ""
    ) -> float:
        """Compute marginal coverage gain from adding this doc (with fuzzy matching)"""
        if not requirements:
            return 0.0

        doc_text_lower = doc_text.lower()
        new_covered = 0

        for req in requirements:
            req_lower = req.lower()
            # Skip if already covered
            if req_lower in covered_so_far:
                continue

            # Check various matching methods
            if req_lower in doc_entities:
                new_covered += 1
            elif req_lower in doc_text_lower:
                new_covered += 0.8
            elif any(word in doc_text_lower for word in req_lower.split() if len(word) > 3):
                new_covered += 0.5

        return new_covered / len(requirements) if requirements else 0.0

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        k: int = 5  # max k, but may select fewer
    ) -> List[Document]:
        """
        Select documents adaptively based on IRI coverage.

        Returns when:
        - Coverage >= threshold
        - Marginal gain < min_threshold
        - Reached max docs
        """
        if not documents:
            return []

        # Get IRI requirements
        requirements = self.get_iri_requirements(iri, query)
        is_comparison = self.is_comparison_query(query)

        logger.debug(f"ICAS: {len(requirements)} requirements, comparison={is_comparison}")

        # Extract entities for all docs
        doc_entities = {doc.doc_id: self.extract_entities(doc.content) for doc in documents}

        # Adjust weights for comparison queries
        coverage_weight = self.icas_config.coverage_weight
        if is_comparison:
            coverage_weight += self.icas_config.comparison_coverage_boost

        # Greedy selection with adaptive stopping
        selected = []
        selected_ids = set()
        covered_requirements = set()

        max_select = min(k, self.icas_config.max_docs, len(documents))

        while len(selected) < max_select:
            best_doc = None
            best_score = -float('inf')
            best_marginal = 0

            for doc in documents:
                if doc.doc_id in selected_ids:
                    continue

                entities = doc_entities[doc.doc_id]
                doc_text = doc.content

                # Component scores
                relevance = doc.relevance_score or 0.5
                doc_coverage = self.compute_doc_coverage(entities, requirements, doc_text)
                marginal = self.compute_marginal_coverage(entities, covered_requirements, requirements, doc_text)

                # Combined score
                score = (
                    self.icas_config.relevance_weight * relevance +
                    coverage_weight * doc_coverage +
                    self.icas_config.marginal_weight * marginal
                )

                if score > best_score:
                    best_score = score
                    best_doc = doc
                    best_marginal = marginal

            if best_doc is None:
                break

            # Check stopping conditions (after min_docs)
            if len(selected) >= self.icas_config.min_docs:
                # Stop if marginal gain is too small
                if best_marginal < self.icas_config.min_marginal_gain:
                    logger.debug(f"ICAS: stopping - marginal gain {best_marginal:.3f} < threshold")
                    break

            # Add document
            selected.append(best_doc)
            selected_ids.add(best_doc.doc_id)

            # Update covered requirements (with fuzzy matching)
            doc_text_lower = best_doc.content.lower()
            for req in requirements:
                req_lower = req.lower()
                if req_lower in covered_requirements:
                    continue
                if req_lower in doc_entities[best_doc.doc_id]:
                    covered_requirements.add(req_lower)
                elif req_lower in doc_text_lower:
                    covered_requirements.add(req_lower)
                elif any(word in doc_text_lower for word in req_lower.split() if len(word) > 3):
                    covered_requirements.add(req_lower)

            # Check coverage threshold
            current_coverage = len(covered_requirements) / len(requirements) if requirements else 1.0

            if current_coverage >= self.icas_config.coverage_threshold:
                logger.debug(f"ICAS: stopping - coverage {current_coverage:.1%} >= threshold")
                break

        # Final coverage
        final_coverage = len(covered_requirements) / len(requirements) if requirements else 1.0
        logger.info(f"ICAS: selected {len(selected)} docs, coverage {final_coverage:.1%}")

        return selected


class RelevanceFirstICAS(IRICoverageSelector):
    """
    Relevance-first ICAS: 핵심 개선 v3

    핵심 원칙: 필요한 문서를 먼저 찾고, 그 다음에 토큰 절감

    조기 종료 조건 (보수적):
    1. Coverage >= 95% (거의 모든 정보 확보)
    2. Relevance가 매우 낮고 (< 0.3) AND 새 정보 없음
    3. 연속 2개 문서가 새 정보를 제공하지 않으면 종료

    알고리즘:
    1. Relevance 점수로 문서 정렬
    2. 순서대로 선택하면서 coverage 누적
    3. 필요한 정보를 모두 찾을 때까지 계속 진행
    """

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        k: int = 5
    ) -> List[Document]:
        if not documents:
            return []

        # Get requirements
        requirements = self.get_iri_requirements(iri, query)
        is_comparison = self.is_comparison_query(query)

        logger.debug(f"RF-ICAS: {len(requirements)} requirements, comparison={is_comparison}")

        # Sort by relevance first
        sorted_docs = sorted(documents, key=lambda d: d.relevance_score or 0, reverse=True)

        # Adaptive selection
        selected = []
        covered_requirements = set()
        consecutive_no_gain = 0  # 연속으로 새 정보 없는 문서 수

        for i, doc in enumerate(sorted_docs):
            if len(selected) >= k:
                break

            current_relevance = doc.relevance_score or 0.5
            doc_text_lower = doc.content.lower()

            # Calculate marginal gain
            marginal_gain = 0.0
            newly_covered = []

            for req in requirements:
                req_lower = req.lower()
                if req_lower in covered_requirements:
                    continue

                if req_lower in doc_text_lower:
                    marginal_gain += 1.0
                    newly_covered.append(req_lower)
                elif any(word in doc_text_lower for word in req_lower.split() if len(word) > 3):
                    marginal_gain += 0.5
                    newly_covered.append(req_lower)

            # STOPPING CONDITIONS (보수적 - 필요한 문서 우선)
            if len(selected) >= self.icas_config.min_docs:
                current_coverage = len(covered_requirements) / len(requirements) if requirements else 1.0

                # Condition 1: 거의 완전한 Coverage (95%)
                if current_coverage >= 0.95:
                    logger.debug(f"RF-ICAS: coverage {current_coverage:.1%} >= 95%, stopping")
                    break

                # Condition 2: 연속 2개 문서가 새 정보 없음 AND 70%+ 커버
                if marginal_gain < 0.1:
                    consecutive_no_gain += 1
                    if consecutive_no_gain >= 2 and current_coverage >= 0.7:
                        logger.debug(f"RF-ICAS: 2 consecutive docs with no new info, coverage {current_coverage:.1%}, stopping")
                        break
                else:
                    consecutive_no_gain = 0

                # Condition 3: Relevance 매우 낮음 AND 충분한 커버리지
                if current_relevance < 0.3 and current_coverage >= 0.8:
                    logger.debug(f"RF-ICAS: low relevance {current_relevance:.2f}, coverage {current_coverage:.1%}, stopping")
                    break

            # Add document
            selected.append(doc)
            covered_requirements.update(newly_covered)

        final_coverage = len(covered_requirements) / len(requirements) if requirements else 1.0
        logger.info(f"RF-ICAS: selected {len(selected)} docs, coverage {final_coverage:.1%}")

        return selected


class SimpleRFICAS(IRICoverageSelector):
    """
    Simple Relevance-First ICAS - 데이터셋 특화 튜닝 없음

    단순한 원칙:
    1. Relevance 순으로 정렬
    2. 각 문서의 점수 = relevance + marginal_coverage_gain
    3. 점수가 threshold 이하면 종료 (새 정보 없음)

    하이퍼파라미터 최소화 - 일반화 우선
    """

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        k: int = 5
    ) -> List[Document]:
        if not documents:
            return []

        # Get requirements
        requirements = self.get_iri_requirements(iri, query)

        logger.debug(f"Simple-ICAS: {len(requirements)} requirements")

        # Score = relevance + coverage contribution
        selected = []
        selected_ids = set()
        covered_requirements = set()

        # Greedy selection by combined score
        for _ in range(min(k, len(documents))):
            best_doc = None
            best_score = -1
            best_newly_covered = []

            for doc in documents:
                if doc.doc_id in selected_ids:
                    continue

                relevance = doc.relevance_score or 0.5
                doc_text_lower = doc.content.lower()

                # Calculate marginal coverage
                newly_covered = []
                for req in requirements:
                    req_lower = req.lower()
                    if req_lower in covered_requirements:
                        continue
                    if req_lower in doc_text_lower:
                        newly_covered.append(req_lower)
                    elif any(word in doc_text_lower for word in req_lower.split() if len(word) > 3):
                        newly_covered.append(req_lower)

                marginal = len(newly_covered) / len(requirements) if requirements else 0

                # Combined score: relevance + marginal coverage
                score = 0.5 * relevance + 0.5 * marginal

                if score > best_score:
                    best_score = score
                    best_doc = doc
                    best_newly_covered = newly_covered

            if best_doc is None:
                break

            # Early stopping: 새 정보도 없고 relevance도 낮으면 중단
            if len(selected) >= 2:
                if len(best_newly_covered) == 0 and best_score < 0.3:
                    logger.debug(f"Simple-ICAS: no new info and low score {best_score:.2f}, stopping")
                    break

            selected.append(best_doc)
            selected_ids.add(best_doc.doc_id)
            covered_requirements.update(best_newly_covered)

        final_coverage = len(covered_requirements) / len(requirements) if requirements else 1.0
        logger.info(f"Simple-ICAS: selected {len(selected)} docs, coverage {final_coverage:.1%}")

        return selected


# Helper functions
def run_icas(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str
) -> List[Document]:
    """Run IRI Coverage-based Adaptive Selection"""
    selector = IRICoverageSelector(config)
    return selector.select(documents, iri, query, k)


def run_rf_icas(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str
) -> List[Document]:
    """Run Relevance-First ICAS"""
    selector = RelevanceFirstICAS(config)
    return selector.select(documents, iri, query, k)


def run_simple_icas(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str
) -> List[Document]:
    """Run Simple ICAS (dataset-agnostic, minimal tuning)"""
    selector = SimpleRFICAS(config)
    return selector.select(documents, iri, query, k)
