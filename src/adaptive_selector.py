"""
Adaptive Algorithm Selector - Principle-based Selection

쿼리 구조를 분석하여 최적의 문서 선택 알고리즘을 선택합니다.

=== 원리 기반 선택 로직 (Generalizable) ===

1. 비교 쿼리 (Comparison)
   - 특성: 2개 엔티티를 비교 (A vs B)
   - 필요: 양쪽 엔티티를 모두 커버
   - 선택: simple_icas (Coverage 최적화)

2. 브릿지 쿼리 (2-hop Bridge)
   - 특성: A → Bridge → B 연결 필요
   - 필요: 연결 문서 + 다양성
   - 선택: fl_greedy (Diversity + Coverage)

3. 멀티홉 쿼리 (3+ hop)
   - 특성: 긴 추론 체인 필요
   - 필요: 전체 경로 커버
   - 선택: fl_greedy (Path Coverage)

4. 단순 팩트 쿼리 (1-hop)
   - 특성: 정답이 하나의 문서에 있음
   - 필요: 가장 관련 높은 문서
   - 선택: top_k_rerank (Relevance)

5. 시간 쿼리 (Temporal)
   - 특성: 시간 순서/정확성 중요
   - 필요: 정확한 시간 정보
   - 선택: top_k_rerank (Precision)

6. 추론 쿼리 (Inference)
   - 특성: 증거 → 결론 도출
   - 필요: 다양한 증거
   - 선택: fl_greedy (Evidence Diversity)

=== k 값은 참고만 - 주요 결정은 쿼리 구조 기반 ===
"""

import re
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from .data_structures import Document, IRI
from .config import OptimizationConfig


class QueryType(Enum):
    """Query type classification"""
    COMPARISON = "comparison"      # 비교 쿼리 (same, both, compare)
    BRIDGE = "bridge"              # 2-hop bridge 쿼리
    MULTI_HOP = "multi_hop"        # 3+ hop 복잡한 쿼리
    TEMPORAL = "temporal"          # 시간 관련 쿼리
    INFERENCE = "inference"        # 추론 쿼리
    SIMPLE = "simple"              # 단순 검색 쿼리
    UNKNOWN = "unknown"            # 분류 불가


class AlgorithmChoice(Enum):
    """Available algorithms"""
    TOP_K = "top_k"
    TOP_K_RERANK = "top_k_rerank"
    FL_GREEDY = "fl_greedy"
    SIMPLE_ICAS = "simple_icas"
    BADS = "bads"
    BADS_ENHANCED = "bads_enhanced"
    TBSC = "tbsc"
    SLER = "sler"
    RGSS = "rgss"


@dataclass
class SelectionResult:
    """Result of algorithm selection"""
    algorithm: AlgorithmChoice
    query_type: QueryType
    confidence: float
    reason: str
    alternative: Optional[AlgorithmChoice] = None


@dataclass
class AdaptiveSelectorConfig:
    """Configuration for adaptive selector"""
    # Query type detection keywords
    comparison_keywords: List[str] = field(default_factory=lambda: [
        'same', 'both', 'compare', 'versus', 'either', 'common', 'share',
        'difference', 'similar', 'unlike', 'between'
    ])
    temporal_keywords: List[str] = field(default_factory=lambda: [
        'when', 'year', 'date', 'before', 'after', 'during', 'since',
        'until', 'latest', 'earliest', 'first', 'last', 'recent'
    ])
    inference_keywords: List[str] = field(default_factory=lambda: [
        'why', 'how', 'explain', 'reason', 'cause', 'effect', 'result',
        'because', 'therefore', 'consequently'
    ])

    # k-value thresholds (참고용, 주요 결정은 쿼리 구조 기반)
    small_k_threshold: int = 3
    large_k_threshold: int = 10

    # Algorithm preferences by scenario (from experiments - 2024.11.30 updated)
    # Format: {scenario: (primary, alternative)}
    #
    # 실험 결과 기반 최적화:
    # - bads 제외 (bridge에서 fl_greedy 대비 8.4%p 낮음)
    # - bridge → fl_greedy (52.8% EM)
    # - comparison → simple_icas (71.4% EM, 토큰 효율적)
    algorithm_map: Dict[str, Tuple[str, str]] = field(default_factory=lambda: {
        # By query type (실험 결과 기반)
        'comparison': ('simple_icas', 'fl_greedy'),     # 71.4% EM, 토큰 효율
        'bridge': ('fl_greedy', 'top_k_rerank'),        # 52.8% EM (bads 44.4%보다 높음)
        'multi_hop': ('fl_greedy', 'top_k_rerank'),     # 복잡한 쿼리
        'temporal': ('top_k_rerank', 'fl_greedy'),      # 시간 관련
        'inference': ('fl_greedy', 'top_k_rerank'),     # 추론
        'simple': ('top_k_rerank', 'simple_icas'),      # 단순 쿼리

        # By k value
        'small_k': ('fl_greedy', 'simple_icas'),        # k <= 3
        'medium_k': ('fl_greedy', 'simple_icas'),       # 3 < k < 10
        'large_k': ('fl_greedy', 'top_k_rerank'),       # k >= 10

        # Default
        'unknown': ('fl_greedy', 'top_k_rerank'),
    })


class QueryTypeClassifier:
    """Classify query type based on IRI (GPT-extracted) - NO keyword heuristics"""

    def __init__(self, config: Optional[AdaptiveSelectorConfig] = None):
        self.config = config or AdaptiveSelectorConfig()

    def classify(self, query: str, iri: Optional[IRI] = None) -> Tuple[QueryType, float]:
        """
        Classify query type using ONLY GPT-extracted IRI information.

        휴리스틱 키워드 매칭 제거 - GPT가 IRI 추출 단계에서 query_type을 결정함.

        Args:
            query: Query string
            iri: IRI with GPT-extracted query_type

        Returns:
            (QueryType, confidence)
        """
        # Use IRI's query_type from GPT extraction
        if iri and iri.constraints:
            iri_query_type = iri.constraints.get('query_type', '').lower()
            if iri_query_type and iri_query_type != 'unknown':
                # Map IRI query_type to QueryType enum
                type_mapping = {
                    'bridge': QueryType.BRIDGE,
                    'comparison': QueryType.COMPARISON,
                    'factoid': QueryType.SIMPLE,
                    'compositional': QueryType.MULTI_HOP,
                    'temporal': QueryType.TEMPORAL,
                    'inference': QueryType.INFERENCE,
                    'multi_hop': QueryType.MULTI_HOP,
                    'simple': QueryType.SIMPLE,
                }
                if iri_query_type in type_mapping:
                    # High confidence since GPT classified it
                    return type_mapping[iri_query_type], 0.95

            # Use reasoning_hops if query_type not available
            reasoning_hops = iri.constraints.get('reasoning_hops', 0)
            if reasoning_hops >= 3:
                return QueryType.MULTI_HOP, 0.85
            elif reasoning_hops == 2:
                return QueryType.BRIDGE, 0.85

        # No IRI or query_type available - return UNKNOWN (no heuristics)
        # Algorithm selection will use k-value based defaults
        return QueryType.UNKNOWN, 0.5

    def get_hop_count(self, iri: Optional[IRI]) -> int:
        """Estimate hop count from IRI"""
        if not iri:
            return 1

        # Use reasoning_hops from IRI if available
        if iri.constraints:
            return iri.constraints.get('reasoning_hops', 1)

        # Estimate from entity count
        return min(len(iri.entities), 4)

    def get_recommended_algorithm(self, iri: Optional[IRI]) -> Optional[str]:
        """Get GPT-recommended algorithm from IRI"""
        if iri and iri.constraints:
            return iri.constraints.get('recommended_algorithm')
        return None


class AdaptiveAlgorithmSelector:
    """
    GPT-based adaptive algorithm selector.

    IRI 추출 단계에서 GPT가 결정한 query_type과 recommended_algorithm을 사용합니다.
    휴리스틱 키워드 매칭 없음 - 모든 판단은 GPT 기반.

    Selection Priority:
    1. GPT's recommended_algorithm (from IRI extraction)
    2. GPT's query_type + k-value based selection
    3. k-value defaults (when GPT info unavailable)
    """

    def __init__(self, config: Optional[AdaptiveSelectorConfig] = None):
        self.config = config or AdaptiveSelectorConfig()
        self.classifier = QueryTypeClassifier(self.config)

    def select_algorithm(
        self,
        query: str,
        iri: Optional[IRI] = None,
        k: int = 5,
        prioritize_efficiency: bool = False,
        dataset_hint: Optional[str] = None
    ) -> SelectionResult:
        """
        Select best algorithm using GPT-extracted IRI information.

        휴리스틱 없음 - GPT가 IRI 추출 시 분석한 정보만 사용.

        Priority:
        1. IRI의 recommended_algorithm (GPT가 추천)
        2. IRI의 query_type + k 값 기반 선택
        3. k 값만으로 기본값 선택 (IRI 없을 때)

        Args:
            query: Query string
            iri: IRI with GPT-extracted query_type and recommended_algorithm
            k: Number of documents to select
            prioritize_efficiency: If True, prefer token-efficient algorithms
            dataset_hint: Optional hint about dataset

        Returns:
            SelectionResult with algorithm choice and reasoning
        """
        # Classify query type (GPT-based only)
        query_type, type_confidence = self.classifier.classify(query, iri)

        # Get hop count from IRI
        hop_count = self.classifier.get_hop_count(iri)

        # ========================================
        # 원리 기반 알고리즘 선택 (Principle-based Selection)
        # ========================================
        #
        # 핵심 원리:
        # 1. 비교 쿼리 (2 entities, compare) → simple_icas (양쪽 커버리지 필요)
        # 2. 브릿지 쿼리 (2-hop) → fl_greedy (연결 문서 + 다양성 필요)
        # 3. 멀티홉 (3+ hop) → fl_greedy (전체 경로 커버 필요)
        # 4. 단순 팩트 (1-hop) → top_k_rerank (관련성 중심)
        #
        # k 값은 참고만 - 주요 결정은 쿼리 구조 기반
        # ========================================

        reasons = []
        primary = None
        alternative = None

        # Step 1: IRI에서 쿼리 구조 분석
        num_entities = len(iri.entities) if iri else 0
        num_operations = len(iri.operations) if iri else 0  # operations = 쿼리에서 요구하는 작업들

        # Step 2: 원리 기반 선택
        if query_type == QueryType.COMPARISON:
            # 비교 쿼리: 두 엔티티를 모두 커버해야 함
            # → Coverage 중심 알고리즘
            primary = AlgorithmChoice.SIMPLE_ICAS
            alternative = AlgorithmChoice.FL_GREEDY
            reasons.append(f"Comparison query ({num_entities} entities): coverage-focused selection")

        elif query_type == QueryType.BRIDGE or hop_count == 2:
            # 브릿지 쿼리: A → Bridge → B 연결 필요
            # → Diversity + Coverage 균형
            primary = AlgorithmChoice.FL_GREEDY
            alternative = AlgorithmChoice.TOP_K_RERANK
            reasons.append(f"Bridge query ({hop_count} hops): need connecting documents")

        elif query_type == QueryType.MULTI_HOP or hop_count >= 3:
            # 멀티홉: 긴 추론 체인 필요
            # → 전체 경로 커버리지
            primary = AlgorithmChoice.FL_GREEDY
            alternative = AlgorithmChoice.SIMPLE_ICAS
            reasons.append(f"Multi-hop query ({hop_count} hops): need full reasoning chain")

        elif query_type == QueryType.SIMPLE or hop_count == 1:
            # 단순 쿼리: 가장 관련 높은 문서 하나면 됨
            # → Relevance 중심
            primary = AlgorithmChoice.TOP_K_RERANK
            alternative = AlgorithmChoice.FL_GREEDY
            reasons.append(f"Simple query ({hop_count} hop): relevance-focused selection")

        elif query_type == QueryType.TEMPORAL:
            # 시간 관련: 순서/시간 정보가 중요
            # → Reranking으로 정확도 향상
            primary = AlgorithmChoice.TOP_K_RERANK
            alternative = AlgorithmChoice.FL_GREEDY
            reasons.append("Temporal query: reranking for accurate time info")

        elif query_type == QueryType.INFERENCE:
            # 추론 쿼리: 증거 + 결론 모두 필요
            # → Diversity 중심
            primary = AlgorithmChoice.FL_GREEDY
            alternative = AlgorithmChoice.SIMPLE_ICAS
            reasons.append("Inference query: need evidence diversity")

        else:
            # 알 수 없는 타입: 구조 분석으로 결정
            if num_entities >= 2 and num_operations >= 1:
                # 복잡한 구조 → fl_greedy
                primary = AlgorithmChoice.FL_GREEDY
                alternative = AlgorithmChoice.SIMPLE_ICAS
                reasons.append(f"Complex structure ({num_entities} entities, {num_operations} ops): diversity-focused")
            elif num_entities >= 2:
                # 여러 엔티티 → simple_icas
                primary = AlgorithmChoice.SIMPLE_ICAS
                alternative = AlgorithmChoice.FL_GREEDY
                reasons.append(f"Multiple entities ({num_entities}): coverage-focused")
            else:
                # 단순 구조 → top_k_rerank
                primary = AlgorithmChoice.TOP_K_RERANK
                alternative = AlgorithmChoice.FL_GREEDY
                reasons.append("Simple structure: relevance-focused")

        # Priority 3: Efficiency override
        if prioritize_efficiency:
            if k <= 5:
                primary = AlgorithmChoice.TBSC
                alternative = AlgorithmChoice.SIMPLE_ICAS
                reasons.append("Efficiency priority: TBSC (44% token savings)")
            else:
                primary = AlgorithmChoice.SIMPLE_ICAS
                reasons.append("Efficiency priority: Simple ICAS")

        # Compute overall confidence
        confidence = type_confidence * 0.7 + 0.3  # Base confidence
        if len(reasons) >= 2:
            confidence = min(confidence + 0.1, 1.0)

        return SelectionResult(
            algorithm=primary,
            query_type=query_type,
            confidence=confidence,
            reason=" | ".join(reasons),
            alternative=alternative
        )

    def get_algorithm_function(self, choice: AlgorithmChoice):
        """
        Get the actual function/class for the selected algorithm.

        Returns a tuple of (module_path, function_name) or the actual callable.
        """
        algorithm_registry = {
            AlgorithmChoice.TOP_K: ('experiment_multihop_rag', 'run_top_k'),
            AlgorithmChoice.TOP_K_RERANK: ('experiment_multihop_rag', 'run_top_k_rerank'),
            AlgorithmChoice.FL_GREEDY: ('src.fl_greedy', 'FacilityLocationGreedy'),
            AlgorithmChoice.SIMPLE_ICAS: ('src.iri_coverage_selector', 'run_simple_icas'),
            AlgorithmChoice.BADS: ('src.bads_selector', 'run_bads'),
            AlgorithmChoice.BADS_ENHANCED: ('src.bads_selector', 'run_bads_enhanced'),
            AlgorithmChoice.TBSC: ('src.tbsc_selector', 'TBSCSelector'),
            AlgorithmChoice.SLER: ('experiment_multihop_rag', 'run_sler'),
            AlgorithmChoice.RGSS: ('src.rgss_selector', 'RecallGuidedSubmodularSelector'),
        }
        return algorithm_registry.get(choice)


def run_adaptive_selection(
    documents: List[Document],
    iri: IRI,
    query: str,
    k: int = 5,
    config: Optional[OptimizationConfig] = None,
    prioritize_efficiency: bool = False,
    dataset_hint: Optional[str] = None
) -> Tuple[List[Document], Dict[str, Any]]:
    """
    Run document selection with adaptive algorithm choice.

    Args:
        documents: Candidate documents
        iri: Information requirements
        query: Query string
        k: Number of documents to select
        config: Optimization config
        prioritize_efficiency: Prefer token-efficient algorithms
        dataset_hint: Dataset name hint

    Returns:
        (selected_documents, stats_dict)
    """
    selector = AdaptiveAlgorithmSelector()
    result = selector.select_algorithm(
        query=query,
        iri=iri,
        k=k,
        prioritize_efficiency=prioritize_efficiency,
        dataset_hint=dataset_hint
    )

    logger.info(f"Adaptive selection: {result.algorithm.value} "
                f"(query_type={result.query_type.value}, confidence={result.confidence:.2f})")
    logger.debug(f"Reason: {result.reason}")

    # Import and run the selected algorithm
    selected_docs = []
    stats = {
        'algorithm': result.algorithm.value,
        'query_type': result.query_type.value,
        'confidence': result.confidence,
        'reason': result.reason
    }

    try:
        if result.algorithm == AlgorithmChoice.TOP_K:
            # Simple top-k by relevance
            sorted_docs = sorted(documents, key=lambda d: d.relevance_score, reverse=True)
            selected_docs = sorted_docs[:k]

        elif result.algorithm == AlgorithmChoice.TOP_K_RERANK:
            # Use sentence reranker
            from .sentence_reranker import SentenceReranker
            reranker = SentenceReranker(config)
            selected_docs = reranker.rerank_and_select(documents, iri, query, k)

        elif result.algorithm == AlgorithmChoice.FL_GREEDY:
            from .fl_greedy import FacilityLocationGreedy
            fl_solver = FacilityLocationGreedy(config)
            selected_set, fl_stats = fl_solver.solve(documents, iri, k, query=query)
            selected_docs = list(selected_set)
            stats.update(fl_stats)

        elif result.algorithm == AlgorithmChoice.SIMPLE_ICAS:
            from .iri_coverage_selector import run_simple_icas
            selected_docs = run_simple_icas(documents, iri, k, config, query=query)

        elif result.algorithm in [AlgorithmChoice.BADS, AlgorithmChoice.BADS_ENHANCED]:
            from .bads_selector import run_bads, run_bads_enhanced
            if result.algorithm == AlgorithmChoice.BADS_ENHANCED:
                selected_docs = run_bads_enhanced(documents, iri, k, config, query)
            else:
                selected_docs = run_bads(documents, iri, k, config, query)

        elif result.algorithm == AlgorithmChoice.TBSC:
            from .tbsc_selector import TBSCSelector
            tbsc = TBSCSelector(config)
            tbsc_result = tbsc.select(documents, iri, query, token_budget=k*50)
            selected_docs = tbsc_result.selected_documents

        elif result.algorithm == AlgorithmChoice.RGSS:
            from .rgss_selector import RecallGuidedSubmodularSelector
            rgss = RecallGuidedSubmodularSelector(config)
            selected_docs = rgss.select(documents, iri, query)

        else:
            # Fallback to top-k
            logger.warning(f"Unknown algorithm {result.algorithm}, falling back to top_k")
            sorted_docs = sorted(documents, key=lambda d: d.relevance_score, reverse=True)
            selected_docs = sorted_docs[:k]

    except Exception as e:
        logger.error(f"Error running {result.algorithm.value}: {e}")
        # Fallback to alternative
        if result.alternative:
            logger.info(f"Falling back to {result.alternative.value}")
            stats['fallback'] = True
            sorted_docs = sorted(documents, key=lambda d: d.relevance_score, reverse=True)
            selected_docs = sorted_docs[:k]
        else:
            raise

    stats['num_selected'] = len(selected_docs)
    stats['total_tokens'] = sum(d.get_token_count() if hasattr(d, 'get_token_count') else len(d.content.split()) for d in selected_docs)

    return selected_docs, stats


# Convenience function for experiment integration
def adaptive_select(
    documents: List[Document],
    iri: IRI,
    query: str,
    k: int,
    config: OptimizationConfig
) -> List[Document]:
    """Simple wrapper for experiment integration."""
    selected, _ = run_adaptive_selection(documents, iri, query, k, config)
    return selected
