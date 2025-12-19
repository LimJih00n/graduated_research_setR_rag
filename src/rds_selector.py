"""
Relevance-Diversity Selection (RDS)

A document selection algorithm that balances relevance and diversity.
Unlike entity-coverage approaches, RDS focuses on selecting documents that:
1. Are highly relevant to the query
2. Cover different aspects/information (diversity)
3. Together can answer multi-hop questions

Key Insight: Gold supporting facts in multi-hop QA typically:
- Have high relevance to the query
- Cover DIFFERENT aspects of the question
- Complement each other (not redundant)

Algorithm:
1. Start with documents sorted by relevance
2. Greedily select documents that maximize: relevance + diversity bonus
3. Diversity = how different from already selected documents
"""

import numpy as np
from typing import List, Dict, Set, Tuple, Optional, Any
from dataclasses import dataclass

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from .data_structures import Document, IRI, ModalityType
from .config import OptimizationConfig


@dataclass
class RDSConfig:
    """Configuration for RDS algorithm"""
    # Weights for scoring
    relevance_weight: float = 0.6  # Weight for relevance score
    diversity_weight: float = 0.4  # Weight for diversity score

    # Thresholds
    min_relevance: float = 0.1  # Minimum relevance to consider
    similarity_threshold: float = 0.8  # Documents more similar than this get penalized

    # Selection parameters
    diversity_decay: float = 0.5  # How much to penalize similar documents

    # Token budget (optional)
    token_budget: Optional[int] = None


class RelevanceDiversitySelector:
    """
    Relevance-Diversity Selection algorithm.

    Optimizes: score(d) = α·Relevance(d) + β·Diversity(d|S)

    Where:
    - Relevance(d) = reranker/retrieval score
    - Diversity(d|S) = 1 - max_similarity(d, selected_docs)

    This encourages selecting documents that are:
    1. Relevant to the query
    2. Different from already selected documents
    """

    def __init__(self, config: OptimizationConfig, rds_config: Optional[RDSConfig] = None):
        self.config = config
        self.rds_config = rds_config or RDSConfig()
        self.encoder = getattr(config, 'encoder', None)

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        k: int = 5,
        token_budget: Optional[int] = None
    ) -> List[Document]:
        """
        Select k documents using relevance-diversity optimization.

        Args:
            documents: Candidate documents (should have relevance scores)
            iri: Information requirements (used for query-type awareness)
            query: Query string
            k: Number of documents to select
            token_budget: Optional token limit

        Returns:
            Selected documents
        """
        if not documents:
            return []

        if len(documents) <= k:
            return documents

        # Ensure all documents have embeddings for diversity calculation
        self._ensure_embeddings(documents)

        # Normalize relevance scores to [0, 1]
        self._normalize_relevance(documents)

        # Adjust weights based on query type
        alpha, beta = self._get_weights(iri)

        # Greedy selection with relevance-diversity optimization
        selected = self._greedy_select(
            documents=documents,
            k=k,
            alpha=alpha,
            beta=beta,
            token_budget=token_budget
        )

        return selected

    def _ensure_embeddings(self, documents: List[Document]):
        """Ensure all documents have embeddings"""
        for doc in documents:
            if doc.embedding is None and self.encoder is not None:
                try:
                    doc.embedding = self.encoder.encode(
                        doc.content[:512],
                        normalize_embeddings=True,
                        show_progress_bar=False
                    )
                except:
                    # Use content hash as fallback "embedding"
                    pass

    def _normalize_relevance(self, documents: List[Document]):
        """Normalize relevance scores to [0, 1]"""
        scores = [d.relevance_score if d.relevance_score else 0.5 for d in documents]
        min_score = min(scores)
        max_score = max(scores)

        if max_score > min_score:
            for i, doc in enumerate(documents):
                if doc.relevance_score is not None:
                    doc.relevance_score = (doc.relevance_score - min_score) / (max_score - min_score)

    def _get_weights(self, iri: IRI) -> Tuple[float, float]:
        """Get relevance/diversity weights based on query type"""
        query_type = iri.constraints.get('query_type', 'unknown') if iri.constraints else 'unknown'

        if 'comparison' in query_type:
            # Comparison queries need diverse documents (cover both entities)
            return 0.5, 0.5
        elif 'bridge' in query_type:
            # Bridge queries need diverse documents (different hops)
            return 0.5, 0.5
        elif 'factoid' in query_type:
            # Factoid queries prioritize relevance
            return 0.7, 0.3
        else:
            # Default: balanced with slight relevance preference
            return self.rds_config.relevance_weight, self.rds_config.diversity_weight

    def _compute_diversity(
        self,
        doc: Document,
        selected: List[Document]
    ) -> float:
        """
        Compute diversity score for a document given already selected documents.

        Diversity = 1 - max_similarity(doc, selected_docs)

        High diversity = document is different from all selected docs
        Low diversity = document is similar to at least one selected doc
        """
        if not selected:
            return 1.0  # First document gets full diversity bonus

        if doc.embedding is None:
            # Fallback: use content overlap
            return self._content_diversity(doc, selected)

        # Compute similarity to each selected document
        similarities = []
        for sel_doc in selected:
            if sel_doc.embedding is not None:
                sim = np.dot(doc.embedding, sel_doc.embedding)
                similarities.append(sim)

        if not similarities:
            return 1.0

        max_sim = max(similarities)

        # Apply diversity decay for high similarity
        if max_sim > self.rds_config.similarity_threshold:
            # Strong penalty for very similar documents
            diversity = (1 - max_sim) * self.rds_config.diversity_decay
        else:
            diversity = 1 - max_sim

        return max(0, diversity)

    def _content_diversity(self, doc: Document, selected: List[Document]) -> float:
        """Fallback diversity using content overlap"""
        doc_words = set(doc.content.lower().split())

        max_overlap = 0
        for sel_doc in selected:
            sel_words = set(sel_doc.content.lower().split())
            if doc_words and sel_words:
                overlap = len(doc_words & sel_words) / len(doc_words | sel_words)
                max_overlap = max(max_overlap, overlap)

        return 1 - max_overlap

    def _greedy_select(
        self,
        documents: List[Document],
        k: int,
        alpha: float,
        beta: float,
        token_budget: Optional[int] = None
    ) -> List[Document]:
        """
        Greedy selection maximizing relevance + diversity.

        At each step, select the document with highest:
        score = α·relevance + β·diversity
        """
        selected = []
        remaining = list(documents)
        current_tokens = 0

        # Filter by minimum relevance
        remaining = [d for d in remaining
                    if (d.relevance_score or 0) >= self.rds_config.min_relevance]

        # Sort by relevance initially
        remaining.sort(key=lambda d: d.relevance_score or 0, reverse=True)

        while len(selected) < k and remaining:
            best_doc = None
            best_score = -float('inf')

            for doc in remaining:
                # Check token budget
                if token_budget:
                    doc_tokens = doc.get_token_count() if hasattr(doc, 'get_token_count') else len(doc.content.split())
                    if current_tokens + doc_tokens > token_budget and selected:
                        continue

                # Compute relevance component
                relevance = doc.relevance_score if doc.relevance_score else 0.5

                # Compute diversity component
                diversity = self._compute_diversity(doc, selected)

                # Combined score
                score = alpha * relevance + beta * diversity

                if score > best_score:
                    best_score = score
                    best_doc = doc

            if best_doc is None:
                break

            selected.append(best_doc)
            remaining.remove(best_doc)

            if token_budget:
                doc_tokens = best_doc.get_token_count() if hasattr(best_doc, 'get_token_count') else len(best_doc.content.split())
                current_tokens += doc_tokens

        logger.debug(f"RDS: selected {len(selected)} docs, "
                    f"relevance_weight={alpha:.2f}, diversity_weight={beta:.2f}")

        return selected


class RDSEnhancedSelector(RelevanceDiversitySelector):
    """
    Enhanced RDS with additional features:
    - Information coverage tracking
    - Query-entity awareness (but as secondary signal)
    - Complementarity scoring
    """

    def __init__(self, config: OptimizationConfig, rds_config: Optional[RDSConfig] = None):
        super().__init__(config, rds_config)

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        k: int = 5,
        token_budget: Optional[int] = None
    ) -> List[Document]:
        """Enhanced selection with complementarity awareness"""

        if not documents:
            return []

        if len(documents) <= k:
            return documents

        # Ensure embeddings
        self._ensure_embeddings(documents)
        self._normalize_relevance(documents)

        # Get base weights
        alpha, beta = self._get_weights(iri)

        # Extract query entities for complementarity scoring
        query_entities = set(e.lower() for e in iri.entities) if iri.entities else set()

        # Enhanced greedy selection
        selected = self._enhanced_greedy_select(
            documents=documents,
            k=k,
            alpha=alpha,
            beta=beta,
            query_entities=query_entities,
            token_budget=token_budget
        )

        return selected

    def _enhanced_greedy_select(
        self,
        documents: List[Document],
        k: int,
        alpha: float,
        beta: float,
        query_entities: Set[str],
        token_budget: Optional[int] = None
    ) -> List[Document]:
        """
        Enhanced greedy selection with complementarity.

        Score = α·Relevance + β·Diversity + γ·Complementarity

        Complementarity: bonus for covering NEW query entities
        """
        selected = []
        remaining = list(documents)
        current_tokens = 0
        covered_entities = set()

        # Filter and sort
        remaining = [d for d in remaining
                    if (d.relevance_score or 0) >= self.rds_config.min_relevance]
        remaining.sort(key=lambda d: d.relevance_score or 0, reverse=True)

        # Small weight for complementarity (secondary signal)
        gamma = 0.1

        while len(selected) < k and remaining:
            best_doc = None
            best_score = -float('inf')

            for doc in remaining:
                # Token budget check
                if token_budget:
                    doc_tokens = doc.get_token_count() if hasattr(doc, 'get_token_count') else len(doc.content.split())
                    if current_tokens + doc_tokens > token_budget and selected:
                        continue

                # Relevance
                relevance = doc.relevance_score if doc.relevance_score else 0.5

                # Diversity
                diversity = self._compute_diversity(doc, selected)

                # Complementarity (NEW entities covered)
                doc_content = doc.content.lower()
                doc_title = doc.metadata.get('title', '') if doc.metadata else ''
                doc_text = doc_content + ' ' + doc_title.lower()

                new_entities = 0
                for entity in query_entities:
                    if entity in doc_text and entity not in covered_entities:
                        new_entities += 1

                complementarity = new_entities / max(len(query_entities), 1)

                # Combined score (complementarity is secondary)
                score = alpha * relevance + beta * diversity + gamma * complementarity

                if score > best_score:
                    best_score = score
                    best_doc = doc

            if best_doc is None:
                break

            selected.append(best_doc)
            remaining.remove(best_doc)

            # Update covered entities
            doc_content = best_doc.content.lower()
            doc_title = best_doc.metadata.get('title', '') if best_doc.metadata else ''
            doc_text = doc_content + ' ' + doc_title.lower()
            for entity in query_entities:
                if entity in doc_text:
                    covered_entities.add(entity)

            if token_budget:
                doc_tokens = best_doc.get_token_count() if hasattr(best_doc, 'get_token_count') else len(best_doc.content.split())
                current_tokens += doc_tokens

        logger.debug(f"RDS Enhanced: selected {len(selected)} docs, "
                    f"covered {len(covered_entities)}/{len(query_entities)} entities")

        return selected


# ============================================================
# Helper Functions for Integration
# ============================================================

def run_rds(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str,
    enhanced: bool = False
) -> List[Document]:
    """
    Run RDS document selection.

    Args:
        documents: Candidate documents
        iri: Information requirements
        k: Number of documents to select
        config: Configuration
        query: Query string
        enhanced: Use enhanced version

    Returns:
        Selected documents
    """
    rds_config = RDSConfig()

    if enhanced:
        selector = RDSEnhancedSelector(config, rds_config)
    else:
        selector = RelevanceDiversitySelector(config, rds_config)

    return selector.select(
        documents=documents,
        iri=iri,
        query=query,
        k=k
    )


def run_rds_enhanced(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str
) -> List[Document]:
    """Run enhanced RDS"""
    return run_rds(documents, iri, k, config, query, enhanced=True)
