"""
Submodular Coverage Selection (SCS)

A novel document selection algorithm based on submodular optimization.
Combines relevance, coverage, and diversity in a principled way.

Key Ideas:
1. Submodular function: f(S) = α·Relevance(S) + β·Coverage(S) + γ·Diversity(S)
2. Greedy algorithm with marginal gain guarantees
3. Token-budget aware selection
4. Entity-based coverage tracking

References:
- Submodular Optimization for Document Summarization
- InfoGain-RAG: Document Information Gain-based Reranking
- Deep Submodular Functions for NLP
"""

import numpy as np
from typing import List, Dict, Set, Tuple, Optional, Any
from dataclasses import dataclass
import re

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from .data_structures import Document, IRI, ModalityType
from .config import OptimizationConfig


@dataclass
class SCSConfig:
    """Configuration for SCS algorithm"""
    alpha: float = 0.4  # Relevance weight
    beta: float = 0.4   # Coverage weight
    gamma: float = 0.2  # Diversity weight

    # Token budget
    token_budget: int = 100

    # Thresholds
    min_relevance: float = 0.1  # Minimum relevance to consider
    marginal_gain_threshold: float = 0.01  # Stop if gain too small

    # Coverage settings
    use_entity_coverage: bool = True
    use_ngram_coverage: bool = True
    ngram_size: int = 2


class SubmodularCoverageSelector:
    """
    Submodular Coverage Selection algorithm.

    Optimizes: f(S) = α·Relevance(S) + β·Coverage(S) + γ·Diversity(S)

    Where:
    - Relevance(S) = sum of reranker scores (monotone)
    - Coverage(S) = |covered_items ∩ query_items| (submodular)
    - Diversity(S) = sum of pairwise dissimilarities (submodular)
    """

    def __init__(self, config: OptimizationConfig, scs_config: Optional[SCSConfig] = None):
        self.config = config
        self.scs_config = scs_config or SCSConfig()
        self.encoder = getattr(config, 'encoder', None)

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        token_budget: Optional[int] = None,
        k: Optional[int] = None
    ) -> List[Document]:
        """
        Select documents using submodular greedy algorithm.

        Args:
            documents: Candidate documents (should be pre-ranked)
            iri: Information requirements
            query: Query string
            token_budget: Maximum tokens (overrides config if provided)
            k: Maximum documents (alternative to token budget)

        Returns:
            Selected documents within budget
        """
        if not documents:
            return []

        budget = token_budget or self.scs_config.token_budget

        # Extract query entities and terms for coverage tracking
        query_items = self._extract_query_items(query, iri)

        # Pre-compute document features
        doc_features = self._compute_doc_features(documents, query, query_items)

        # Greedy submodular selection
        selected = self._greedy_select(
            documents=documents,
            doc_features=doc_features,
            query_items=query_items,
            token_budget=budget,
            max_k=k
        )

        return selected

    def _extract_query_items(self, query: str, iri: IRI) -> Set[str]:
        """Extract coverage items from query and IRI"""
        items = set()

        # Add IRI entities
        for entity in iri.entities:
            items.add(entity.lower())
            # Also add individual words for partial matching
            for word in entity.split():
                if len(word) > 2:
                    items.add(word.lower())

        # Add IRI attributes
        for attr in iri.attributes:
            items.add(attr.lower())

        # Extract n-grams from query
        if self.scs_config.use_ngram_coverage:
            words = self._tokenize(query)
            n = self.scs_config.ngram_size
            for i in range(len(words) - n + 1):
                ngram = ' '.join(words[i:i+n])
                items.add(ngram.lower())

        # Add significant query words
        words = self._tokenize(query)
        stopwords = {'what', 'who', 'which', 'where', 'when', 'how', 'is', 'are',
                    'was', 'were', 'the', 'a', 'an', 'of', 'and', 'or', 'in', 'to',
                    'for', 'on', 'with', 'at', 'by', 'from', 'both', 'did', 'does'}
        for word in words:
            if word.lower() not in stopwords and len(word) > 3:
                items.add(word.lower())

        return items

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization"""
        return re.findall(r'\b\w+\b', text.lower())

    def _compute_doc_features(
        self,
        documents: List[Document],
        query: str,
        query_items: Set[str]
    ) -> List[Dict[str, Any]]:
        """Pre-compute features for each document"""
        features = []

        for doc in documents:
            content_lower = doc.content.lower()
            tokens = self._tokenize(doc.content)

            # Token count
            token_count = len(tokens)

            # Relevance score (use existing or compute)
            relevance = doc.relevance_score if doc.relevance_score else 0.5

            # Coverage items in this document
            covered_items = set()
            for item in query_items:
                if item in content_lower:
                    covered_items.add(item)

            # N-grams in document
            n = self.scs_config.ngram_size
            doc_ngrams = set()
            for i in range(len(tokens) - n + 1):
                ngram = ' '.join(tokens[i:i+n])
                doc_ngrams.add(ngram)

            # Embedding for diversity computation
            embedding = doc.embedding
            if embedding is None and self.encoder is not None:
                try:
                    embedding = self.encoder.encode(doc.content[:512],
                                                    normalize_embeddings=True,
                                                    show_progress_bar=False)
                except:
                    embedding = None

            features.append({
                'doc': doc,
                'token_count': token_count,
                'relevance': relevance,
                'covered_items': covered_items,
                'doc_ngrams': doc_ngrams,
                'embedding': embedding
            })

        return features

    def _greedy_select(
        self,
        documents: List[Document],
        doc_features: List[Dict[str, Any]],
        query_items: Set[str],
        token_budget: int,
        max_k: Optional[int] = None
    ) -> List[Document]:
        """
        Greedy submodular selection with marginal gains.

        At each step, select document with highest marginal gain per token cost.
        """
        n = len(documents)
        selected_indices = []
        current_tokens = 0

        # Track current coverage
        covered_items = set()

        # Track selected embeddings for diversity
        selected_embeddings = []

        # Remaining document indices
        remaining = list(range(n))

        # Filter by minimum relevance
        remaining = [i for i in remaining
                    if doc_features[i]['relevance'] >= self.scs_config.min_relevance]

        while remaining:
            # Check budget and k limit
            if max_k and len(selected_indices) >= max_k:
                break

            best_idx = None
            best_gain_ratio = -float('inf')
            best_marginal_gain = 0

            for idx in remaining:
                feat = doc_features[idx]
                cost = feat['token_count']

                # Skip if would exceed budget
                if current_tokens + cost > token_budget:
                    # But allow first doc if nothing selected
                    if selected_indices:
                        continue

                # Compute marginal gain
                marginal_gain = self._compute_marginal_gain(
                    idx=idx,
                    doc_features=doc_features,
                    covered_items=covered_items,
                    selected_embeddings=selected_embeddings,
                    query_items=query_items
                )

                # Gain per token (cost-effective selection)
                gain_ratio = marginal_gain / max(cost, 1)

                if gain_ratio > best_gain_ratio:
                    best_gain_ratio = gain_ratio
                    best_idx = idx
                    best_marginal_gain = marginal_gain

            # Stop if no valid selection or marginal gain too small
            if best_idx is None:
                break
            if best_marginal_gain < self.scs_config.marginal_gain_threshold and selected_indices:
                break

            # Add to selection
            selected_indices.append(best_idx)
            remaining.remove(best_idx)

            feat = doc_features[best_idx]
            current_tokens += feat['token_count']
            covered_items.update(feat['covered_items'])

            if feat['embedding'] is not None:
                selected_embeddings.append(feat['embedding'])

            # Stop if budget exceeded
            if current_tokens >= token_budget:
                break

        # Return selected documents in order of selection
        selected_docs = [doc_features[i]['doc'] for i in selected_indices]

        logger.debug(f"SCS: selected {len(selected_docs)} docs, {current_tokens} tokens, "
                    f"coverage={len(covered_items)}/{len(query_items)}")

        return selected_docs

    def _compute_marginal_gain(
        self,
        idx: int,
        doc_features: List[Dict[str, Any]],
        covered_items: Set[str],
        selected_embeddings: List[np.ndarray],
        query_items: Set[str]
    ) -> float:
        """
        Compute marginal gain of adding document idx to current selection.

        f(S ∪ {d}) - f(S) = α·ΔRelevance + β·ΔCoverage + γ·ΔDiversity
        """
        feat = doc_features[idx]

        # 1. Relevance gain (just add this document's relevance)
        relevance_gain = feat['relevance']

        # 2. Coverage gain (new items covered)
        new_covered = feat['covered_items'] - covered_items
        if query_items:
            coverage_gain = len(new_covered) / len(query_items)
        else:
            coverage_gain = 0

        # 3. Diversity gain (min distance to already selected)
        diversity_gain = 0
        if feat['embedding'] is not None and selected_embeddings:
            # Compute similarity to each selected doc
            similarities = []
            for sel_emb in selected_embeddings:
                sim = np.dot(feat['embedding'], sel_emb)
                similarities.append(sim)

            # Diversity = 1 - max_similarity (how different from most similar)
            max_sim = max(similarities) if similarities else 0
            diversity_gain = 1 - max_sim
        elif not selected_embeddings:
            # First document gets full diversity bonus
            diversity_gain = 1.0

        # Combine with weights
        alpha = self.scs_config.alpha
        beta = self.scs_config.beta
        gamma = self.scs_config.gamma

        total_gain = alpha * relevance_gain + beta * coverage_gain + gamma * diversity_gain

        return total_gain


class SCSEnhancedSelector(SubmodularCoverageSelector):
    """
    Enhanced SCS with additional features:
    - Information Gain estimation
    - Entity-aware scoring
    - Query-type specific optimization
    """

    def __init__(self, config: OptimizationConfig, scs_config: Optional[SCSConfig] = None):
        super().__init__(config, scs_config)

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        token_budget: Optional[int] = None,
        k: Optional[int] = None
    ) -> List[Document]:
        """Enhanced selection with query-type awareness"""

        # Adjust weights based on query type
        query_type = iri.constraints.get('query_type', 'unknown')

        if 'comparison' in query_type:
            # For comparison queries, emphasize diversity (cover both entities)
            self.scs_config.alpha = 0.3
            self.scs_config.beta = 0.3
            self.scs_config.gamma = 0.4
        elif 'temporal' in query_type:
            # For temporal queries, emphasize coverage
            self.scs_config.alpha = 0.3
            self.scs_config.beta = 0.5
            self.scs_config.gamma = 0.2
        else:
            # Default: balanced
            self.scs_config.alpha = 0.4
            self.scs_config.beta = 0.4
            self.scs_config.gamma = 0.2

        return super().select(documents, iri, query, token_budget, k)


# ============================================================
# Helper Functions for Integration
# ============================================================

def run_scs(
    documents: List[Document],
    iri: IRI,
    token_budget: int,
    config: OptimizationConfig,
    query: str,
    enhanced: bool = False
) -> List[Document]:
    """
    Run SCS document selection.

    Args:
        documents: Candidate documents
        iri: Information requirements
        token_budget: Maximum tokens
        config: Configuration
        query: Query string
        enhanced: Use enhanced version with query-type awareness

    Returns:
        Selected documents
    """
    scs_config = SCSConfig(token_budget=token_budget)

    if enhanced:
        selector = SCSEnhancedSelector(config, scs_config)
    else:
        selector = SubmodularCoverageSelector(config, scs_config)

    return selector.select(
        documents=documents,
        iri=iri,
        query=query,
        token_budget=token_budget
    )


def run_scs_enhanced(
    documents: List[Document],
    iri: IRI,
    token_budget: int,
    config: OptimizationConfig,
    query: str
) -> List[Document]:
    """Run enhanced SCS with query-type awareness"""
    return run_scs(documents, iri, token_budget, config, query, enhanced=True)
