"""
Recall-Guided Submodular Selection (RGSS)

A hybrid algorithm that combines:
1. Entity coverage guarantee for high recall
2. Reranker-guided selection for relevance
3. Submodular optimization for diversity/efficiency

Key Innovation:
- Two-phase selection: Coverage-first, then submodular refinement
- Bridge entity detection for multi-hop questions
- Adaptive thresholds based on query complexity

References:
- Submodular Optimization for Document Summarization
- Multi-hop QA Entity Graph Methods
- InfoGain-RAG: Document Information Gain-based Reranking
"""

import numpy as np
from typing import List, Dict, Set, Tuple, Optional, Any
from dataclasses import dataclass, field
import re
from collections import defaultdict

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from .data_structures import Document, IRI, ModalityType
from .config import OptimizationConfig


@dataclass
class RGSSConfig:
    """Configuration for RGSS algorithm"""
    # Weights for submodular function
    alpha: float = 0.35  # Relevance weight
    beta: float = 0.45   # Coverage weight (higher for recall)
    gamma: float = 0.20  # Diversity weight

    # Recall optimization parameters
    min_entity_coverage: float = 0.85  # Must cover 85% of query entities
    min_docs: int = 2  # Minimum documents to select
    max_docs: int = 10  # Maximum documents

    # Relevance thresholds
    high_relevance_threshold: float = 0.6  # Auto-include docs above this
    min_relevance: float = 0.15  # Filter out docs below this

    # Multi-hop awareness
    use_bridge_entities: bool = True
    bridge_entity_bonus: float = 0.25  # Bonus for bridge entity coverage

    # Token budget
    token_budget: int = 300

    # Stopping criteria
    marginal_gain_threshold: float = 0.005  # Lower threshold for better recall
    coverage_satisfied_threshold: float = 0.9  # When to relax selection


@dataclass
class EntityInfo:
    """Information about an entity"""
    name: str
    is_bridge: bool = False  # Bridge entity between hops
    importance: float = 1.0
    covered_by: List[int] = field(default_factory=list)  # Document indices


class RecallGuidedSubmodularSelector:
    """
    Recall-Guided Submodular Selection (RGSS)

    Two-phase algorithm:
    Phase 1: Coverage Guarantee
        - Identify query entities and bridge entities
        - Select minimum set of documents to cover all entities
        - Prioritize high-relevance documents

    Phase 2: Submodular Refinement
        - Use greedy submodular selection for remaining budget
        - Optimize: f(S) = α·Relevance + β·Coverage + γ·Diversity
        - Early stopping when marginal gain is low
    """

    def __init__(self, config: OptimizationConfig, rgss_config: Optional[RGSSConfig] = None):
        self.config = config
        self.rgss_config = rgss_config or RGSSConfig()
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
        Select documents using RGSS algorithm.

        Args:
            documents: Candidate documents (should be pre-ranked by reranker)
            iri: Information requirements from query
            query: Original query string
            token_budget: Maximum tokens (overrides config)
            k: Maximum documents (overrides config)

        Returns:
            Selected documents with high recall and efficiency
        """
        if not documents:
            return []

        budget = token_budget or self.rgss_config.token_budget
        max_k = k or self.rgss_config.max_docs

        # Step 1: Extract and analyze entities
        entity_info = self._analyze_entities(query, iri, documents)

        # Step 2: Compute document features
        doc_features = self._compute_doc_features(documents, query, entity_info)

        # Step 3: Phase 1 - Coverage guarantee selection
        phase1_indices = self._phase1_coverage_selection(
            documents, doc_features, entity_info, max_k
        )

        # Step 4: Phase 2 - Submodular refinement
        selected_indices = self._phase2_submodular_refinement(
            documents, doc_features, entity_info,
            phase1_indices, budget, max_k
        )

        # Return selected documents
        selected_docs = [documents[i] for i in selected_indices]

        # Log selection info
        total_tokens = sum(doc_features[i]['token_count'] for i in selected_indices)
        covered = self._compute_coverage(selected_indices, entity_info)
        logger.debug(f"RGSS: selected {len(selected_docs)} docs, {total_tokens} tokens, "
                    f"entity coverage={covered:.2f}")

        return selected_docs

    def _analyze_entities(
        self,
        query: str,
        iri: IRI,
        documents: List[Document]
    ) -> Dict[str, EntityInfo]:
        """
        Analyze entities from query and IRI.
        Identify bridge entities for multi-hop questions.
        """
        entities = {}

        # Add IRI entities with importance
        for i, entity in enumerate(iri.entities):
            entity_lower = entity.lower()
            # First entities are usually more important
            importance = 1.0 - (i * 0.1)
            entities[entity_lower] = EntityInfo(
                name=entity,
                importance=max(0.5, importance),
                is_bridge=False
            )

        # Add IRI attributes as pseudo-entities
        for attr in iri.attributes:
            attr_lower = attr.lower()
            if attr_lower not in entities:
                entities[attr_lower] = EntityInfo(
                    name=attr,
                    importance=0.7,
                    is_bridge=False
                )

        # Detect bridge entities (appear in documents but link query entities)
        if self.rgss_config.use_bridge_entities:
            bridge_candidates = self._detect_bridge_entities(
                query, iri, documents, entities
            )
            for bridge in bridge_candidates:
                bridge_lower = bridge.lower()
                if bridge_lower not in entities:
                    entities[bridge_lower] = EntityInfo(
                        name=bridge,
                        importance=0.8,  # High importance for bridges
                        is_bridge=True
                    )

        # Map which documents cover each entity
        for entity_key, entity_info in entities.items():
            for i, doc in enumerate(documents):
                # Check both content and title for entity matches
                content_lower = doc.content.lower()
                title = doc.metadata.get('title', '') if doc.metadata else ''
                title_lower = title.lower() if title else ""
                full_text = content_lower + " " + title_lower
                if entity_key in full_text:
                    entity_info.covered_by.append(i)

        return entities

    def _detect_bridge_entities(
        self,
        query: str,
        iri: IRI,
        documents: List[Document],
        known_entities: Dict[str, EntityInfo]
    ) -> List[str]:
        """
        Detect bridge entities that connect query entities.

        For multi-hop questions like "Where was the director of Inception born?":
        - Query entities: Inception, birthplace
        - Bridge entity: Christopher Nolan (connects Inception → birthplace)
        """
        bridge_entities = []

        # Find entities that appear frequently in high-relevance documents
        # but are not in the query
        entity_doc_count = defaultdict(int)

        # Only look at top documents
        top_docs = documents[:min(10, len(documents))]

        for doc in top_docs:
            # Extract capitalized phrases (potential entities)
            # Simple heuristic: words starting with capital letters
            words = doc.content.split()
            i = 0
            while i < len(words):
                if words[i] and words[i][0].isupper():
                    # Try to capture multi-word entities
                    entity_parts = [words[i].strip('.,;:')]
                    j = i + 1
                    while j < len(words) and words[j] and words[j][0].isupper():
                        entity_parts.append(words[j].strip('.,;:'))
                        j += 1

                    entity = ' '.join(entity_parts)
                    entity_lower = entity.lower()

                    # Skip if it's a known query entity or too short
                    if (entity_lower not in known_entities and
                        len(entity) > 3 and
                        entity_lower not in query.lower()):
                        entity_doc_count[entity] += 1

                    i = j
                else:
                    i += 1

        # Select entities that appear in multiple documents
        for entity, count in entity_doc_count.items():
            if count >= 2:  # Appears in at least 2 top documents
                bridge_entities.append(entity)

        # Limit number of bridge entities
        bridge_entities = bridge_entities[:5]

        return bridge_entities

    def _compute_doc_features(
        self,
        documents: List[Document],
        query: str,
        entity_info: Dict[str, EntityInfo]
    ) -> List[Dict[str, Any]]:
        """Compute features for each document"""
        features = []

        for i, doc in enumerate(documents):
            content_lower = doc.content.lower()
            title = doc.metadata.get('title', '') if doc.metadata else ''
            title_lower = title.lower() if title else ""
            full_text = content_lower + " " + title_lower
            tokens = self._tokenize(doc.content)
            token_count = len(tokens)

            # Relevance from reranker
            relevance = doc.relevance_score if doc.relevance_score else 0.5

            # Entities covered by this document
            covered_entities = set()
            entity_coverage_score = 0.0

            for entity_key, info in entity_info.items():
                if entity_key in full_text:
                    covered_entities.add(entity_key)
                    # Weight by entity importance
                    entity_coverage_score += info.importance
                    # Bonus for bridge entities
                    if info.is_bridge:
                        entity_coverage_score += self.rgss_config.bridge_entity_bonus

            # Normalize coverage score
            max_possible = sum(e.importance for e in entity_info.values())
            if max_possible > 0:
                entity_coverage_score /= max_possible

            # N-grams for diversity computation
            doc_ngrams = set()
            for j in range(len(tokens) - 1):
                ngram = ' '.join(tokens[j:j+2])
                doc_ngrams.add(ngram)

            # Embedding
            embedding = doc.embedding
            if embedding is None and self.encoder is not None:
                try:
                    embedding = self.encoder.encode(
                        doc.content[:512],
                        normalize_embeddings=True,
                        show_progress_bar=False
                    )
                except:
                    embedding = None

            features.append({
                'doc': doc,
                'index': i,
                'token_count': token_count,
                'relevance': relevance,
                'covered_entities': covered_entities,
                'entity_coverage_score': entity_coverage_score,
                'doc_ngrams': doc_ngrams,
                'embedding': embedding
            })

        return features

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization"""
        return re.findall(r'\b\w+\b', text.lower())

    def _phase1_coverage_selection(
        self,
        documents: List[Document],
        doc_features: List[Dict[str, Any]],
        entity_info: Dict[str, EntityInfo],
        max_k: int
    ) -> List[int]:
        """
        Phase 1: Coverage Guarantee Selection

        Select minimum set of documents to cover all query entities.
        Uses weighted set cover approach.
        """
        selected = []
        remaining_entities = set(entity_info.keys())

        # First, include any documents with very high relevance
        high_rel_threshold = self.rgss_config.high_relevance_threshold
        for i, feat in enumerate(doc_features):
            if feat['relevance'] >= high_rel_threshold:
                if i not in selected:
                    selected.append(i)
                    remaining_entities -= feat['covered_entities']
                if len(selected) >= max_k:
                    break

        # Greedy set cover for remaining entities
        while remaining_entities and len(selected) < max_k:
            best_idx = None
            best_score = -1

            for i, feat in enumerate(doc_features):
                if i in selected:
                    continue
                if feat['relevance'] < self.rgss_config.min_relevance:
                    continue

                # Count new entities covered
                new_covered = feat['covered_entities'] & remaining_entities
                if not new_covered:
                    continue

                # Score: (new coverage * relevance) / token_cost
                coverage_gain = sum(entity_info[e].importance for e in new_covered)
                relevance = feat['relevance']
                cost = max(feat['token_count'], 1)

                score = (coverage_gain * relevance) / (cost ** 0.5)  # sqrt cost for less aggressive pruning

                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx is None:
                break

            selected.append(best_idx)
            remaining_entities -= doc_features[best_idx]['covered_entities']

        # Ensure minimum documents
        if len(selected) < self.rgss_config.min_docs:
            # Add top relevance documents
            for i, feat in enumerate(doc_features):
                if i not in selected:
                    selected.append(i)
                if len(selected) >= self.rgss_config.min_docs:
                    break

        logger.debug(f"Phase 1: selected {len(selected)} docs, "
                    f"remaining entities: {len(remaining_entities)}")

        return selected

    def _phase2_submodular_refinement(
        self,
        documents: List[Document],
        doc_features: List[Dict[str, Any]],
        entity_info: Dict[str, EntityInfo],
        phase1_indices: List[int],
        token_budget: int,
        max_k: int
    ) -> List[int]:
        """
        Phase 2: Submodular Refinement

        Starting from Phase 1 selection, use submodular optimization
        to add more documents if budget allows.
        """
        selected = list(phase1_indices)

        # Current state
        current_tokens = sum(doc_features[i]['token_count'] for i in selected)
        covered_entities = set()
        selected_embeddings = []

        for i in selected:
            covered_entities.update(doc_features[i]['covered_entities'])
            if doc_features[i]['embedding'] is not None:
                selected_embeddings.append(doc_features[i]['embedding'])

        # Check if we've already met coverage target
        coverage = self._compute_coverage(selected, entity_info)

        # Remaining candidates
        remaining = [i for i in range(len(documents))
                    if i not in selected and
                    doc_features[i]['relevance'] >= self.rgss_config.min_relevance]

        # Sort remaining by relevance for tie-breaking
        remaining.sort(key=lambda i: doc_features[i]['relevance'], reverse=True)

        # Greedy submodular extension
        while remaining and len(selected) < max_k:
            # If budget exceeded, stop
            if current_tokens >= token_budget:
                break

            best_idx = None
            best_gain_ratio = -float('inf')
            best_gain = 0

            for idx in remaining:
                feat = doc_features[idx]
                cost = feat['token_count']

                # Skip if would exceed budget significantly
                if current_tokens + cost > token_budget * 1.2:
                    continue

                # Compute marginal gain
                gain = self._compute_marginal_gain(
                    idx, doc_features, covered_entities,
                    selected_embeddings, entity_info
                )

                # Cost-effective ratio (with sqrt for less aggressive pruning)
                gain_ratio = gain / (cost ** 0.5)

                if gain_ratio > best_gain_ratio:
                    best_gain_ratio = gain_ratio
                    best_idx = idx
                    best_gain = gain

            # Stopping criteria
            if best_idx is None:
                break

            # If coverage is already high and gain is low, stop
            if (coverage >= self.rgss_config.coverage_satisfied_threshold and
                best_gain < self.rgss_config.marginal_gain_threshold):
                break

            # Add to selection
            selected.append(best_idx)
            remaining.remove(best_idx)

            feat = doc_features[best_idx]
            current_tokens += feat['token_count']
            covered_entities.update(feat['covered_entities'])

            if feat['embedding'] is not None:
                selected_embeddings.append(feat['embedding'])

            # Update coverage
            coverage = self._compute_coverage(selected, entity_info)

        return selected

    def _compute_marginal_gain(
        self,
        idx: int,
        doc_features: List[Dict[str, Any]],
        covered_entities: Set[str],
        selected_embeddings: List[np.ndarray],
        entity_info: Dict[str, EntityInfo]
    ) -> float:
        """
        Compute marginal gain of adding document.

        f(S ∪ {d}) - f(S) = α·ΔRelevance + β·ΔCoverage + γ·ΔDiversity
        """
        feat = doc_features[idx]
        cfg = self.rgss_config

        # 1. Relevance gain
        relevance_gain = feat['relevance']

        # 2. Coverage gain (weighted by entity importance)
        new_covered = feat['covered_entities'] - covered_entities
        coverage_gain = 0.0
        for entity in new_covered:
            if entity in entity_info:
                info = entity_info[entity]
                coverage_gain += info.importance
                if info.is_bridge:
                    coverage_gain += cfg.bridge_entity_bonus

        # Normalize
        max_possible = sum(e.importance for e in entity_info.values())
        if max_possible > 0:
            coverage_gain /= max_possible

        # 3. Diversity gain
        diversity_gain = 0.0
        if feat['embedding'] is not None and selected_embeddings:
            similarities = [np.dot(feat['embedding'], emb)
                          for emb in selected_embeddings]
            max_sim = max(similarities) if similarities else 0
            diversity_gain = 1 - max_sim
        elif not selected_embeddings:
            diversity_gain = 1.0

        # Combine with weights
        total_gain = (cfg.alpha * relevance_gain +
                     cfg.beta * coverage_gain +
                     cfg.gamma * diversity_gain)

        return total_gain

    def _compute_coverage(
        self,
        selected_indices: List[int],
        entity_info: Dict[str, EntityInfo]
    ) -> float:
        """Compute entity coverage ratio"""
        if not entity_info:
            return 1.0

        covered = set()
        for idx in selected_indices:
            for entity_key, info in entity_info.items():
                if idx in info.covered_by:
                    covered.add(entity_key)

        return len(covered) / len(entity_info)


class RGSSEnhanced(RecallGuidedSubmodularSelector):
    """
    Enhanced RGSS with query-type specific optimization.
    """

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        token_budget: Optional[int] = None,
        k: Optional[int] = None
    ) -> List[Document]:
        """Enhanced selection with query-type awareness"""

        # Adjust parameters based on query type
        query_type = iri.constraints.get('query_type', 'unknown')
        query_lower = query.lower()

        # Detect query characteristics
        is_comparison = any(w in query_lower for w in ['both', 'and', 'compare', 'difference', 'between'])
        is_temporal = any(w in query_lower for w in ['when', 'year', 'date', 'before', 'after'])
        is_multi_entity = len(iri.entities) >= 2

        if is_comparison or is_multi_entity:
            # For comparison/multi-entity: emphasize coverage and diversity
            self.rgss_config.alpha = 0.25
            self.rgss_config.beta = 0.50
            self.rgss_config.gamma = 0.25
            self.rgss_config.min_entity_coverage = 0.90
        elif is_temporal:
            # For temporal: emphasize coverage
            self.rgss_config.alpha = 0.30
            self.rgss_config.beta = 0.50
            self.rgss_config.gamma = 0.20
        else:
            # Default balanced
            self.rgss_config.alpha = 0.35
            self.rgss_config.beta = 0.45
            self.rgss_config.gamma = 0.20

        return super().select(documents, iri, query, token_budget, k)


# ============================================================
# Helper Functions for Integration
# ============================================================

def run_rgss(
    documents: List[Document],
    iri: IRI,
    token_budget: int,
    config: OptimizationConfig,
    query: str,
    enhanced: bool = False
) -> List[Document]:
    """
    Run RGSS document selection.

    Args:
        documents: Candidate documents
        iri: Information requirements
        token_budget: Maximum tokens
        config: Configuration
        query: Query string
        enhanced: Use enhanced version

    Returns:
        Selected documents
    """
    rgss_config = RGSSConfig(token_budget=token_budget)

    if enhanced:
        selector = RGSSEnhanced(config, rgss_config)
    else:
        selector = RecallGuidedSubmodularSelector(config, rgss_config)

    return selector.select(
        documents=documents,
        iri=iri,
        query=query,
        token_budget=token_budget
    )


def run_rgss_enhanced(
    documents: List[Document],
    iri: IRI,
    token_budget: int,
    config: OptimizationConfig,
    query: str
) -> List[Document]:
    """Run enhanced RGSS with query-type awareness"""
    return run_rgss(documents, iri, token_budget, config, query, enhanced=True)
