"""
TBSC: Token-Budget Submodular Coverage

A novel document/sentence selection algorithm for RAG that optimizes
Submodular Mutual Information (SMI) under token budget constraints.

Key innovations:
1. Token budget constraint instead of fixed k
2. Gain-per-token ratio for cost-effective selection
3. SMI-based objective (query relevance + coverage)
4. Sentence-level granularity option
5. CELF-style lazy evaluation for efficiency

References:
- Submodular Mutual Information: https://arxiv.org/abs/2402.13454
- Budgeted Submodular Maximization: https://arxiv.org/abs/2007.04937
- CELF Algorithm: Leskovec et al.
"""

import numpy as np
import heapq
import re
from typing import List, Set, Dict, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from loguru import logger
import time

from .data_structures import Document, IRI, ModalityType
from .config import OptimizationConfig


@dataclass
class Sentence:
    """Represents a sentence unit for fine-grained selection"""
    sent_id: str
    content: str
    tokens: int
    embedding: Optional[np.ndarray] = None
    doc_id: str = ""  # Parent document ID
    doc_title: str = ""  # Parent document title
    position: int = 0  # Position in original document
    relevance_score: float = 0.0  # Inherited from parent doc

    def __hash__(self):
        return hash(self.sent_id)

    def __eq__(self, other):
        if isinstance(other, Sentence):
            return self.sent_id == other.sent_id
        return False


@dataclass
class QueryAspect:
    """Represents a query aspect (entity, attribute, operation)"""
    aspect_id: str
    aspect_type: str  # 'entity', 'attribute', 'operation', 'temporal'
    text: str
    weight: float
    embedding: Optional[np.ndarray] = None


@dataclass
class TBSCResult:
    """Result of TBSC selection"""
    selected_sentences: List[Sentence]
    selected_documents: List[Document]  # Reconstructed documents
    total_tokens: int
    budget_used: float  # Percentage of budget used
    aspect_coverage: Dict[str, float]
    objective_score: float
    selection_order: List[str]  # Order of selection for debugging
    stats: Dict[str, Any] = field(default_factory=dict)


class TBSCSelector:
    """
    Token-Budget Submodular Coverage Selector

    Optimizes: max I_f(S; Q) subject to Σ tokens(s) ≤ B

    where I_f is Submodular Mutual Information based on Facility Location
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config

        # Get encoder from config
        self.encoder = getattr(config, 'encoder', None)
        if self.encoder is None:
            logger.warning("No encoder provided - using fallback similarity")

        # TBSC parameters
        self.eta = 0.5  # Balance between coverage and relevance (η in FLQMI)
        self.diversity_penalty = 0.3  # Penalty for redundant selections
        self.coverage_threshold = 0.85  # Early stop if all aspects covered
        self.min_sentence_tokens = 5  # Skip very short sentences

        # Aspect weights
        self.entity_weight = 1.0
        self.attribute_weight = 0.7
        self.operation_weight = 0.5
        self.temporal_weight = 0.6

        logger.info("Initialized TBSC Selector")

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        token_budget: int,
        query: Optional[str] = None,
        mode: str = "sentence"  # "sentence" or "document"
    ) -> TBSCResult:
        """
        Main selection method

        Args:
            documents: Candidate documents
            iri: Information Requirement Intent
            token_budget: Maximum tokens to select
            query: Original query string (optional, for additional context)
            mode: "sentence" for fine-grained, "document" for coarse selection

        Returns:
            TBSCResult with selected content
        """
        start_time = time.time()

        logger.info(f"TBSC Selection: budget={token_budget}, mode={mode}, docs={len(documents)}")

        # Phase 1: Extract query aspects
        aspects = self._extract_aspects(iri, query)
        logger.debug(f"Extracted {len(aspects)} query aspects")

        if mode == "sentence":
            result = self._select_sentences(documents, aspects, token_budget)
        else:
            result = self._select_documents(documents, aspects, token_budget)

        result.stats['time'] = time.time() - start_time
        result.stats['mode'] = mode
        result.stats['num_aspects'] = len(aspects)

        logger.info(
            f"TBSC completed: {result.total_tokens}/{token_budget} tokens, "
            f"coverage={np.mean(list(result.aspect_coverage.values())):.2%}, "
            f"time={result.stats['time']:.2f}s"
        )

        return result

    def _extract_aspects(self, iri: IRI, query: Optional[str] = None) -> List[QueryAspect]:
        """Extract and encode query aspects from IRI"""
        aspects = []
        aspect_id = 0

        # Entity aspects (highest weight)
        for i, entity in enumerate(iri.entities):
            weight = self.entity_weight * (0.95 ** i)  # Slight decay for later entities
            aspect = QueryAspect(
                aspect_id=f"entity_{aspect_id}",
                aspect_type="entity",
                text=entity,
                weight=weight,
                embedding=self._encode_text(entity)
            )
            aspects.append(aspect)
            aspect_id += 1

        # Attribute aspects
        for i, attr in enumerate(iri.attributes):
            weight = self.attribute_weight * (0.9 ** i)
            aspect = QueryAspect(
                aspect_id=f"attr_{aspect_id}",
                aspect_type="attribute",
                text=attr,
                weight=weight,
                embedding=self._encode_text(attr)
            )
            aspects.append(aspect)
            aspect_id += 1

        # Operation aspects
        for i, op in enumerate(iri.operations):
            weight = self.operation_weight * (0.85 ** i)
            aspect = QueryAspect(
                aspect_id=f"op_{aspect_id}",
                aspect_type="operation",
                text=op,
                weight=weight,
                embedding=self._encode_text(op)
            )
            aspects.append(aspect)
            aspect_id += 1

        # Temporal context
        if iri.temporal_context:
            temporal_text = iri.temporal_context if isinstance(iri.temporal_context, str) else " ".join(iri.temporal_context)
            aspect = QueryAspect(
                aspect_id=f"temporal_{aspect_id}",
                aspect_type="temporal",
                text=temporal_text,
                weight=self.temporal_weight,
                embedding=self._encode_text(temporal_text)
            )
            aspects.append(aspect)

        return aspects

    def _encode_text(self, text: str) -> np.ndarray:
        """Encode text to embedding"""
        if self.encoder is not None:
            try:
                embedding = self.encoder.encode(
                    text,
                    normalize_embeddings=True,
                    show_progress_bar=False
                )
                return embedding
            except Exception as e:
                logger.warning(f"Encoding failed for '{text}': {e}")

        # Fallback: random but deterministic embedding
        np.random.seed(hash(text) % 2**32)
        embedding = np.random.randn(384)
        return embedding / np.linalg.norm(embedding)

    def _select_sentences(
        self,
        documents: List[Document],
        aspects: List[QueryAspect],
        token_budget: int
    ) -> TBSCResult:
        """Sentence-level selection with CELF optimization"""

        # Phase 1: Decompose documents into sentences
        sentences = self._decompose_to_sentences(documents)
        logger.debug(f"Decomposed into {len(sentences)} sentences")

        if not sentences:
            return self._empty_result(token_budget)

        # Phase 2: CELF-style greedy selection
        selected, aspect_coverage, selection_order = self._celf_greedy_select(
            sentences, aspects, token_budget
        )

        # Phase 3: Reconstruct documents from selected sentences
        selected_docs = self._reconstruct_documents(selected, documents)

        # Compute final objective
        objective = self._compute_smi_objective(selected, aspects, aspect_coverage)

        return TBSCResult(
            selected_sentences=selected,
            selected_documents=selected_docs,
            total_tokens=sum(s.tokens for s in selected),
            budget_used=sum(s.tokens for s in selected) / token_budget,
            aspect_coverage={a.aspect_id: aspect_coverage.get(a.aspect_id, 0.0) for a in aspects},
            objective_score=objective,
            selection_order=selection_order,
            stats={'num_sentences': len(sentences), 'num_selected': len(selected)}
        )

    def _select_documents(
        self,
        documents: List[Document],
        aspects: List[QueryAspect],
        token_budget: int
    ) -> TBSCResult:
        """Document-level selection (coarser granularity)"""

        # Convert documents to "sentences" (treat each doc as one unit)
        doc_units = []
        for doc in documents:
            tokens = int(doc.get_token_count())

            # Encode document if not already
            if doc.embedding is None:
                doc.embedding = self._encode_text(doc.content[:1000])  # Truncate for encoding

            unit = Sentence(
                sent_id=doc.doc_id,
                content=doc.content,
                tokens=tokens,
                embedding=doc.embedding,
                doc_id=doc.doc_id,
                doc_title=doc.metadata.get('title', '') if doc.metadata else '',
                position=0,
                relevance_score=doc.relevance_score or 0.0
            )
            doc_units.append(unit)

        # Use same CELF selection
        selected, aspect_coverage, selection_order = self._celf_greedy_select(
            doc_units, aspects, token_budget
        )

        # Map back to documents
        selected_doc_ids = {s.doc_id for s in selected}
        selected_docs = [d for d in documents if d.doc_id in selected_doc_ids]

        objective = self._compute_smi_objective(selected, aspects, aspect_coverage)

        return TBSCResult(
            selected_sentences=selected,
            selected_documents=selected_docs,
            total_tokens=sum(s.tokens for s in selected),
            budget_used=sum(s.tokens for s in selected) / token_budget,
            aspect_coverage={a.aspect_id: aspect_coverage.get(a.aspect_id, 0.0) for a in aspects},
            objective_score=objective,
            selection_order=selection_order,
            stats={'num_documents': len(documents), 'num_selected': len(selected)}
        )

    def _decompose_to_sentences(self, documents: List[Document]) -> List[Sentence]:
        """Split documents into sentences"""
        sentences = []

        for doc in documents:
            if doc.modality != ModalityType.TEXT:
                continue

            # Split by sentence boundaries
            raw_sents = self._split_sentences(doc.content)

            for i, sent_text in enumerate(raw_sents):
                sent_text = sent_text.strip()
                if not sent_text:
                    continue

                # Estimate tokens (words * 1.3 for subword tokenization)
                tokens = int(len(sent_text.split()) * 1.3)

                if tokens < self.min_sentence_tokens:
                    continue

                # Encode sentence
                embedding = self._encode_text(sent_text)

                sentence = Sentence(
                    sent_id=f"{doc.doc_id}_s{i}",
                    content=sent_text,
                    tokens=tokens,
                    embedding=embedding,
                    doc_id=doc.doc_id,
                    doc_title=doc.metadata.get('title', '') if doc.metadata else '',
                    position=i,
                    relevance_score=doc.relevance_score or 0.0
                )
                sentences.append(sentence)

        return sentences

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitter (handles common cases)
        # Pattern: split on .!? followed by space and capital letter
        pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(pattern, text)

        # Also split on newlines
        result = []
        for sent in sentences:
            result.extend(sent.split('\n'))

        return [s.strip() for s in result if s.strip()]

    def _celf_greedy_select(
        self,
        units: List[Sentence],
        aspects: List[QueryAspect],
        token_budget: int
    ) -> Tuple[List[Sentence], Dict[str, float], List[str]]:
        """
        Cost-Effective Lazy Forward (CELF) greedy selection

        Optimizes: gain / cost ratio with lazy evaluation
        """
        selected: List[Sentence] = []
        remaining_budget = token_budget
        aspect_coverage: Dict[str, float] = {a.aspect_id: 0.0 for a in aspects}
        selection_order: List[str] = []

        # Priority queue: (-gain_per_token, gain, unit, iteration)
        # Use negative for max-heap behavior
        pq: List[Tuple[float, float, int, int]] = []  # (neg_ratio, gain, unit_idx, iter)

        # Initialize priority queue
        for idx, unit in enumerate(units):
            gain = self._compute_marginal_gain(unit, selected, aspects, aspect_coverage)
            ratio = gain / max(unit.tokens, 1)
            heapq.heappush(pq, (-ratio, -gain, idx, 0))

        iteration = 0
        max_iterations = len(units) * 2  # Safety limit

        while remaining_budget > 0 and pq and iteration < max_iterations:
            neg_ratio, neg_gain, unit_idx, computed_iter = heapq.heappop(pq)
            unit = units[unit_idx]

            # Skip if already selected
            if unit in selected:
                continue

            # Lazy evaluation: recompute if stale
            if computed_iter < iteration:
                new_gain = self._compute_marginal_gain(unit, selected, aspects, aspect_coverage)
                new_ratio = new_gain / max(unit.tokens, 1)
                heapq.heappush(pq, (-new_ratio, -new_gain, unit_idx, iteration))
                continue

            gain = -neg_gain

            # Budget check
            if unit.tokens > remaining_budget:
                # Try to find smaller unit that fits
                continue

            # Gain threshold check (stop if marginal gain too low)
            if gain < 0.001 and len(selected) > 0:
                logger.debug(f"Stopping: marginal gain {gain:.4f} below threshold")
                break

            # Select this unit
            selected.append(unit)
            remaining_budget -= unit.tokens
            selection_order.append(unit.sent_id)

            # Update aspect coverage
            for aspect in aspects:
                if unit.embedding is not None and aspect.embedding is not None:
                    sim = self._cosine_sim(unit.embedding, aspect.embedding)
                    # Also check keyword match
                    keyword_bonus = 0.2 if aspect.text.lower() in unit.content.lower() else 0.0
                    total_sim = min(1.0, sim + keyword_bonus)
                    aspect_coverage[aspect.aspect_id] = max(
                        aspect_coverage[aspect.aspect_id],
                        total_sim
                    )

            # Early stopping: all aspects sufficiently covered
            min_coverage = min(aspect_coverage.values()) if aspect_coverage else 0
            if min_coverage >= self.coverage_threshold:
                logger.debug(f"Early stop: coverage threshold {self.coverage_threshold} reached")
                break

            iteration += 1

            logger.debug(
                f"Selected {unit.sent_id}: {unit.tokens} tokens, "
                f"gain={gain:.4f}, remaining={remaining_budget}"
            )

        return selected, aspect_coverage, selection_order

    def _compute_marginal_gain(
        self,
        unit: Sentence,
        selected: List[Sentence],
        aspects: List[QueryAspect],
        current_coverage: Dict[str, float]
    ) -> float:
        """
        Compute marginal gain based on SMI (FLQMI variant)

        gain = coverage_improvement + η * relevance - diversity_penalty
        """
        if unit.embedding is None:
            return 0.0

        # Part 1: Coverage improvement (main term)
        coverage_gain = 0.0
        for aspect in aspects:
            if aspect.embedding is None:
                continue

            sim = self._cosine_sim(unit.embedding, aspect.embedding)

            # Keyword matching bonus
            keyword_bonus = 0.0
            if aspect.text.lower() in unit.content.lower():
                keyword_bonus = 0.25

            total_sim = min(1.0, sim + keyword_bonus)

            # Marginal improvement over current coverage
            improvement = max(0, total_sim - current_coverage.get(aspect.aspect_id, 0))
            coverage_gain += aspect.weight * improvement

        # Part 2: Relevance bonus (η term in FLQMI)
        max_relevance = 0.0
        for aspect in aspects:
            if aspect.embedding is not None:
                sim = self._cosine_sim(unit.embedding, aspect.embedding)
                max_relevance = max(max_relevance, sim)
        relevance_bonus = self.eta * max_relevance

        # Part 3: Document relevance score bonus
        doc_relevance_bonus = unit.relevance_score * 0.3

        # Part 4: Diversity penalty (avoid redundant selections)
        diversity_penalty = 0.0
        if selected:
            for sel in selected:
                if sel.embedding is not None:
                    sim = self._cosine_sim(unit.embedding, sel.embedding)
                    if sim > 0.8:  # High similarity = redundant
                        diversity_penalty += sim * self.diversity_penalty

        # Final gain
        gain = coverage_gain + relevance_bonus + doc_relevance_bonus - diversity_penalty

        return max(0, gain)

    def _compute_smi_objective(
        self,
        selected: List[Sentence],
        aspects: List[QueryAspect],
        aspect_coverage: Dict[str, float]
    ) -> float:
        """Compute final SMI objective value"""
        if not selected or not aspects:
            return 0.0

        # Part 1: Query coverage (how well aspects are covered)
        coverage_score = sum(
            aspect_coverage.get(a.aspect_id, 0) * a.weight
            for a in aspects
        )
        total_weight = sum(a.weight for a in aspects)
        normalized_coverage = coverage_score / total_weight if total_weight > 0 else 0

        # Part 2: Selected relevance (average relevance of selected)
        avg_relevance = 0.0
        for unit in selected:
            max_rel = 0.0
            for aspect in aspects:
                if unit.embedding is not None and aspect.embedding is not None:
                    max_rel = max(max_rel, self._cosine_sim(unit.embedding, aspect.embedding))
            avg_relevance += max_rel
        avg_relevance = avg_relevance / len(selected) if selected else 0

        # FLQMI-style combination
        objective = normalized_coverage + self.eta * avg_relevance

        return objective

    def _reconstruct_documents(
        self,
        sentences: List[Sentence],
        original_docs: List[Document]
    ) -> List[Document]:
        """Reconstruct documents from selected sentences"""

        # Group sentences by document
        doc_sentences: Dict[str, List[Sentence]] = {}
        for sent in sentences:
            if sent.doc_id not in doc_sentences:
                doc_sentences[sent.doc_id] = []
            doc_sentences[sent.doc_id].append(sent)

        # Sort sentences within each document by position
        for doc_id in doc_sentences:
            doc_sentences[doc_id].sort(key=lambda s: s.position)

        # Create compressed documents
        result = []
        doc_map = {d.doc_id: d for d in original_docs}

        for doc_id, sents in doc_sentences.items():
            original = doc_map.get(doc_id)
            if not original:
                continue

            # Combine selected sentences
            compressed_content = " ".join(s.content for s in sents)

            # Create new document with compressed content
            compressed_doc = Document(
                doc_id=f"{doc_id}_compressed",
                content=compressed_content,
                modality=original.modality,
                metadata={
                    **original.metadata,
                    'original_doc_id': doc_id,
                    'compression_ratio': len(compressed_content) / len(original.content),
                    'num_sentences': len(sents)
                } if original.metadata else {
                    'original_doc_id': doc_id,
                    'compression_ratio': len(compressed_content) / max(1, len(original.content)),
                    'num_sentences': len(sents)
                },
                embedding=original.embedding,
                relevance_score=original.relevance_score
            )
            result.append(compressed_doc)

        return result

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity"""
        if a is None or b is None:
            return 0.0

        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(np.dot(a, b) / (norm_a * norm_b))

    def _empty_result(self, token_budget: int) -> TBSCResult:
        """Return empty result"""
        return TBSCResult(
            selected_sentences=[],
            selected_documents=[],
            total_tokens=0,
            budget_used=0.0,
            aspect_coverage={},
            objective_score=0.0,
            selection_order=[],
            stats={}
        )


class TBSCHybridSelector(TBSCSelector):
    """
    Two-stage hybrid selector:
    1. Document-level filtering (fast)
    2. Sentence-level optimization (precise)
    """

    def __init__(self, config: OptimizationConfig):
        super().__init__(config)
        self.doc_filter_ratio = 2.0  # Keep 2x more docs than needed for sentence selection

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        token_budget: int,
        query: Optional[str] = None,
        mode: str = "hybrid"
    ) -> TBSCResult:
        """Hybrid two-stage selection"""

        if mode != "hybrid":
            return super().select(documents, iri, token_budget, query, mode)

        start_time = time.time()
        logger.info(f"TBSC-Hybrid: budget={token_budget}, docs={len(documents)}")

        aspects = self._extract_aspects(iri, query)

        # Stage 1: Document filtering (keep top docs by estimated value)
        estimated_budget_per_doc = token_budget / max(3, len(documents) // 5)
        target_doc_count = int(token_budget / estimated_budget_per_doc * self.doc_filter_ratio)
        target_doc_count = max(5, min(target_doc_count, len(documents)))

        filtered_docs = self._filter_documents(documents, aspects, target_doc_count)
        logger.debug(f"Stage 1: Filtered to {len(filtered_docs)} documents")

        # Stage 2: Sentence-level selection
        result = self._select_sentences(filtered_docs, aspects, token_budget)

        result.stats['time'] = time.time() - start_time
        result.stats['mode'] = 'hybrid'
        result.stats['filtered_docs'] = len(filtered_docs)

        return result

    def _filter_documents(
        self,
        documents: List[Document],
        aspects: List[QueryAspect],
        target_count: int
    ) -> List[Document]:
        """Quick document filtering based on aspect coverage"""

        scored_docs = []
        for doc in documents:
            score = 0.0

            # Relevance score
            if doc.relevance_score:
                score += doc.relevance_score * 0.5

            # Quick keyword matching
            content_lower = doc.content.lower() if doc.content else ""
            for aspect in aspects:
                if aspect.text.lower() in content_lower:
                    score += aspect.weight * 0.3

            # Embedding similarity (if available)
            if doc.embedding is not None:
                max_sim = 0.0
                for aspect in aspects:
                    if aspect.embedding is not None:
                        sim = self._cosine_sim(doc.embedding, aspect.embedding)
                        max_sim = max(max_sim, sim)
                score += max_sim * 0.4

            scored_docs.append((doc, score))

        # Sort by score and take top
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return [doc for doc, _ in scored_docs[:target_count]]


class TBSCEnhancedSelector(TBSCSelector):
    """
    TBSC-ER: Token-Budget Submodular Coverage with Entity-Relevance Hybrid

    Improvements over vanilla TBSC:
    1. Relevance pre-filtering (avoid irrelevant diverse docs)
    2. Hybrid scoring (coverage + relevance + entity overlap)
    3. Query-type constraints (ensure complete information for comparison queries)
    4. Entity anchoring (prioritize docs with query entities)

    Expected improvements:
    - EM: +5-10% especially on comparison queries
    - SP_Recall: +5-8% through better entity coverage
    """

    def __init__(self, config: OptimizationConfig):
        super().__init__(config)

        # TBSC-ER specific parameters
        self.alpha = 0.45   # Coverage weight
        self.beta = 0.35    # Relevance weight
        self.gamma = 0.20   # Entity overlap weight
        self.relevance_filter_ratio = 0.7  # Keep top 70% by relevance
        self.entity_bonus = 0.3  # Bonus for entity matches
        self.comparison_min_docs = 1  # Min docs per comparison target

        logger.info("Initialized TBSC-ER (Enhanced) Selector")

    def select(
        self,
        documents: List[Document],
        iri: IRI,
        token_budget: int,
        query: Optional[str] = None,
        mode: str = "sentence"
    ) -> TBSCResult:
        """
        Enhanced selection with relevance filtering and query-type constraints
        """
        start_time = time.time()

        logger.info(f"TBSC-ER Selection: budget={token_budget}, mode={mode}, docs={len(documents)}")

        # Phase 1: Extract query aspects with entity info
        aspects = self._extract_aspects(iri, query)
        query_entities = set(e.lower() for e in iri.entities) if iri.entities else set()
        query_type = getattr(iri, 'query_type', 'unknown')

        logger.debug(f"Query type: {query_type}, Entities: {query_entities}")

        # Phase 2: Relevance pre-filtering
        filtered_docs = self._relevance_filter(documents, aspects, query_entities)
        logger.debug(f"Relevance filtered: {len(documents)} -> {len(filtered_docs)} docs")

        # Phase 3: Extract comparison targets if applicable
        comparison_targets = None
        if query_type == 'comparison' and query:
            comparison_targets = self._extract_comparison_targets(query, iri)
            logger.debug(f"Comparison targets: {comparison_targets}")

        # Phase 4: Run enhanced selection
        if mode == "sentence":
            result = self._select_sentences_enhanced(
                filtered_docs, aspects, token_budget,
                query_entities, comparison_targets
            )
        else:
            result = self._select_documents_enhanced(
                filtered_docs, aspects, token_budget,
                query_entities, comparison_targets
            )

        result.stats['time'] = time.time() - start_time
        result.stats['mode'] = f"{mode}_er"
        result.stats['query_type'] = query_type
        result.stats['num_aspects'] = len(aspects)
        result.stats['filtered_from'] = len(documents)

        logger.info(
            f"TBSC-ER completed: {result.total_tokens}/{token_budget} tokens, "
            f"coverage={np.mean(list(result.aspect_coverage.values())):.2%}, "
            f"time={result.stats['time']:.2f}s"
        )

        return result

    def _relevance_filter(
        self,
        documents: List[Document],
        aspects: List[QueryAspect],
        query_entities: Set[str]
    ) -> List[Document]:
        """
        Pre-filter documents by relevance to avoid selecting irrelevant diverse docs
        """
        if len(documents) <= 3:
            return documents

        scored_docs = []
        for doc in documents:
            score = 0.0
            content_lower = doc.content.lower() if doc.content else ""

            # 1. Original relevance score (if available)
            if doc.relevance_score:
                score += doc.relevance_score * 0.4

            # 2. Entity match bonus (important!)
            entity_matches = sum(1 for e in query_entities if e in content_lower)
            score += min(entity_matches * 0.15, 0.3)  # Cap at 0.3

            # 3. Keyword matching with aspects
            for aspect in aspects:
                if aspect.text.lower() in content_lower:
                    score += aspect.weight * 0.1

            # 4. Embedding similarity
            if doc.embedding is not None:
                max_sim = 0.0
                for aspect in aspects:
                    if aspect.embedding is not None:
                        sim = self._cosine_sim(doc.embedding, aspect.embedding)
                        max_sim = max(max_sim, sim)
                score += max_sim * 0.3

            scored_docs.append((doc, score))

        # Sort by score
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Keep top portion by relevance
        keep_count = max(3, int(len(documents) * self.relevance_filter_ratio))

        return [doc for doc, _ in scored_docs[:keep_count]]

    def _extract_comparison_targets(
        self,
        query: str,
        iri: IRI
    ) -> Optional[List[str]]:
        """
        Extract comparison targets from query for comparison_query type
        """
        targets = []

        # Pattern 1: "Does X ... and Y ..." or "Do X ... and Y ..."
        patterns = [
            r"(?:Does|Do)\s+(?:the\s+)?['\"]?([A-Z][^'\"]*?)['\"]?\s+(?:article|report).*?\s+and\s+(?:the\s+)?['\"]?([A-Z][^'\"]*?)['\"]?\s+(?:article|report)",
            r"both\s+(?:the\s+)?['\"]?([^'\"]+)['\"]?\s+and\s+(?:the\s+)?['\"]?([^'\"]+)['\"]?",
            r"['\"]([^'\"]+)['\"].*?['\"]([^'\"]+)['\"]",
        ]

        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                groups = match.groups()
                targets = [g.strip() for g in groups if g and len(g.strip()) > 2]
                if len(targets) >= 2:
                    return targets[:2]

        # Fallback: Use entities from IRI that look like sources
        if iri.entities:
            source_keywords = ['news', 'times', 'post', 'verge', 'techcrunch', 'fortune',
                              'polygon', 'sporting', 'bbc', 'cnn', 'independent', 'age']
            potential_targets = []
            for entity in iri.entities:
                entity_lower = entity.lower()
                if any(kw in entity_lower for kw in source_keywords):
                    potential_targets.append(entity)
            if len(potential_targets) >= 2:
                return potential_targets[:2]

        return None

    def _select_sentences_enhanced(
        self,
        documents: List[Document],
        aspects: List[QueryAspect],
        token_budget: int,
        query_entities: Set[str],
        comparison_targets: Optional[List[str]]
    ) -> TBSCResult:
        """Sentence-level selection with hybrid scoring and constraints"""

        # Decompose to sentences
        sentences = self._decompose_to_sentences(documents)
        logger.debug(f"Decomposed into {len(sentences)} sentences")

        if not sentences:
            return self._empty_result(token_budget)

        # Compute entity overlap for each sentence
        for sent in sentences:
            sent_lower = sent.content.lower()
            sent.entity_overlap = sum(1 for e in query_entities if e in sent_lower)

        # Enhanced CELF selection
        selected, aspect_coverage, selection_order = self._celf_greedy_enhanced(
            sentences, aspects, token_budget, query_entities
        )

        # Apply comparison constraint if needed
        if comparison_targets and len(comparison_targets) >= 2:
            remaining_budget = token_budget - sum(s.tokens for s in selected)
            selected = self._apply_comparison_constraint(
                selected, sentences, comparison_targets, remaining_budget
            )

        # Reconstruct documents
        selected_docs = self._reconstruct_documents(selected, documents)

        objective = self._compute_smi_objective(selected, aspects, aspect_coverage)

        return TBSCResult(
            selected_sentences=selected,
            selected_documents=selected_docs,
            total_tokens=sum(s.tokens for s in selected),
            budget_used=sum(s.tokens for s in selected) / token_budget,
            aspect_coverage={a.aspect_id: aspect_coverage.get(a.aspect_id, 0.0) for a in aspects},
            objective_score=objective,
            selection_order=selection_order,
            stats={'num_sentences': len(sentences), 'num_selected': len(selected)}
        )

    def _select_documents_enhanced(
        self,
        documents: List[Document],
        aspects: List[QueryAspect],
        token_budget: int,
        query_entities: Set[str],
        comparison_targets: Optional[List[str]]
    ) -> TBSCResult:
        """Document-level selection with enhanced scoring"""

        # Convert to sentence units
        doc_units = []
        for doc in documents:
            tokens = int(doc.get_token_count())

            if doc.embedding is None:
                doc.embedding = self._encode_text(doc.content[:1000])

            content_lower = doc.content.lower() if doc.content else ""
            entity_overlap = sum(1 for e in query_entities if e in content_lower)

            unit = Sentence(
                sent_id=doc.doc_id,
                content=doc.content,
                tokens=tokens,
                embedding=doc.embedding,
                doc_id=doc.doc_id,
                doc_title=doc.metadata.get('title', '') if doc.metadata else '',
                position=0,
                relevance_score=doc.relevance_score or 0.0
            )
            unit.entity_overlap = entity_overlap
            doc_units.append(unit)

        # Enhanced CELF selection
        selected, aspect_coverage, selection_order = self._celf_greedy_enhanced(
            doc_units, aspects, token_budget, query_entities
        )

        # Apply comparison constraint
        if comparison_targets and len(comparison_targets) >= 2:
            remaining_budget = token_budget - sum(s.tokens for s in selected)
            selected = self._apply_comparison_constraint(
                selected, doc_units, comparison_targets, remaining_budget
            )

        # Map back to documents
        selected_doc_ids = {s.doc_id for s in selected}
        selected_docs = [d for d in documents if d.doc_id in selected_doc_ids]

        objective = self._compute_smi_objective(selected, aspects, aspect_coverage)

        return TBSCResult(
            selected_sentences=selected,
            selected_documents=selected_docs,
            total_tokens=sum(s.tokens for s in selected),
            budget_used=sum(s.tokens for s in selected) / token_budget,
            aspect_coverage={a.aspect_id: aspect_coverage.get(a.aspect_id, 0.0) for a in aspects},
            objective_score=objective,
            selection_order=selection_order,
            stats={'num_documents': len(documents), 'num_selected': len(selected)}
        )

    def _celf_greedy_enhanced(
        self,
        units: List[Sentence],
        aspects: List[QueryAspect],
        token_budget: int,
        query_entities: Set[str]
    ) -> Tuple[List[Sentence], Dict[str, float], List[str]]:
        """
        Enhanced CELF with hybrid scoring

        score = (α·coverage + β·relevance + γ·entity) / tokens
        """
        selected: List[Sentence] = []
        remaining_budget = token_budget
        aspect_coverage: Dict[str, float] = {a.aspect_id: 0.0 for a in aspects}
        selection_order: List[str] = []

        # Normalize weights for hybrid scoring
        max_entity_overlap = max((getattr(u, 'entity_overlap', 0) for u in units), default=1)
        max_entity_overlap = max(max_entity_overlap, 1)

        # Priority queue
        pq: List[Tuple[float, float, int, int]] = []

        # Initialize with hybrid scores
        for idx, unit in enumerate(units):
            gain = self._compute_hybrid_gain(
                unit, selected, aspects, aspect_coverage,
                query_entities, max_entity_overlap
            )
            ratio = gain / max(unit.tokens, 1)
            heapq.heappush(pq, (-ratio, -gain, idx, 0))

        iteration = 0
        max_iterations = len(units) * 2

        while remaining_budget > 0 and pq and iteration < max_iterations:
            neg_ratio, neg_gain, unit_idx, computed_iter = heapq.heappop(pq)
            unit = units[unit_idx]

            if unit in selected:
                continue

            # Lazy evaluation
            if computed_iter < iteration:
                new_gain = self._compute_hybrid_gain(
                    unit, selected, aspects, aspect_coverage,
                    query_entities, max_entity_overlap
                )
                new_ratio = new_gain / max(unit.tokens, 1)
                heapq.heappush(pq, (-new_ratio, -new_gain, unit_idx, iteration))
                continue

            gain = -neg_gain

            if unit.tokens > remaining_budget:
                continue

            if gain < 0.001 and len(selected) > 0:
                break

            # Select
            selected.append(unit)
            remaining_budget -= unit.tokens
            selection_order.append(unit.sent_id)

            # Update coverage
            for aspect in aspects:
                if unit.embedding is not None and aspect.embedding is not None:
                    sim = self._cosine_sim(unit.embedding, aspect.embedding)
                    keyword_bonus = 0.2 if aspect.text.lower() in unit.content.lower() else 0.0
                    total_sim = min(1.0, sim + keyword_bonus)
                    aspect_coverage[aspect.aspect_id] = max(
                        aspect_coverage[aspect.aspect_id],
                        total_sim
                    )

            # Early stop
            min_coverage = min(aspect_coverage.values()) if aspect_coverage else 0
            if min_coverage >= self.coverage_threshold:
                break

            iteration += 1

            logger.debug(
                f"Selected {unit.sent_id}: {unit.tokens} tokens, "
                f"gain={gain:.4f}, remaining={remaining_budget}"
            )

        return selected, aspect_coverage, selection_order

    def _compute_hybrid_gain(
        self,
        unit: Sentence,
        selected: List[Sentence],
        aspects: List[QueryAspect],
        current_coverage: Dict[str, float],
        query_entities: Set[str],
        max_entity_overlap: int
    ) -> float:
        """
        Compute hybrid gain: α·coverage + β·relevance + γ·entity
        """
        if unit.embedding is None:
            return 0.0

        # Part 1: Coverage gain (α term) - same as original
        coverage_gain = 0.0
        for aspect in aspects:
            if aspect.embedding is None:
                continue

            sim = self._cosine_sim(unit.embedding, aspect.embedding)
            keyword_bonus = 0.25 if aspect.text.lower() in unit.content.lower() else 0.0
            total_sim = min(1.0, sim + keyword_bonus)
            improvement = max(0, total_sim - current_coverage.get(aspect.aspect_id, 0))
            coverage_gain += aspect.weight * improvement

        # Normalize coverage gain
        max_coverage = sum(a.weight for a in aspects)
        norm_coverage = coverage_gain / max_coverage if max_coverage > 0 else 0

        # Part 2: Relevance score (β term)
        # Use both embedding similarity and document relevance score
        max_relevance = 0.0
        for aspect in aspects:
            if aspect.embedding is not None:
                sim = self._cosine_sim(unit.embedding, aspect.embedding)
                max_relevance = max(max_relevance, sim)

        # Include document's original relevance score
        doc_relevance = unit.relevance_score if unit.relevance_score else 0.0
        norm_relevance = (max_relevance * 0.7 + doc_relevance * 0.3)

        # Part 3: Entity overlap score (γ term)
        entity_overlap = getattr(unit, 'entity_overlap', 0)
        norm_entity = entity_overlap / max_entity_overlap if max_entity_overlap > 0 else 0

        # Part 4: Diversity penalty (same as original)
        diversity_penalty = 0.0
        if selected:
            for sel in selected:
                if sel.embedding is not None:
                    sim = self._cosine_sim(unit.embedding, sel.embedding)
                    if sim > 0.8:
                        diversity_penalty += sim * self.diversity_penalty

        # Hybrid gain with weights
        hybrid_gain = (
            self.alpha * norm_coverage +
            self.beta * norm_relevance +
            self.gamma * norm_entity
        ) - diversity_penalty

        return max(0, hybrid_gain)

    def _apply_comparison_constraint(
        self,
        selected: List[Sentence],
        all_units: List[Sentence],
        targets: List[str],
        remaining_budget: int
    ) -> List[Sentence]:
        """
        Ensure each comparison target has at least one document

        This is critical for comparison_query: without both targets,
        the model cannot make a proper comparison → EM=0
        """
        if not targets or len(targets) < 2:
            return selected

        selected_ids = {s.sent_id for s in selected}

        for target in targets:
            target_lower = target.lower()

            # Check if target is already covered
            has_coverage = any(
                target_lower in s.content.lower() or target_lower in s.doc_title.lower()
                for s in selected
            )

            if not has_coverage:
                # Find best unit about this target that fits budget
                best_unit = None
                best_score = -1

                for unit in all_units:
                    if unit.sent_id in selected_ids:
                        continue
                    if unit.tokens > remaining_budget:
                        continue

                    # Check if unit mentions target
                    content_lower = unit.content.lower()
                    title_lower = unit.doc_title.lower()

                    if target_lower in content_lower or target_lower in title_lower:
                        # Score by relevance
                        score = unit.relevance_score if unit.relevance_score else 0.0
                        score += getattr(unit, 'entity_overlap', 0) * 0.1

                        if score > best_score:
                            best_score = score
                            best_unit = unit

                if best_unit:
                    selected.append(best_unit)
                    selected_ids.add(best_unit.sent_id)
                    remaining_budget -= best_unit.tokens
                    logger.debug(f"Comparison constraint: added doc for target '{target}'")

        return selected


# Convenience function for easy integration
def run_tbsc(
    documents: List[Document],
    iri: IRI,
    token_budget: int,
    config: OptimizationConfig,
    query: Optional[str] = None,
    mode: str = "sentence"
) -> List[Document]:
    """
    Run TBSC selection and return selected documents

    Args:
        documents: Candidate documents
        iri: Information Requirement Intent
        token_budget: Maximum tokens
        config: Optimization config (should have encoder)
        query: Original query (optional)
        mode: "sentence", "document", or "hybrid"

    Returns:
        List of selected/compressed documents
    """
    if mode == "hybrid":
        selector = TBSCHybridSelector(config)
    else:
        selector = TBSCSelector(config)

    result = selector.select(
        documents=documents,
        iri=iri,
        token_budget=token_budget,
        query=query,
        mode=mode
    )

    return result.selected_documents


def run_tbsc_er(
    documents: List[Document],
    iri: IRI,
    token_budget: int,
    config: OptimizationConfig,
    query: Optional[str] = None,
    mode: str = "sentence"
) -> List[Document]:
    """
    Run TBSC-ER (Enhanced with Entity-Relevance) selection

    Key improvements over vanilla TBSC:
    1. Relevance pre-filtering
    2. Hybrid scoring (coverage + relevance + entity)
    3. Query-type constraints (comparison queries)
    4. Entity anchoring

    Args:
        documents: Candidate documents
        iri: Information Requirement Intent
        token_budget: Maximum tokens
        config: Optimization config (should have encoder)
        query: Original query (optional)
        mode: "sentence" or "document"

    Returns:
        List of selected/compressed documents
    """
    selector = TBSCEnhancedSelector(config)

    result = selector.select(
        documents=documents,
        iri=iri,
        token_budget=token_budget,
        query=query,
        mode=mode
    )

    return result.selected_documents
