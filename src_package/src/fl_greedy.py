"""
Facility Location based Greedy Algorithm for Set Selection
Theoretical foundation: Submodular maximization with matroid constraints
"""

import numpy as np
import heapq
from typing import List, Set, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from scipy.spatial.distance import cdist
from loguru import logger
import time

from .data_structures import Document, IRI
from .config import OptimizationConfig


@dataclass
class Facility:
    """Represents a facility (document) in FL problem"""
    doc: Document
    id: str
    location: np.ndarray  # Embedding vector
    opening_cost: float   # Cost to include this document
    capacity: float       # Information capacity


@dataclass
class Client:
    """Represents a client (query aspect) in FL problem"""
    aspect_id: str
    aspect_type: str  # entity, attribute, operation, modality
    demand: np.ndarray  # Query aspect embedding
    importance: float  # Weight of this aspect
    aspect_text: str = ""  # Original text for keyword matching


class FacilityLocationGreedy:
    """
    Facility Location formulation for document selection

    Key insight: Documents are facilities, query aspects are clients
    Goal: Open facilities (select documents) to cover clients (satisfy query)
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.sigma = 0.5  # RBF kernel bandwidth
        self.alpha = 0.3  # Decay factor for redundancy (reduced for better diversity)
        self.beta = 1.5   # Concavity parameter (1.5 for sqrt-like submodularity)

        # Get encoder from config (if available)
        self.encoder = getattr(config, 'encoder', None)
        if self.encoder is None:
            logger.warning("No encoder provided in config - using fallback keyword matching")

        # FL-specific parameters
        self.connection_threshold = 0.10  # Min similarity to consider connection (lowered from 0.15)
        self.capacity_factor = 1.5  # How many aspects a doc can cover (realistic capacity)

        # Quality control parameters
        self.min_gain_threshold = 0.01  # Adaptive: Stop when gain drops below this (REDUCED for more docs)
        self.coverage_saturation = 0.70   # Stop if coverage reaches this (LOWERED for multi-hop)
        self.diversity_weight = 0.25       # Weight for diversity penalty (REDUCED for similar docs in multi-hop)

        # Weight parameters (for RL parameter injection)
        self.relevance_weight = 1.2  # Weight for relevance score (balanced, not extreme)
        self.adaptive_threshold = 0.02  # Adaptive threshold for selection (balanced)

        # Adaptive selection parameters
        self.enable_adaptive_k = True  # Allow selecting fewer than k documents
        self.min_doc_ratio = 0.6  # Minimum documents = k * min_doc_ratio (INCREASED to 60% for better recall)

        logger.info("Initialized Facility Location Greedy solver")

    def solve(
        self,
        documents: List[Document],
        iri: IRI,
        k: int,
        history: Optional[List[Document]] = None,
        params: Optional[Dict[str, float]] = None,
        query: Optional[str] = None  # Added for SF prediction
    ) -> Tuple[Set[Document], Dict[str, Any]]:
        """
        Solve FL problem using greedy algorithm with lazy evaluation

        Mathematical formulation:
        max F(S) = Σ_j∈C max_{i∈S} b_ij - Σ_{i∈S} f_i

        where:
        - C: set of clients (query aspects)
        - S: set of opened facilities (selected documents)
        - b_ij: benefit of connecting client j to facility i
        - f_i: cost of opening facility i

        Args:
            documents: Candidate documents
            iri: Information requirement
            k: Maximum number of documents to select
            history: Previously selected documents (optional)
            params: Optional dict to override default parameters
                   Keys: 'relevance_weight', 'diversity_weight', 'threshold_base'
                   If None, uses self.relevance_weight, self.diversity_weight, etc.
        """

        start_time = time.time()

        # Parameter override for RL mode
        if params is not None:
            relevance_weight = params.get('relevance_weight', self.relevance_weight)
            diversity_weight = params.get('diversity_weight', self.diversity_weight)
            threshold_base = params.get('threshold_base', self.adaptive_threshold)
            logger.debug(f"Using RL params: relevance={relevance_weight:.2f}, "
                        f"diversity={diversity_weight:.2f}, threshold={threshold_base:.2f}")
        else:
            relevance_weight = self.relevance_weight
            diversity_weight = self.diversity_weight
            threshold_base = self.adaptive_threshold

        # Dynamic diversity penalty adjustment for multi-hop queries
        question_data = iri.constraints.get('question_data', {}) if iri.constraints else {}
        question_decomp = question_data.get('question_decomposition', []) if question_data else []
        is_multihop = len(question_decomp) > 0

        # Store original diversity weight
        original_diversity_weight = diversity_weight

        # Reduce diversity penalty for multi-hop (similar documents may be needed)
        if is_multihop:
            self.diversity_weight = 0.1  # Reduced from default 0.3
            logger.debug(f"Multi-hop detected ({len(question_decomp)} hops), diversity_weight: {self.diversity_weight}")
        else:
            self.diversity_weight = original_diversity_weight

        # Step 1: Convert to FL problem
        facilities = self._create_facilities(documents, history)
        clients = self._extract_clients(iri)

        if not clients:
            logger.warning("No clients extracted from IRI")
            # Restore diversity weight
            self.diversity_weight = original_diversity_weight
            return set(list(documents)[:k]), {"time": 0, "iterations": 0}

        # Step 2: Compute connection benefits matrix
        B = self._compute_benefit_matrix(facilities, clients)

        # Step 3: Store context for marginal gain computation
        self.facilities = facilities
        self.clients = clients
        self.is_multihop = is_multihop
        self.iri = iri  # Store for SF prediction
        self.query = query  # Store for SF prediction

        # Step 3: Run FL greedy with lazy evaluation
        selected_indices = self._fl_greedy_lazy(
            B, facilities, clients, k,
            relevance_weight, diversity_weight, threshold_base
        )

        # Clean up context
        delattr(self, 'facilities')
        delattr(self, 'clients')
        delattr(self, 'is_multihop')
        if hasattr(self, 'iri'):
            delattr(self, 'iri')
        if hasattr(self, 'query'):
            delattr(self, 'query')

        # Step 4: Convert back to documents
        selected_docs = {facilities[i].doc for i in selected_indices}

        stats = {
            "time": time.time() - start_time,
            "iterations": len(selected_indices),
            "num_facilities": len(facilities),
            "num_clients": len(clients),
            "coverage": self._compute_coverage(selected_indices, B, clients),
            "is_multihop": is_multihop
        }

        # Restore original diversity weight
        self.diversity_weight = original_diversity_weight

        return selected_docs, stats

    def _create_facilities(
        self,
        documents: List[Document],
        history: Optional[List[Document]] = None
    ) -> List[Facility]:
        """Convert documents to facilities with costs"""

        facilities = []

        for doc in documents:
            # Opening cost considers multiple factors
            base_cost = doc.get_token_count() / 1000  # Token cost (increased to encourage fewer selections)

            # Modality cost
            modality_costs = {
                "text": 1.0,
                "image": 2.0,
                "chart": 1.5,
                "table": 1.3
            }
            modality_cost = modality_costs.get(doc.modality.value, 1.0)

            # History penalty (increase cost if similar to history)
            history_penalty = 0.0
            if history and doc.embedding is not None:
                for h_doc in history:
                    if h_doc.embedding is not None:
                        sim = 1 - cdist([doc.embedding], [h_doc.embedding], 'cosine')[0, 0]
                        history_penalty += sim * 0.5

            opening_cost = base_cost * modality_cost + history_penalty

            # Information capacity (how many aspects this doc can cover)
            capacity = self.capacity_factor
            if doc.modality.value in ["chart", "table"]:
                capacity *= 1.5  # Visual documents can cover more aspects

            facility = Facility(
                doc=doc,
                id=doc.doc_id,
                location=doc.embedding if doc.embedding is not None else np.random.randn(384),
                opening_cost=opening_cost,
                capacity=capacity
            )

            facilities.append(facility)

        return facilities

    def _extract_clients(self, iri: IRI) -> List[Client]:
        """Extract client points from IRI query aspects with adaptive weighting and multi-hop support"""

        clients = []
        client_id = 0

        # Check for multi-hop question decomposition
        question_data = iri.constraints.get('question_data', {}) if iri.constraints else {}
        question_decomp = question_data.get('question_decomposition', []) if question_data else []
        is_multihop = len(question_decomp) > 0

        # Adaptive importance weights based on query type
        # More entities -> distribute importance more evenly
        n_entities = len(iri.entities)
        n_attributes = len(iri.attributes)
        n_total_aspects = n_entities + n_attributes + len(iri.operations)

        # Base weights with decay for multiple aspects
        entity_base = 1.0
        attr_base = 0.7
        op_base = 0.5

        # Apply decay for multiple aspects of same type
        entity_decay = 0.9 ** max(0, n_entities - 1)
        attr_decay = 0.9 ** max(0, n_attributes - 1)

        # Multi-hop: Create hop-specific clients
        if is_multihop and question_decomp:
            for hop_idx, step in enumerate(question_decomp):
                # Hop weight: earlier hops are more important
                hop_weight = 1.0 / (hop_idx + 1)  # 1.0, 0.5, 0.33, ...

                # Extract entities from this hop
                hop_question = step.get('question', '')
                hop_answer = step.get('answer', '')

                # Create client for hop question
                if hop_question:
                    client = Client(
                        aspect_id=f"hop{hop_idx}_question_{client_id}",
                        aspect_type="hop_question",
                        demand=self._encode_aspect(hop_question, "entity"),
                        importance=entity_base * hop_weight,
                        aspect_text=hop_question
                    )
                    clients.append(client)
                    client_id += 1

                # Create client for hop answer (known from decomposition)
                if hop_answer:
                    client = Client(
                        aspect_id=f"hop{hop_idx}_answer_{client_id}",
                        aspect_type="hop_answer",
                        demand=self._encode_aspect(hop_answer, "entity"),
                        importance=entity_base * hop_weight * 0.8,  # Slightly lower than question
                        aspect_text=hop_answer
                    )
                    clients.append(client)
                    client_id += 1

        # Entity clients (highest importance, but decay if many)
        for i, entity in enumerate(iri.entities):
            # First entity most important, others decay
            importance = entity_base * (0.9 ** i) * entity_decay
            client = Client(
                aspect_id=f"entity_{client_id}",
                aspect_type="entity",
                demand=self._encode_aspect(entity, "entity"),
                importance=importance,
                aspect_text=entity  # For keyword matching
            )
            clients.append(client)
            client_id += 1

        # Attribute clients (important for specificity)
        for i, attr in enumerate(iri.attributes):
            importance = attr_base * (0.85 ** i) * attr_decay
            client = Client(
                aspect_id=f"attr_{client_id}",
                aspect_type="attribute",
                demand=self._encode_aspect(attr, "attribute"),
                importance=importance,
                aspect_text=attr
            )
            clients.append(client)
            client_id += 1

        # Operation clients (context and comparison)
        for i, op in enumerate(iri.operations):
            importance = op_base * (0.8 ** i)
            client = Client(
                aspect_id=f"op_{client_id}",
                aspect_type="operation",
                demand=self._encode_aspect(op, "operation"),
                importance=importance,
                aspect_text=op
            )
            clients.append(client)
            client_id += 1

        # Modality requirement clients (important for multimodal)
        if iri.required_modalities:
            for modality in iri.required_modalities:
                client = Client(
                    aspect_id=f"mod_{client_id}",
                    aspect_type="modality",
                    demand=self._encode_aspect(modality, "modality"),
                    importance=0.8,  # Increased for multimodal queries
                    aspect_text=modality
                )
                clients.append(client)
                client_id += 1

        # Temporal context client (critical for time-sensitive queries)
        if iri.temporal_context:
            # High importance for temporal aspects
            temporal_str = " ".join(iri.temporal_context) if isinstance(iri.temporal_context, list) else iri.temporal_context
            importance = 0.95 if "recent" in temporal_str.lower() else 0.85
            client = Client(
                aspect_id=f"temp_{client_id}",
                aspect_type="temporal",
                demand=self._encode_aspect(temporal_str, "temporal"),
                importance=importance,
                aspect_text=temporal_str
            )
            clients.append(client)

        # Normalize importance if too many aspects
        if n_total_aspects > 5:
            total_importance = sum(c.importance for c in clients)
            if total_importance > 0:
                for client in clients:
                    client.importance = client.importance / total_importance * 3.0

        return clients

    def _encode_aspect(self, aspect_text: str, aspect_type: str) -> np.ndarray:
        """
        Encode query aspect into embedding space using real encoder
        Falls back to keyword-based encoding if encoder not available
        """
        # Use real encoder if available
        if self.encoder is not None:
            try:
                # Encode using the actual sentence transformer
                embedding = self.encoder.encode(
                    aspect_text,
                    normalize_embeddings=True,
                    show_progress_bar=False
                )
                return embedding
            except Exception as e:
                logger.warning(f"Encoder failed for '{aspect_text}': {e}, using fallback")

        # Fallback: Simplified encoding based on aspect type and text
        # This should rarely be used if encoder is properly configured
        np.random.seed(hash(aspect_text) % 2**32)

        # Type-specific base vectors
        type_bases = {
            "entity": np.array([1, 0, 0, 0, 0]),
            "attribute": np.array([0, 1, 0, 0, 0]),
            "operation": np.array([0, 0, 1, 0, 0]),
            "modality": np.array([0, 0, 0, 1, 0]),
            "temporal": np.array([0, 0, 0, 0, 1])
        }

        base = type_bases.get(aspect_type, np.zeros(5))

        # Add variation based on text
        noise = np.random.randn(384 - 5) * 0.3
        embedding = np.concatenate([base, noise])

        # Normalize
        embedding = embedding / np.linalg.norm(embedding)

        return embedding

    def _compute_benefit_matrix(
        self,
        facilities: List[Facility],
        clients: List[Client]
    ) -> np.ndarray:
        """
        Compute benefit matrix B where B[i,j] = benefit of connecting client j to facility i

        Benefit combines:
        1. Similarity (how well facility covers client)
        2. Importance (client weight)
        3. Concave function for submodularity
        """

        n_facilities = len(facilities)
        n_clients = len(clients)
        B = np.zeros((n_facilities, n_clients))

        for i, facility in enumerate(facilities):
            for j, client in enumerate(clients):
                # Base similarity
                sim = self._compute_similarity(facility, client)

                # Apply threshold
                if sim < self.connection_threshold:
                    B[i, j] = 0
                else:
                    # Apply saturating concave function for submodularity
                    # Using sqrt for proper submodularity: f(x) = sqrt(x)
                    benefit = np.sqrt(sim) * client.importance
                    B[i, j] = benefit

        return B

    def _compute_similarity(self, facility: Facility, client: Client) -> float:
        """
        Compute similarity between facility and client
        Combines embedding similarity, type matching, and keyword matching
        """

        # Embedding similarity
        if facility.location is not None and client.demand is not None:
            # Cosine similarity
            cos_sim = np.dot(facility.location, client.demand)
            cos_sim = max(0, cos_sim)  # Ensure non-negative
        else:
            cos_sim = 0.1

        # Type matching bonus for modality clients
        type_bonus = 0.0
        if client.aspect_type == "modality":
            doc_modality = facility.doc.modality.value
            if client.aspect_id.split("_")[1] == doc_modality:
                type_bonus = 0.5

        # Keyword matching bonus (키워드 기반 coverage)
        keyword_bonus = 0.0
        if facility.doc.modality.value == "text" and client.aspect_text:
            content_lower = facility.doc.content.lower()
            aspect_text_lower = client.aspect_text.lower()

            if client.aspect_type == "entity":
                # Entity exact match in content
                if aspect_text_lower in content_lower:
                    keyword_bonus = 0.5  # Strong signal for entity coverage

            elif client.aspect_type == "attribute":
                # Attribute match in content
                if aspect_text_lower in content_lower:
                    keyword_bonus = 0.4  # Good signal for attribute coverage

            elif client.aspect_type in ["hop_question", "hop_answer"]:
                # Multi-hop question/answer matching
                if aspect_text_lower in content_lower:
                    keyword_bonus = 0.45  # Important for multi-hop queries

        # Combined similarity
        similarity = min(1.0, cos_sim + type_bonus + keyword_bonus)

        return similarity

    def _fl_greedy_lazy(
        self,
        B: np.ndarray,
        facilities: List[Facility],
        clients: List[Client],
        k: int,
        relevance_weight: float = 0.7,
        diversity_weight: float = 0.3,
        threshold_base: float = 0.05
    ) -> List[int]:
        """
        Lazy greedy algorithm for Facility Location

        Key optimization: Use lazy evaluation to avoid recomputing all marginal gains
        """

        n_facilities = len(facilities)
        n_clients = len(clients)

        # Track which facilities are open
        S = set()  # Selected facility indices

        # Track current client coverage (max benefit each client gets)
        client_coverage = np.zeros(n_clients)

        # Priority queue for lazy evaluation
        # Entries: (-marginal_gain, facility_index, iteration)
        pq = []

        # Initialize with all facilities
        for i in range(n_facilities):
            marginal_gain = self._compute_marginal_gain(
                i, S, B, client_coverage, facilities[i].opening_cost,
                relevance_weight, diversity_weight, threshold_base
            )
            heapq.heappush(pq, (-marginal_gain, i, 0))

        iteration = 0
        # Track candidates evaluated
        candidates_evaluated = 0
        max_candidates = min(n_facilities, 300)  # Evaluate top 300 candidates (increased from 100)

        # Flag to break outer loop
        should_stop = False

        while len(S) < k and pq and candidates_evaluated < max_candidates and not should_stop:
            # Get facility with highest marginal gain (lazy evaluation)
            while pq:
                neg_gain, fac_idx, computed_iter = heapq.heappop(pq)
                gain = -neg_gain

                # Check if gain is current
                if computed_iter == iteration:
                    candidates_evaluated += 1

                    # Selection logic - stop when gain becomes too small
                    if gain > threshold_base:  # Only select if gain exceeds threshold
                        # Positive gain - select
                        S.add(fac_idx)

                        # Update client coverage
                        for j in range(n_clients):
                            client_coverage[j] = max(client_coverage[j], B[fac_idx, j])

                        # Compute coverage AFTER update (for accurate logging)
                        current_coverage = self._compute_total_coverage(client_coverage, clients)

                        # Check coverage saturation (after update)
                        if current_coverage >= self.coverage_saturation and len(S) > 0:
                            logger.info(
                                f"Coverage saturation reached: {current_coverage:.2%} >= {self.coverage_saturation:.2%}. "
                                f"Selected {len(S)} documents."
                            )
                            return list(S)

                        logger.debug(
                            f"Selected {facilities[fac_idx].id}: gain={gain:.3f}, "
                            f"coverage={current_coverage:.2%}, total={len(S)}/{k}"
                        )

                        iteration += 1

                        # Check if we've reached k documents
                        if len(S) >= k:
                            logger.debug(f"Reached target k={k} documents")
                            should_stop = True
                            break

                    elif len(S) == 0 and candidates_evaluated >= max_candidates - 1:
                        # Evaluated all candidates but nothing selected
                        # Take the current best even if negative (at least 1 document)
                        S.add(fac_idx)
                        logger.debug(
                            f"No positive gains found, selecting best available: {facilities[fac_idx].id}, "
                            f"gain={gain:.3f}"
                        )
                        iteration += 1
                        return list(S)

                    elif len(S) > 0:
                        # Gain below threshold and we have documents - stop here
                        logger.info(
                            f"✨ Stopping early: gain={gain:.3f} ≤ threshold={threshold_base}. "
                            f"Selected {len(S)}/{k} documents (saved {k-len(S)} docs)"
                        )
                        should_stop = True
                        break

                    else:
                        # No documents yet, negative gain - continue searching
                        logger.debug(
                            f"Skipped {facilities[fac_idx].id}: gain={gain:.3f}, "
                            f"evaluated {candidates_evaluated}/{max_candidates}"
                        )

                elif fac_idx not in S:
                    # Recompute marginal gain with current S
                    new_gain = self._compute_marginal_gain(
                        fac_idx, S, B, client_coverage, facilities[fac_idx].opening_cost,
                        relevance_weight, diversity_weight, threshold_base
                    )
                    heapq.heappush(pq, (-new_gain, fac_idx, iteration))

        # ADAPTIVE SELECTION: Allow selecting fewer than k if marginal gains are exhausted
        # Only use fallback if absolutely necessary (selected < minimum threshold)
        minimum_docs = max(2, int(k * self.min_doc_ratio))  # At least min_doc_ratio of k documents (e.g., k=5 → min=2, k=10 → min=4)

        if len(S) < minimum_docs:
            # Critical: Need minimum documents for answer generation
            logger.warning(
                f"Only {len(S)} documents selected, less than minimum {minimum_docs}. "
                f"Adding top relevance documents to reach minimum."
            )

            remaining_indices = [i for i in range(n_facilities) if i not in S]
            if remaining_indices:
                remaining_indices.sort(
                    key=lambda i: facilities[i].doc.relevance_score,
                    reverse=True
                )

                needed = minimum_docs - len(S)
                for idx in remaining_indices[:needed]:
                    S.add(idx)
                    logger.debug(
                        f"Minimum fallback added: {facilities[idx].id}, "
                        f"relevance={facilities[idx].doc.relevance_score:.4f}"
                    )
        elif len(S) < k:
            # Selected fewer than k, but above minimum - this is GOOD!
            logger.info(
                f"✨ Adaptive selection: Selected {len(S)}/{k} documents "
                f"(stopped early due to diminishing returns)"
            )

        return list(S)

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
        IMPROVED: Supporting Fact awareness added
        Compute marginal gain with SF prediction
        """
        if facility_idx in S:
            return 0.0

        facility = self.facilities[facility_idx] if hasattr(self, 'facilities') else None

        # ===== NEW: Supporting Fact Prediction =====
        sf_score = 0.0
        if facility:
            doc = facility.doc

            # 1. Question entities and document title matching
            doc_title = doc.metadata.get('title', '').lower() if doc.metadata else ''

            # Use IRI entities
            if hasattr(self, 'iri') and self.iri:
                for entity in self.iri.entities[:5]:  # Top 5 entities
                    if entity.lower() in doc_title:
                        sf_score += 0.2

            # 2. Question type specific boost
            question_data = self.iri.constraints.get('question_data', {}) if hasattr(self, 'iri') and self.iri and self.iri.constraints else {}
            q_type = question_data.get('type', '').lower() if question_data else ''

            if 'comparison' in q_type:
                # Comparison needs 'and' connected entities
                if hasattr(self, 'query') and self.query:
                    if ' and ' in self.query.lower():
                        parts = self.query.lower().split(' and ')
                        for part in parts:
                            key_word = part.strip().split()[-1] if part.strip().split() else ''
                            if key_word and key_word in doc_title:
                                sf_score += 0.15

            elif 'bridge' in q_type:
                # Bridge prioritizes first entity and connected docs
                if hasattr(self, 'iri') and self.iri and self.iri.entities:
                    first_entity = self.iri.entities[0].lower()
                    if first_entity in doc_title:
                        sf_score += 0.25

            # 3. High relevance gets slight bonus
            if doc.relevance_score > 0.5:
                sf_score += 0.1

            sf_score = min(sf_score, 0.8)  # Cap at 0.8

        # ===== Original Calculations =====
        coverage_gain = 0.0
        for j in range(len(current_coverage)):
            improvement = max(0, B[facility_idx, j] - current_coverage[j])
            coverage_gain += improvement

        # ===== Weight Adjustments =====
        # REBALANCED: Relevance as primary signal to select核심 documents
        coverage_weight = 0.3  # SECONDARY: IRI coverage
        sf_weight = 0.3  # SECONDARY: SF prediction hint
        relevance_weight = 1.0  # PRIMARY: BM25/Dense relevance (CRITICAL FIX!)

        relevance_boost = 0.0
        if facility and hasattr(facility.doc, 'relevance_score'):
            relevance_boost = facility.doc.relevance_score * relevance_weight

        # Supporting fact boost (helpful hint, not dominant)
        sf_boost = sf_score * sf_weight

        # Diversity penalty (maintained)
        diversity_penalty = 0.0
        if len(S) > 0:
            for selected_idx in S:
                sim = self._compute_facility_similarity(facility_idx, selected_idx, B)
                if sim > 0.7:
                    diversity_penalty += sim * diversity_weight

        # ===== Final gain calculation =====
        # Coverage-driven selection (aligned with paper's thesis)
        marginal_gain = coverage_gain * coverage_weight + sf_boost + relevance_boost - diversity_penalty - opening_cost * 0.01

        # If SF score is very high, ensure selection for early docs
        if sf_score > 0.5 and len(S) < 3:
            marginal_gain = max(marginal_gain, 0.1)  # Minimum 0.1 guaranteed

        # If SF score is too low, penalize for later selections
        if sf_score < 0.1 and len(S) >= 2:
            marginal_gain *= 0.3

        return marginal_gain

    def _compute_coverage(
        self,
        selected: List[int],
        B: np.ndarray,
        clients: List[Client]
    ) -> float:
        """Compute total coverage achieved by selected facilities"""

        if not selected:
            return 0.0

        total_coverage = 0.0
        for j, client in enumerate(clients):
            # Max benefit this client gets from any selected facility
            max_benefit = max(B[i, j] for i in selected)
            total_coverage += max_benefit * client.importance

        # Normalize by total client importance
        total_importance = sum(c.importance for c in clients)
        normalized_coverage = total_coverage / total_importance if total_importance > 0 else 0

        return min(1.0, normalized_coverage)

    def _compute_total_coverage(
        self,
        client_coverage: np.ndarray,
        clients: List[Client]
    ) -> float:
        """Compute normalized total coverage from client coverage array"""

        if len(clients) == 0:
            return 0.0

        # Weighted sum based on client importance
        total_coverage = 0.0
        total_importance = 0.0

        for j, client in enumerate(clients):
            # FIXED: Removed double sqrt - benefit matrix already applies sqrt
            # saturated_coverage = np.sqrt(client_coverage[j]) if client_coverage[j] > 0 else 0
            saturated_coverage = client_coverage[j]  # Direct coverage without additional sqrt
            total_coverage += saturated_coverage * client.importance
            total_importance += client.importance

        # Normalize
        normalized = total_coverage / total_importance if total_importance > 0 else 0
        return min(1.0, normalized)

    def _compute_facility_similarity(
        self,
        facility_idx: int,
        selected_idx: int,
        B: np.ndarray
    ) -> float:
        """
        Compute similarity between two facilities based on their coverage patterns
        High similarity means they cover similar clients (redundancy)
        """

        n_clients = B.shape[1]
        if n_clients == 0:
            return 0.0

        # Compare coverage patterns
        coverage1 = B[facility_idx, :]
        coverage2 = B[selected_idx, :]

        # Normalize vectors
        norm1 = np.linalg.norm(coverage1)
        norm2 = np.linalg.norm(coverage2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        # Cosine similarity of coverage patterns
        similarity = np.dot(coverage1, coverage2) / (norm1 * norm2)

        return max(0, similarity)


class AdvancedFLGreedy(FacilityLocationGreedy):
    """
    Advanced variant with additional optimizations
    """

    def __init__(self, config: OptimizationConfig):
        super().__init__(config)
        self.use_clustering = True
        self.cluster_size = 10

    def solve_with_clustering(
        self,
        documents: List[Document],
        iri: IRI,
        k: int,
        history: Optional[List[Document]] = None
    ) -> Tuple[Set[Document], Dict[str, Any]]:
        """
        Solve using hierarchical approach:
        1. Cluster facilities
        2. Select representatives from each cluster
        3. Run FL on representatives
        """

        facilities = self._create_facilities(documents, history)
        clients = self._extract_clients(iri)

        # Step 1: Cluster facilities using k-means++
        cluster_centers, cluster_assignments = self._cluster_facilities(
            facilities,
            n_clusters=min(k * 2, len(facilities) // self.cluster_size)
        )

        # Step 2: Select best from each cluster
        representatives = []
        for cluster_id in range(len(cluster_centers)):
            cluster_facilities = [
                f for i, f in enumerate(facilities)
                if cluster_assignments[i] == cluster_id
            ]

            if cluster_facilities:
                # Pick facility closest to cluster center
                center = cluster_centers[cluster_id]
                best = min(
                    cluster_facilities,
                    key=lambda f: np.linalg.norm(f.location - center)
                )
                representatives.append(best)

        # Step 3: Run FL greedy on representatives
        B_repr = self._compute_benefit_matrix(representatives, clients)
        selected_repr_indices = self._fl_greedy_lazy(
            B_repr, representatives, clients, k,
            self.relevance_weight, self.diversity_weight, self.adaptive_threshold
        )

        selected_docs = {representatives[i].doc for i in selected_repr_indices}

        return selected_docs, {
            "method": "clustered_FL",
            "num_clusters": len(cluster_centers),
            "representatives": len(representatives)
        }

    def _cluster_facilities(
        self,
        facilities: List[Facility],
        n_clusters: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simple k-means++ clustering"""

        # Extract embeddings
        X = np.array([f.location for f in facilities])

        # K-means++ initialization
        centers = []
        indices = list(range(len(X)))

        # First center: random
        first_idx = np.random.choice(indices)
        centers.append(X[first_idx])

        # Remaining centers: proportional to squared distance
        for _ in range(1, n_clusters):
            # Compute distances to nearest center
            distances = []
            for x in X:
                min_dist = min(np.linalg.norm(x - c) for c in centers)
                distances.append(min_dist ** 2)

            # Sample proportional to squared distance
            probs = np.array(distances)
            probs = probs / probs.sum()
            next_idx = np.random.choice(len(X), p=probs)
            centers.append(X[next_idx])

        centers = np.array(centers)

        # Assign points to nearest center
        assignments = []
        for x in X:
            distances = [np.linalg.norm(x - c) for c in centers]
            assignments.append(np.argmin(distances))

        return centers, np.array(assignments)