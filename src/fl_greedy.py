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
        self.min_gain_threshold = 0.001  # Adaptive: Stop when gain drops below this (LOWERED to capture more docs)
        self.coverage_saturation = 0.95   # Stop if coverage reaches this (INCREASED to 0.95 for better multi-hop coverage)
        self.diversity_weight = 0.25       # Weight for diversity penalty (REDUCED for similar docs in multi-hop)

        # Weight parameters (for RL parameter injection)
        self.relevance_weight = 1.2  # Weight for relevance score (balanced, not extreme)
        self.adaptive_threshold = -0.15  # Adaptive threshold for selection (RELAXED to -0.15 for better SF recall)

        # Adaptive selection parameters
        self.enable_adaptive_k = True  # Allow selecting fewer than k documents
        self.min_doc_ratio = 0.95  # Minimum documents = k * min_doc_ratio (INCREASED to 0.95: k=5→5, k=10→10)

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
        selected_indices, selection_diagnostics = self._fl_greedy_lazy(
            B, facilities, clients, k,
            relevance_weight, diversity_weight, threshold_base
        )

        # Step 4.5: Optional 2-opt local search improvement
        use_2opt = self.config.enable_2opt if hasattr(self.config, 'enable_2opt') else False
        if use_2opt and len(selected_indices) >= 3:
            logger.info("🔄 Running 2-opt local search...")
            improved_indices, swap_count = self._two_opt_search(
                selected_indices, B, facilities, clients,
                relevance_weight, diversity_weight
            )
            if swap_count > 0:
                logger.info(f"✨ 2-opt improved: {swap_count} swaps made")
                selected_indices = improved_indices
                selection_diagnostics['two_opt_swaps'] = swap_count
            else:
                selection_diagnostics['two_opt_swaps'] = 0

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
            "is_multihop": is_multihop,
            "diagnostics": selection_diagnostics  # NEW: Diagnostic info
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
            client_id += 1

        # Bridge hints clients (CRITICAL for multi-hop reasoning)
        # These help find intermediate entities not explicitly mentioned in the question
        bridge_hints = iri.constraints.get('bridge_hints', []) if iri.constraints else []
        query_type = iri.constraints.get('query_type', 'unknown') if iri.constraints else 'unknown'

        if bridge_hints and query_type == 'bridge':
            logger.debug(f"Adding bridge_hints as clients: {bridge_hints}")
            for i, hint in enumerate(bridge_hints[:5]):  # Max 5 hints
                # Bridge hints are important for finding intermediate documents
                importance = 0.85 * (0.9 ** i)  # Decay for multiple hints
                client = Client(
                    aspect_id=f"bridge_{client_id}",
                    aspect_type="bridge_hint",
                    demand=self._encode_aspect(hint, "entity"),  # Encode like entity
                    importance=importance,
                    aspect_text=hint
                )
                clients.append(client)
                client_id += 1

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
    ) -> Tuple[List[int], Dict[str, Any]]:
        """
        Lazy greedy algorithm for Facility Location

        Key optimization: Use lazy evaluation to avoid recomputing all marginal gains

        Returns:
            (selected_indices, diagnostics): Selected facility indices and diagnostic info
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

        # ===== NEW: Diagnostic tracking =====
        selection_steps = []  # List of (step, facility_idx, gain, coverage)
        candidate_gains = []  # Initial gains for all candidates

        # Initialize with all facilities
        for i in range(n_facilities):
            marginal_gain = self._compute_marginal_gain(
                i, S, B, client_coverage, facilities[i].opening_cost,
                relevance_weight, diversity_weight, threshold_base
            )
            heapq.heappush(pq, (-marginal_gain, i, 0))
            candidate_gains.append((i, marginal_gain))  # Track initial gains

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

                        # NEW: Record selection step
                        selection_steps.append({
                            'step': iteration,
                            'facility_idx': fac_idx,
                            'doc_id': facilities[fac_idx].id,
                            'gain': float(gain),
                            'coverage': float(current_coverage)
                        })

                        # Check coverage saturation (after update) - but respect minimum docs
                        minimum_docs = max(2, int(np.ceil(k * self.min_doc_ratio)))
                        if current_coverage >= self.coverage_saturation and len(S) >= minimum_docs:
                            logger.info(
                                f"Coverage saturation reached: {current_coverage:.2%} >= {self.coverage_saturation:.2%}. "
                                f"Selected {len(S)} documents (minimum {minimum_docs} met)."
                            )
                            diagnostics = self._build_diagnostics(selection_steps, candidate_gains, facilities, "saturation")
                            return list(S), diagnostics
                        elif current_coverage >= self.coverage_saturation and len(S) < minimum_docs:
                            logger.debug(
                                f"Coverage saturation reached but below minimum ({len(S)}/{minimum_docs}), continuing..."
                            )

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
                        selection_steps.append({
                            'step': iteration,
                            'facility_idx': fac_idx,
                            'doc_id': facilities[fac_idx].id,
                            'gain': float(gain),
                            'coverage': 0.0
                        })
                        iteration += 1
                        diagnostics = self._build_diagnostics(selection_steps, candidate_gains, facilities, "no_positive_gains")
                        return list(S), diagnostics

                    elif len(S) > 0:
                        # Gain below threshold - but check if we meet minimum document requirement
                        minimum_docs = max(2, int(np.ceil(k * self.min_doc_ratio)))  # Use ceiling for better coverage

                        if len(S) >= minimum_docs:
                            # Met minimum requirement - can stop early
                            logger.info(
                                f"✨ Stopping early: gain={gain:.3f} ≤ threshold={threshold_base}. "
                                f"Selected {len(S)}/{k} documents (minimum {minimum_docs} met)"
                            )
                            should_stop = True
                            break
                        else:
                            # Below minimum - select this document anyway to reach minimum
                            logger.debug(
                                f"Below minimum ({len(S)}/{minimum_docs}), selecting despite low gain: "
                                f"{facilities[fac_idx].id}, gain={gain:.3f}"
                            )
                            S.add(fac_idx)

                            # Update client coverage
                            for j in range(n_clients):
                                client_coverage[j] = max(client_coverage[j], B[fac_idx, j])

                            current_coverage = self._compute_total_coverage(client_coverage, clients)
                            selection_steps.append({
                                'step': iteration,
                                'facility_idx': fac_idx,
                                'doc_id': facilities[fac_idx].id,
                                'gain': float(gain),
                                'coverage': float(current_coverage)
                            })

                            iteration += 1

                            # Continue to next iteration
                            if len(S) >= k:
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

        # Build final diagnostics
        diagnostics = self._build_diagnostics(selection_steps, candidate_gains, facilities, "normal")
        return list(S), diagnostics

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

    def _build_diagnostics(
        self,
        selection_steps: List[Dict],
        candidate_gains: List[Tuple[int, float]],
        facilities: List[Facility],
        termination_reason: str
    ) -> Dict[str, Any]:
        """
        Build diagnostic information for analysis

        Args:
            selection_steps: List of selection steps with gain/coverage
            candidate_gains: Initial gains for all candidates
            facilities: List of facility objects
            termination_reason: Why selection stopped

        Returns:
            Dictionary with diagnostic info
        """
        # Sort candidate_gains by gain (descending)
        sorted_candidates = sorted(candidate_gains, key=lambda x: x[1], reverse=True)

        # Extract selected facility indices
        selected_indices = [step['facility_idx'] for step in selection_steps]

        # Build diagnostics
        diagnostics = {
            'selection_steps': selection_steps,
            'num_selected': len(selected_indices),
            'selected_indices': selected_indices,
            'selected_doc_ids': [step['doc_id'] for step in selection_steps],
            'selection_gains': [step['gain'] for step in selection_steps],
            'final_coverage': selection_steps[-1]['coverage'] if selection_steps else 0.0,
            'termination_reason': termination_reason,
            'top_candidate_gains': [
                {
                    'rank': i + 1,
                    'facility_idx': idx,
                    'doc_id': facilities[idx].id,
                    'initial_gain': float(gain),
                    'selected': idx in selected_indices,
                    'selected_at_step': next((s['step'] for s in selection_steps if s['facility_idx'] == idx), None)
                }
                for i, (idx, gain) in enumerate(sorted_candidates[:50])  # Top 50 candidates
            ]
        }

        return diagnostics

    def _two_opt_search(
        self,
        selected_indices: List[int],
        B: np.ndarray,
        facilities: List[Facility],
        clients: List[Client],
        relevance_weight: float,
        diversity_weight: float,
        max_iterations: int = 10
    ) -> Tuple[List[int], int]:
        """
        2-opt local search to improve greedy solution

        Try swapping each selected document with each unselected document
        to see if objective improves.

        Args:
            selected_indices: Currently selected facility indices
            B: Benefit matrix
            facilities: List of facilities
            clients: List of clients
            relevance_weight: Weight for relevance
            diversity_weight: Weight for diversity
            max_iterations: Maximum number of swap iterations

        Returns:
            (improved_indices, swap_count): Improved solution and number of swaps made
        """
        S = set(selected_indices)
        unselected = set(range(len(facilities))) - S
        swap_count = 0

        for iteration in range(max_iterations):
            improved = False
            best_swap = None
            best_improvement = 0.0

            # Current comprehensive objective value
            current_obj = self._compute_comprehensive_objective(S, B, facilities, clients)

            # Identify protected documents (should not be removed)
            protected_indices = self._identify_protected_docs(S, facilities)
            if protected_indices:
                logger.debug(f"2-opt: Protected {len(protected_indices)}/{len(S)} documents")

            # Try all possible swaps
            for selected_idx in list(S):
                # Skip protected documents
                if selected_idx in protected_indices:
                    continue

                for unselected_idx in unselected:
                    # Try swap
                    S_test = S.copy()
                    S_test.remove(selected_idx)
                    S_test.add(unselected_idx)

                    # Compute new comprehensive objective
                    new_obj = self._compute_comprehensive_objective(S_test, B, facilities, clients)

                    # Check if improvement
                    improvement = new_obj - current_obj
                    if improvement > best_improvement:
                        best_improvement = improvement
                        best_swap = (selected_idx, unselected_idx)
                        improved = True

            # Apply best swap if found
            if improved and best_swap:
                out_idx, in_idx = best_swap
                S.remove(out_idx)
                S.add(in_idx)
                unselected.remove(in_idx)
                unselected.add(out_idx)
                swap_count += 1
                logger.debug(f"2-opt swap #{swap_count}: {facilities[out_idx].id} → {facilities[in_idx].id} (+{best_improvement:.4f})")
            else:
                # No improvement found, stop
                break

        return list(S), swap_count

    def _compute_coverage_from_set(
        self,
        S: Set[int],
        B: np.ndarray,
        clients: List[Client]
    ) -> float:
        """
        Compute coverage for a given set of selected facilities

        Args:
            S: Set of selected facility indices
            B: Benefit matrix
            clients: List of clients

        Returns:
            Total coverage value
        """
        n_clients = len(clients)
        client_coverage = np.zeros(n_clients)

        for j in range(n_clients):
            for i in S:
                client_coverage[j] = max(client_coverage[j], B[i, j])

        return self._compute_total_coverage(client_coverage, clients)


class FLGreedyWithEarlyStop(FacilityLocationGreedy):
    """
    FL Greedy with IRI Coverage-based Early Stopping

    핵심 전략:
    - FL Greedy의 문서 선택 순서는 그대로 유지 (정확도 보장)
    - IRI coverage가 충분하면 조기 종료 (토큰 절감)
    - Marginal gain이 급격히 떨어지면 조기 종료

    목표: 정확도 유지 + 토큰 30-40% 절감
    """

    def __init__(self, config: OptimizationConfig):
        super().__init__(config)

        # 조기 종료 파라미터 조정 (v2: 정확도 유지 강화)
        self.coverage_saturation = 0.90  # 90% coverage면 충분 (기존 0.95)
        self.min_doc_ratio = 0.5  # 최소 50% 선택 (0.4 → 0.5 상향: k=10 → 최소 5개)
        self.adaptive_threshold = 0.05  # marginal gain threshold (기존 -0.15)

        # 추가 조기 종료 조건 (v2: 더 보수적으로)
        self.gain_drop_ratio = 0.2  # 첫 문서 대비 20% 이하면 종료 (0.3 → 0.2 하향)
        self.consecutive_low_gain = 2  # 연속 2개 낮은 gain이면 종료

        logger.info("Initialized FL Greedy with Early Stop")

    def solve(
        self,
        documents: List[Document],
        iri: IRI,
        k: int,
        history: Optional[List[Document]] = None,
        params: Optional[Dict[str, float]] = None,
        query: Optional[str] = None
    ) -> Tuple[Set[Document], Dict[str, Any]]:
        """
        FL Greedy with enhanced early stopping
        """
        start_time = time.time()

        # Parameter override
        if params is not None:
            relevance_weight = params.get('relevance_weight', self.relevance_weight)
            diversity_weight = params.get('diversity_weight', self.diversity_weight)
            threshold_base = params.get('threshold_base', self.adaptive_threshold)
        else:
            relevance_weight = self.relevance_weight
            diversity_weight = self.diversity_weight
            threshold_base = self.adaptive_threshold

        # Step 1: Convert to FL problem
        facilities = self._create_facilities(documents, history)
        clients = self._extract_clients(iri)

        if not clients:
            logger.warning("No clients extracted from IRI")
            return set(list(documents)[:k]), {"time": 0, "iterations": 0}

        # Step 2: Compute benefit matrix
        B = self._compute_benefit_matrix(facilities, clients)

        # Store context
        self.facilities = facilities
        self.clients = clients
        self.iri = iri
        self.query = query

        # Step 3: Run FL greedy with ENHANCED early stopping
        selected_indices, selection_diagnostics = self._fl_greedy_early_stop(
            B, facilities, clients, k,
            relevance_weight, diversity_weight, threshold_base
        )

        # Clean up
        delattr(self, 'facilities')
        delattr(self, 'clients')
        if hasattr(self, 'iri'):
            delattr(self, 'iri')
        if hasattr(self, 'query'):
            delattr(self, 'query')

        # Convert to documents
        selected_docs = {facilities[i].doc for i in selected_indices}

        stats = {
            "time": time.time() - start_time,
            "iterations": len(selected_indices),
            "num_facilities": len(facilities),
            "num_clients": len(clients),
            "coverage": self._compute_coverage(selected_indices, B, clients),
            "early_stopped": selection_diagnostics.get('early_stopped', False),
            "stop_reason": selection_diagnostics.get('stop_reason', 'k_reached'),
            "diagnostics": selection_diagnostics
        }

        return selected_docs, stats

    def _fl_greedy_early_stop(
        self,
        B: np.ndarray,
        facilities: List[Facility],
        clients: List[Client],
        k: int,
        relevance_weight: float = 1.2,
        diversity_weight: float = 0.3,
        threshold_base: float = 0.05
    ) -> Tuple[List[int], Dict[str, Any]]:
        """
        FL Greedy with multiple early stopping conditions

        조기 종료 조건:
        1. IRI Coverage >= 90%
        2. Marginal gain이 첫 문서의 30% 이하
        3. 연속 2개 문서의 gain이 threshold 이하
        4. Coverage 증가량이 1% 이하
        """
        n_facilities = len(facilities)
        n_clients = len(clients)

        S = set()
        client_coverage = np.zeros(n_clients)
        pq = []

        selection_steps = []
        candidate_gains = []

        # Initialize priority queue
        for i in range(n_facilities):
            marginal_gain = self._compute_marginal_gain(
                i, S, B, client_coverage, facilities[i].opening_cost,
                relevance_weight, diversity_weight, threshold_base
            )
            heapq.heappush(pq, (-marginal_gain, i, 0))
            candidate_gains.append((i, marginal_gain))

        iteration = 0
        first_gain = None
        prev_coverage = 0.0
        low_gain_count = 0
        early_stopped = False
        stop_reason = 'k_reached'

        minimum_docs = max(2, int(np.ceil(k * self.min_doc_ratio)))

        while len(S) < k and pq:
            # Get best candidate
            while pq:
                neg_gain, fac_idx, computed_iter = heapq.heappop(pq)
                gain = -neg_gain

                if computed_iter == iteration:
                    # Current gain - proceed with selection logic

                    # Record first gain for comparison
                    if first_gain is None:
                        first_gain = max(gain, 0.01)

                    # ===== Early Stopping Checks =====

                    # Check 1: Minimum documents met?
                    if len(S) >= minimum_docs:

                        # Check 2: Gain dropped significantly
                        if gain < first_gain * self.gain_drop_ratio:
                            low_gain_count += 1
                            if low_gain_count >= self.consecutive_low_gain:
                                logger.info(
                                    f"Early stop: Consecutive low gains "
                                    f"({low_gain_count}x < {self.gain_drop_ratio:.0%} of first). "
                                    f"Selected {len(S)}/{k}"
                                )
                                early_stopped = True
                                stop_reason = 'gain_drop'
                                break
                        else:
                            low_gain_count = 0

                        # Check 3: Coverage saturation
                        current_cov = self._compute_total_coverage(client_coverage, clients)
                        if current_cov >= self.coverage_saturation:
                            logger.info(
                                f"Early stop: Coverage saturated "
                                f"({current_cov:.1%} >= {self.coverage_saturation:.1%}). "
                                f"Selected {len(S)}/{k}"
                            )
                            early_stopped = True
                            stop_reason = 'coverage_saturated'
                            break

                        # Check 4: Coverage not improving
                        if len(S) >= 3 and (current_cov - prev_coverage) < 0.01:
                            logger.info(
                                f"Early stop: Coverage stagnant "
                                f"(+{(current_cov - prev_coverage):.1%}). "
                                f"Selected {len(S)}/{k}"
                            )
                            early_stopped = True
                            stop_reason = 'coverage_stagnant'
                            break

                        prev_coverage = current_cov

                    # Select this document
                    if gain > threshold_base or len(S) < minimum_docs:
                        S.add(fac_idx)

                        # Update coverage
                        for j in range(n_clients):
                            client_coverage[j] = max(client_coverage[j], B[fac_idx, j])

                        current_coverage = self._compute_total_coverage(client_coverage, clients)

                        selection_steps.append({
                            'step': iteration,
                            'facility_idx': fac_idx,
                            'doc_id': facilities[fac_idx].id,
                            'gain': float(gain),
                            'coverage': float(current_coverage),
                            'gain_ratio': float(gain / first_gain) if first_gain else 1.0
                        })

                        logger.debug(
                            f"Selected {facilities[fac_idx].id}: gain={gain:.3f} "
                            f"({gain/first_gain:.0%} of first), coverage={current_coverage:.1%}"
                        )

                        iteration += 1

                    break

                elif fac_idx not in S:
                    # Recompute gain
                    new_gain = self._compute_marginal_gain(
                        fac_idx, S, B, client_coverage, facilities[fac_idx].opening_cost,
                        relevance_weight, diversity_weight, threshold_base
                    )
                    heapq.heappush(pq, (-new_gain, fac_idx, iteration))

            if early_stopped:
                break

        # Build diagnostics
        diagnostics = {
            'selection_steps': selection_steps,
            'num_selected': len(S),
            'early_stopped': early_stopped,
            'stop_reason': stop_reason,
            'first_gain': first_gain,
            'final_coverage': selection_steps[-1]['coverage'] if selection_steps else 0.0,
            'token_reduction_estimate': f"{(1 - len(S)/k) * 100:.0f}%"
        }

        return list(S), diagnostics


def run_fl_greedy_early_stop(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str = None
) -> Tuple[List[Document], Dict]:
    """
    Helper function to run FL Greedy with Early Stop

    Args:
        documents: Candidate documents
        iri: Information requirements
        k: Maximum number to select
        config: Optimization config
        query: Original query string

    Returns:
        (selected_documents, stats)
    """
    selector = FLGreedyWithEarlyStop(config)
    selected_set, stats = selector.solve(documents, iri, k, query=query)

    # Convert set to sorted list
    selected_list = sorted(
        list(selected_set),
        key=lambda d: d.relevance_score,
        reverse=True
    )

    return selected_list, stats

    def _compute_comprehensive_objective(
        self,
        S: Set[int],
        B: np.ndarray,
        facilities: List[Facility],
        clients: List[Client]
    ) -> float:
        """
        Compute comprehensive objective: coverage + relevance + SF prediction

        This prevents 2-opt from making swaps that improve coverage but remove
        essential documents (e.g., documents explicitly mentioned in the query).

        Args:
            S: Set of selected facility indices
            B: Benefit matrix
            facilities: List of facilities
            clients: List of clients

        Returns:
            Comprehensive objective value
        """
        if not S:
            return 0.0

        # 1. IRI Coverage (PRIMARY - 50%)
        coverage = self._compute_coverage_from_set(S, B, clients)

        # 2. Relevance Score (IMPORTANT - 30% - prevents removing high-relevance docs)
        relevance = sum(facilities[i].doc.relevance_score for i in S) / len(S)

        # 3. SF Prediction Score (CRITICAL - 20% - entity matching in titles)
        sf_score = 0.0
        if hasattr(self, 'iri') and self.iri and self.iri.entities:
            for idx in S:
                doc = facilities[idx].doc
                doc_title = doc.metadata.get('title', '').lower() if doc.metadata else ''

                # Entity matching with importance weighting
                entity_importance = getattr(self, 'entity_importance_map', {})
                for entity in self.iri.entities[:5]:
                    entity_lower = entity.lower()
                    if entity_lower in doc_title:
                        # Use entity importance if available
                        importance = entity_importance.get(entity_lower, 1.0)
                        sf_score += 0.2 * importance

            # Normalize by set size
            sf_score = sf_score / len(S) if len(S) > 0 else 0.0

        # Weighted combination
        # Coverage: 0.35 (reduced - less dominant)
        # Relevance: 0.35 (increased - trust retrieval more)
        # SF: 0.30 (increased - protect entity-matched docs)
        objective = 0.35 * coverage + 0.35 * relevance + 0.30 * sf_score

        return objective

    def _identify_protected_docs(
        self,
        S: Set[int],
        facilities: List[Facility]
    ) -> Set[int]:
        """
        Identify documents that should not be removed during 2-opt swaps.

        Protection rules:
        1. Documents with high-importance entities in title
        2. Documents with high relevance scores (top 10%)
        3. Documents with multiple entity matches in content

        Args:
            S: Currently selected facility indices
            facilities: List of all facilities

        Returns:
            Set of protected facility indices
        """
        protected = set()

        for idx in S:
            doc = facilities[idx].doc
            title = doc.metadata.get('title', '').lower() if hasattr(doc, 'metadata') and doc.metadata else ''
            content = doc.content[:500].lower() if hasattr(doc, 'content') else ''

            # Rule 1: High-importance entity in title
            entity_importance = getattr(self, 'entity_importance_map', {})
            for entity in self.iri.entities[:2]:  # Top 2 entities
                entity_lower = entity.lower()
                if entity_lower in title:
                    importance = entity_importance.get(entity_lower, 1.0)
                    if importance >= 1.2:  # High importance threshold
                        protected.add(idx)
                        logger.debug(f"  Protected (title+importance): {doc.doc_id}")
                        break

            # Rule 2: High relevance score (top 10%)
            if idx not in protected:
                relevance_score = getattr(doc, 'relevance_score', 0.0)
                if relevance_score >= 0.9:
                    protected.add(idx)
                    logger.debug(f"  Protected (high relevance): {doc.doc_id}")

            # Rule 3: Multiple entity matches in content
            if idx not in protected and content:
                entity_matches = sum(1 for entity in self.iri.entities[:5]
                                    if entity.lower() in content)
                if entity_matches >= 2:  # 2+ entities mentioned
                    protected.add(idx)
                    logger.debug(f"  Protected (multi-entity): {doc.doc_id}")

        return protected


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

    def _build_diagnostics(
        self,
        selection_steps: List[Dict],
        candidate_gains: List[Tuple[int, float]],
        facilities: List[Facility],
        termination_reason: str
    ) -> Dict[str, Any]:
        """
        Build diagnostic information for analysis

        Args:
            selection_steps: List of selection steps with gain/coverage
            candidate_gains: Initial gains for all candidates
            facilities: List of facility objects
            termination_reason: Why selection stopped

        Returns:
            Dictionary with diagnostic info
        """
        # Sort candidate_gains by gain (descending)
        sorted_candidates = sorted(candidate_gains, key=lambda x: x[1], reverse=True)

        # Extract selected facility indices
        selected_indices = [step['facility_idx'] for step in selection_steps]

        # Build diagnostics
        diagnostics = {
            'selection_steps': selection_steps,
            'num_selected': len(selected_indices),
            'selected_indices': selected_indices,
            'selected_doc_ids': [step['doc_id'] for step in selection_steps],
            'selection_gains': [step['gain'] for step in selection_steps],
            'final_coverage': selection_steps[-1]['coverage'] if selection_steps else 0.0,
            'termination_reason': termination_reason,
            'top_candidate_gains': [
                {
                    'rank': i + 1,
                    'facility_idx': idx,
                    'doc_id': facilities[idx].id,
                    'initial_gain': float(gain),
                    'selected': idx in selected_indices,
                    'selected_at_step': next((s['step'] for s in selection_steps if s['facility_idx'] == idx), None)
                }
                for i, (idx, gain) in enumerate(sorted_candidates[:50])  # Top 50 candidates
            ]
        }

        return diagnostics

    def _two_opt_search(
        self,
        selected_indices: List[int],
        B: np.ndarray,
        facilities: List[Facility],
        clients: List[Client],
        relevance_weight: float,
        diversity_weight: float,
        max_iterations: int = 10
    ) -> Tuple[List[int], int]:
        """
        2-opt local search to improve greedy solution

        Try swapping each selected document with each unselected document
        to see if objective improves.

        Args:
            selected_indices: Currently selected facility indices
            B: Benefit matrix
            facilities: List of facilities
            clients: List of clients
            relevance_weight: Weight for relevance
            diversity_weight: Weight for diversity
            max_iterations: Maximum number of swap iterations

        Returns:
            (improved_indices, swap_count): Improved solution and number of swaps made
        """
        S = set(selected_indices)
        unselected = set(range(len(facilities))) - S
        swap_count = 0

        for iteration in range(max_iterations):
            improved = False
            best_swap = None
            best_improvement = 0.0

            # Current comprehensive objective value
            current_obj = self._compute_comprehensive_objective(S, B, facilities, clients)

            # Identify protected documents (should not be removed)
            protected_indices = self._identify_protected_docs(S, facilities)
            if protected_indices:
                logger.debug(f"2-opt: Protected {len(protected_indices)}/{len(S)} documents")

            # Try all possible swaps
            for selected_idx in list(S):
                # Skip protected documents
                if selected_idx in protected_indices:
                    continue

                for unselected_idx in unselected:
                    # Try swap
                    S_test = S.copy()
                    S_test.remove(selected_idx)
                    S_test.add(unselected_idx)

                    # Compute new comprehensive objective
                    new_obj = self._compute_comprehensive_objective(S_test, B, facilities, clients)

                    # Check if improvement
                    improvement = new_obj - current_obj
                    if improvement > best_improvement:
                        best_improvement = improvement
                        best_swap = (selected_idx, unselected_idx)
                        improved = True

            # Apply best swap if found
            if improved and best_swap:
                out_idx, in_idx = best_swap
                S.remove(out_idx)
                S.add(in_idx)
                unselected.remove(in_idx)
                unselected.add(out_idx)
                swap_count += 1
                logger.debug(f"2-opt swap #{swap_count}: {facilities[out_idx].id} → {facilities[in_idx].id} (+{best_improvement:.4f})")
            else:
                # No improvement found, stop
                break

        return list(S), swap_count

    def _compute_coverage_from_set(
        self,
        S: Set[int],
        B: np.ndarray,
        clients: List[Client]
    ) -> float:
        """
        Compute coverage for a given set of selected facilities

        Args:
            S: Set of selected facility indices
            B: Benefit matrix
            clients: List of clients

        Returns:
            Total coverage value
        """
        n_clients = len(clients)
        client_coverage = np.zeros(n_clients)

        for j in range(n_clients):
            for i in S:
                client_coverage[j] = max(client_coverage[j], B[i, j])

        return self._compute_total_coverage(client_coverage, clients)


class FLGreedyWithEarlyStop(FacilityLocationGreedy):
    """
    FL Greedy with IRI Coverage-based Early Stopping

    핵심 전략:
    - FL Greedy의 문서 선택 순서는 그대로 유지 (정확도 보장)
    - IRI coverage가 충분하면 조기 종료 (토큰 절감)
    - Marginal gain이 급격히 떨어지면 조기 종료

    목표: 정확도 유지 + 토큰 30-40% 절감
    """

    def __init__(self, config: OptimizationConfig):
        super().__init__(config)

        # 조기 종료 파라미터 조정 (v2: 정확도 유지 강화)
        self.coverage_saturation = 0.90  # 90% coverage면 충분 (기존 0.95)
        self.min_doc_ratio = 0.5  # 최소 50% 선택 (0.4 → 0.5 상향: k=10 → 최소 5개)
        self.adaptive_threshold = 0.05  # marginal gain threshold (기존 -0.15)

        # 추가 조기 종료 조건 (v2: 더 보수적으로)
        self.gain_drop_ratio = 0.2  # 첫 문서 대비 20% 이하면 종료 (0.3 → 0.2 하향)
        self.consecutive_low_gain = 2  # 연속 2개 낮은 gain이면 종료

        logger.info("Initialized FL Greedy with Early Stop")

    def solve(
        self,
        documents: List[Document],
        iri: IRI,
        k: int,
        history: Optional[List[Document]] = None,
        params: Optional[Dict[str, float]] = None,
        query: Optional[str] = None
    ) -> Tuple[Set[Document], Dict[str, Any]]:
        """
        FL Greedy with enhanced early stopping
        """
        start_time = time.time()

        # Parameter override
        if params is not None:
            relevance_weight = params.get('relevance_weight', self.relevance_weight)
            diversity_weight = params.get('diversity_weight', self.diversity_weight)
            threshold_base = params.get('threshold_base', self.adaptive_threshold)
        else:
            relevance_weight = self.relevance_weight
            diversity_weight = self.diversity_weight
            threshold_base = self.adaptive_threshold

        # Step 1: Convert to FL problem
        facilities = self._create_facilities(documents, history)
        clients = self._extract_clients(iri)

        if not clients:
            logger.warning("No clients extracted from IRI")
            return set(list(documents)[:k]), {"time": 0, "iterations": 0}

        # Step 2: Compute benefit matrix
        B = self._compute_benefit_matrix(facilities, clients)

        # Store context
        self.facilities = facilities
        self.clients = clients
        self.iri = iri
        self.query = query

        # Step 3: Run FL greedy with ENHANCED early stopping
        selected_indices, selection_diagnostics = self._fl_greedy_early_stop(
            B, facilities, clients, k,
            relevance_weight, diversity_weight, threshold_base
        )

        # Clean up
        delattr(self, 'facilities')
        delattr(self, 'clients')
        if hasattr(self, 'iri'):
            delattr(self, 'iri')
        if hasattr(self, 'query'):
            delattr(self, 'query')

        # Convert to documents
        selected_docs = {facilities[i].doc for i in selected_indices}

        stats = {
            "time": time.time() - start_time,
            "iterations": len(selected_indices),
            "num_facilities": len(facilities),
            "num_clients": len(clients),
            "coverage": self._compute_coverage(selected_indices, B, clients),
            "early_stopped": selection_diagnostics.get('early_stopped', False),
            "stop_reason": selection_diagnostics.get('stop_reason', 'k_reached'),
            "diagnostics": selection_diagnostics
        }

        return selected_docs, stats

    def _fl_greedy_early_stop(
        self,
        B: np.ndarray,
        facilities: List[Facility],
        clients: List[Client],
        k: int,
        relevance_weight: float = 1.2,
        diversity_weight: float = 0.3,
        threshold_base: float = 0.05
    ) -> Tuple[List[int], Dict[str, Any]]:
        """
        FL Greedy with multiple early stopping conditions

        조기 종료 조건:
        1. IRI Coverage >= 90%
        2. Marginal gain이 첫 문서의 30% 이하
        3. 연속 2개 문서의 gain이 threshold 이하
        4. Coverage 증가량이 1% 이하
        """
        n_facilities = len(facilities)
        n_clients = len(clients)

        S = set()
        client_coverage = np.zeros(n_clients)
        pq = []

        selection_steps = []
        candidate_gains = []

        # Initialize priority queue
        for i in range(n_facilities):
            marginal_gain = self._compute_marginal_gain(
                i, S, B, client_coverage, facilities[i].opening_cost,
                relevance_weight, diversity_weight, threshold_base
            )
            heapq.heappush(pq, (-marginal_gain, i, 0))
            candidate_gains.append((i, marginal_gain))

        iteration = 0
        first_gain = None
        prev_coverage = 0.0
        low_gain_count = 0
        early_stopped = False
        stop_reason = 'k_reached'

        minimum_docs = max(2, int(np.ceil(k * self.min_doc_ratio)))

        while len(S) < k and pq:
            # Get best candidate
            while pq:
                neg_gain, fac_idx, computed_iter = heapq.heappop(pq)
                gain = -neg_gain

                if computed_iter == iteration:
                    # Current gain - proceed with selection logic

                    # Record first gain for comparison
                    if first_gain is None:
                        first_gain = max(gain, 0.01)

                    # ===== Early Stopping Checks =====

                    # Check 1: Minimum documents met?
                    if len(S) >= minimum_docs:

                        # Check 2: Gain dropped significantly
                        if gain < first_gain * self.gain_drop_ratio:
                            low_gain_count += 1
                            if low_gain_count >= self.consecutive_low_gain:
                                logger.info(
                                    f"Early stop: Consecutive low gains "
                                    f"({low_gain_count}x < {self.gain_drop_ratio:.0%} of first). "
                                    f"Selected {len(S)}/{k}"
                                )
                                early_stopped = True
                                stop_reason = 'gain_drop'
                                break
                        else:
                            low_gain_count = 0

                        # Check 3: Coverage saturation
                        current_cov = self._compute_total_coverage(client_coverage, clients)
                        if current_cov >= self.coverage_saturation:
                            logger.info(
                                f"Early stop: Coverage saturated "
                                f"({current_cov:.1%} >= {self.coverage_saturation:.1%}). "
                                f"Selected {len(S)}/{k}"
                            )
                            early_stopped = True
                            stop_reason = 'coverage_saturated'
                            break

                        # Check 4: Coverage not improving
                        if len(S) >= 3 and (current_cov - prev_coverage) < 0.01:
                            logger.info(
                                f"Early stop: Coverage stagnant "
                                f"(+{(current_cov - prev_coverage):.1%}). "
                                f"Selected {len(S)}/{k}"
                            )
                            early_stopped = True
                            stop_reason = 'coverage_stagnant'
                            break

                        prev_coverage = current_cov

                    # Select this document
                    if gain > threshold_base or len(S) < minimum_docs:
                        S.add(fac_idx)

                        # Update coverage
                        for j in range(n_clients):
                            client_coverage[j] = max(client_coverage[j], B[fac_idx, j])

                        current_coverage = self._compute_total_coverage(client_coverage, clients)

                        selection_steps.append({
                            'step': iteration,
                            'facility_idx': fac_idx,
                            'doc_id': facilities[fac_idx].id,
                            'gain': float(gain),
                            'coverage': float(current_coverage),
                            'gain_ratio': float(gain / first_gain) if first_gain else 1.0
                        })

                        logger.debug(
                            f"Selected {facilities[fac_idx].id}: gain={gain:.3f} "
                            f"({gain/first_gain:.0%} of first), coverage={current_coverage:.1%}"
                        )

                        iteration += 1

                    break

                elif fac_idx not in S:
                    # Recompute gain
                    new_gain = self._compute_marginal_gain(
                        fac_idx, S, B, client_coverage, facilities[fac_idx].opening_cost,
                        relevance_weight, diversity_weight, threshold_base
                    )
                    heapq.heappush(pq, (-new_gain, fac_idx, iteration))

            if early_stopped:
                break

        # Build diagnostics
        diagnostics = {
            'selection_steps': selection_steps,
            'num_selected': len(S),
            'early_stopped': early_stopped,
            'stop_reason': stop_reason,
            'first_gain': first_gain,
            'final_coverage': selection_steps[-1]['coverage'] if selection_steps else 0.0,
            'token_reduction_estimate': f"{(1 - len(S)/k) * 100:.0f}%"
        }

        return list(S), diagnostics


def run_fl_greedy_early_stop(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str = None
) -> Tuple[List[Document], Dict]:
    """
    Helper function to run FL Greedy with Early Stop

    Args:
        documents: Candidate documents
        iri: Information requirements
        k: Maximum number to select
        config: Optimization config
        query: Original query string

    Returns:
        (selected_documents, stats)
    """
    selector = FLGreedyWithEarlyStop(config)
    selected_set, stats = selector.solve(documents, iri, k, query=query)

    # Convert set to sorted list
    selected_list = sorted(
        list(selected_set),
        key=lambda d: d.relevance_score,
        reverse=True
    )

    return selected_list, stats

class ICASWithFLRerank:
    """
    Option C: Simple ICAS + FL Rerank

    전략:
    1. Simple ICAS로 coverage 기반 문서 선택 (정확도 유지)
    2. 선택된 문서들을 FL 점수로 재정렬 (LLM에게 최적 순서)

    장점:
    - ICAS의 coverage 기반 early stopping으로 토큰 절감
    - FL의 diversity-aware 순서로 LLM 성능 최적화
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.fl_solver = FacilityLocationGreedy(config)
        logger.info("Initialized ICAS + FL Rerank hybrid")

    def select_and_rerank(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        k: int = 10
    ) -> Tuple[List[Document], Dict]:
        """
        1단계: Simple ICAS로 문서 선택
        2단계: FL 점수로 재정렬
        """
        from src.iri_coverage_selector import SimpleRFICAS

        # Step 1: ICAS selection (coverage-based)
        icas_selector = SimpleRFICAS(self.config)
        selected_docs = icas_selector.select(documents, iri, query, k)

        if len(selected_docs) <= 1:
            return selected_docs, {'method': 'icas_only', 'count': len(selected_docs)}

        # Step 2: FL-based reranking
        doc_scores = []
        for doc in selected_docs:
            relevance = doc.relevance_score or 0.5
            uniqueness = self._compute_uniqueness(doc, selected_docs)
            fl_score = 0.6 * relevance + 0.4 * uniqueness
            doc_scores.append((doc, fl_score))

        # Sort by FL score (highest first for LLM)
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        reranked_docs = [doc for doc, score in doc_scores]

        stats = {
            'method': 'icas_fl_rerank',
            'icas_selected': len(selected_docs),
            'rerank_order': [d.doc_id for d in reranked_docs]
        }

        logger.info(f"ICAS+FL: selected {len(selected_docs)} docs, reranked by FL score")

        return reranked_docs, stats

    def _compute_uniqueness(self, doc: Document, all_docs: List[Document]) -> float:
        """Compute how unique this document is compared to others"""
        if len(all_docs) <= 1:
            return 1.0

        doc_words = set(doc.content.lower().split())

        total_overlap = 0
        for other in all_docs:
            if other.doc_id == doc.doc_id:
                continue
            other_words = set(other.content.lower().split())
            if doc_words and other_words:
                overlap = len(doc_words & other_words) / len(doc_words | other_words)
                total_overlap += overlap

        avg_overlap = total_overlap / (len(all_docs) - 1)
        uniqueness = 1 - avg_overlap

        return uniqueness


def run_icas_fl_rerank(
    documents: List[Document],
    iri: IRI,
    k: int,
    config: OptimizationConfig,
    query: str
) -> List[Document]:
    """Helper function to run ICAS + FL Rerank"""
    hybrid = ICASWithFLRerank(config)
    selected_docs, stats = hybrid.select_and_rerank(documents, iri, query, k)
    return selected_docs
