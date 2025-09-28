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


class FacilityLocationGreedy:
    """
    Facility Location formulation for document selection

    Key insight: Documents are facilities, query aspects are clients
    Goal: Open facilities (select documents) to cover clients (satisfy query)
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.sigma = 0.5  # RBF kernel bandwidth
        self.alpha = 0.9  # Decay factor for redundancy
        self.beta = 2.0   # Concavity parameter

        # FL-specific parameters
        self.connection_threshold = 0.3  # Min similarity to consider connection
        self.capacity_factor = 3.0  # How many aspects a doc can cover

        logger.info("Initialized Facility Location Greedy solver")

    def solve(
        self,
        documents: List[Document],
        iri: IRI,
        k: int,
        history: Optional[List[Document]] = None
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
        """

        start_time = time.time()

        # Step 1: Convert to FL problem
        facilities = self._create_facilities(documents, history)
        clients = self._extract_clients(iri)

        if not clients:
            logger.warning("No clients extracted from IRI")
            return set(list(documents)[:k]), {"time": 0, "iterations": 0}

        # Step 2: Compute connection benefits matrix
        B = self._compute_benefit_matrix(facilities, clients)

        # Step 3: Run FL greedy with lazy evaluation
        selected_indices = self._fl_greedy_lazy(B, facilities, clients, k)

        # Step 4: Convert back to documents
        selected_docs = {facilities[i].doc for i in selected_indices}

        stats = {
            "time": time.time() - start_time,
            "iterations": len(selected_indices),
            "num_facilities": len(facilities),
            "num_clients": len(clients),
            "coverage": self._compute_coverage(selected_indices, B, clients)
        }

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
            base_cost = doc.get_token_count() / 1000  # Token cost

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
        """Extract client points from IRI query aspects"""

        clients = []
        client_id = 0

        # Entity clients (highest importance)
        for entity in iri.entities:
            client = Client(
                aspect_id=f"entity_{client_id}",
                aspect_type="entity",
                demand=self._encode_aspect(entity, "entity"),
                importance=1.0
            )
            clients.append(client)
            client_id += 1

        # Attribute clients
        for attr in iri.attributes:
            client = Client(
                aspect_id=f"attr_{client_id}",
                aspect_type="attribute",
                demand=self._encode_aspect(attr, "attribute"),
                importance=0.8
            )
            clients.append(client)
            client_id += 1

        # Operation clients
        for op in iri.operations:
            client = Client(
                aspect_id=f"op_{client_id}",
                aspect_type="operation",
                demand=self._encode_aspect(op, "operation"),
                importance=0.6
            )
            clients.append(client)
            client_id += 1

        # Modality requirement clients
        if iri.required_modalities:
            for modality in iri.required_modalities:
                client = Client(
                    aspect_id=f"mod_{client_id}",
                    aspect_type="modality",
                    demand=self._encode_aspect(modality, "modality"),
                    importance=0.7
                )
                clients.append(client)
                client_id += 1

        # Temporal context client
        if iri.temporal_context:
            client = Client(
                aspect_id=f"temp_{client_id}",
                aspect_type="temporal",
                demand=self._encode_aspect(iri.temporal_context, "temporal"),
                importance=0.9
            )
            clients.append(client)

        return clients

    def _encode_aspect(self, aspect_text: str, aspect_type: str) -> np.ndarray:
        """
        Encode query aspect into embedding space
        In practice, would use actual text encoder
        """
        # Simplified encoding based on aspect type and text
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
                    # Apply concave function for submodularity
                    # Using power function: x^(1/β) with β > 1
                    benefit = np.power(sim, 1/self.beta) * client.importance
                    B[i, j] = benefit

        return B

    def _compute_similarity(self, facility: Facility, client: Client) -> float:
        """
        Compute similarity between facility and client
        Considers both embedding similarity and type matching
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

        # Combined similarity
        similarity = min(1.0, cos_sim + type_bonus)

        return similarity

    def _fl_greedy_lazy(
        self,
        B: np.ndarray,
        facilities: List[Facility],
        clients: List[Client],
        k: int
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
                i, S, B, client_coverage, facilities[i].opening_cost
            )
            heapq.heappush(pq, (-marginal_gain, i, 0))

        iteration = 0
        while len(S) < k and pq:
            # Get facility with highest marginal gain (lazy evaluation)
            while pq:
                neg_gain, fac_idx, computed_iter = heapq.heappop(pq)
                gain = -neg_gain

                # Check if gain is current
                if computed_iter == iteration:
                    if gain > 0:  # Only select if positive gain
                        # Open this facility
                        S.add(fac_idx)

                        # Update client coverage
                        for j in range(n_clients):
                            client_coverage[j] = max(client_coverage[j], B[fac_idx, j])

                        logger.debug(
                            f"Iteration {iteration}: Opened facility {facilities[fac_idx].id}, "
                            f"gain={gain:.3f}, total={len(S)}/{k}"
                        )

                        iteration += 1
                        break
                    else:
                        logger.debug(f"Stopping early: no positive gains")
                        break

                elif fac_idx not in S:
                    # Recompute marginal gain with current S
                    new_gain = self._compute_marginal_gain(
                        fac_idx, S, B, client_coverage, facilities[fac_idx].opening_cost
                    )
                    heapq.heappush(pq, (-new_gain, fac_idx, iteration))

        return list(S)

    def _compute_marginal_gain(
        self,
        facility_idx: int,
        S: Set[int],
        B: np.ndarray,
        current_coverage: np.ndarray,
        opening_cost: float
    ) -> float:
        """
        Compute marginal gain of opening facility_idx

        Δ(i|S) = Σ_j max(B[i,j] - current_coverage[j], 0) - opening_cost
        """

        if facility_idx in S:
            return 0.0

        # Compute coverage improvement
        coverage_gain = 0.0
        for j in range(len(current_coverage)):
            improvement = max(0, B[facility_idx, j] - current_coverage[j])
            coverage_gain += improvement

        # Apply diminishing returns factor for set size
        size_penalty = 1.0 / (1.0 + self.alpha * len(S))

        # Total marginal gain
        marginal_gain = coverage_gain * size_penalty - opening_cost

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
        selected_repr_indices = self._fl_greedy_lazy(B_repr, representatives, clients, k)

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