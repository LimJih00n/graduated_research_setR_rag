"""
Unified Set Selection Optimizer
Integrating Facility Location formulation with rigorous mathematical objectives
"""

import numpy as np
import time
from typing import List, Set, Dict, Optional, Tuple, Any, Union
from dataclasses import dataclass
try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)

from .data_structures import Document, IRI, SetSelectionResult
from .objective_function_v2 import RigorousObjectiveFunction
from .fl_greedy import FacilityLocationGreedy, AdvancedFLGreedy
from .fl_greedy_rigorous import RigorousFacilityLocationGreedy
from .fl_greedy_improved import ImprovedFLGreedy
from .fl_greedy_recall_fix import RecallOptimizedFLGreedy
from .fl_iri_based import IRIBasedSetSelection
from .config import OptimizationConfig


class UnifiedOptimizer:
    """
    Unified optimizer that can use different formulations:
    1. Facility Location for coverage-focused problems
    2. DPP-based for diversity-focused problems
    3. Hybrid approach for balanced optimization
    """

    def __init__(self, config: OptimizationConfig, mode: str = 'fixed', rl_model_path: Optional[str] = None):
        """
        Initialize UnifiedOptimizer

        Args:
            config: Optimization configuration
            mode: 'fixed' (default, use fixed parameters) or 'rl' (use learned policy)
            rl_model_path: Path to RL model (required if mode='rl')
        """
        self.config = config
        self.mode = mode
        self.rl_model_path = rl_model_path

        # Initialize different solvers based on mode
        if mode == 'fixed':
            # Traditional mode with fixed parameters
            self.fl_solver = FacilityLocationGreedy(config)
            self.advanced_fl = AdvancedFLGreedy(config)
            self.rigorous_fl = RigorousFacilityLocationGreedy(config)
            self.improved_fl = ImprovedFLGreedy(config)  # Coverage-driven
            self.recall_optimized_fl = RecallOptimizedFLGreedy(config)  # Recall-optimized (Two-stage)
            self.iri_based_fl = IRIBasedSetSelection(config)  # NEW: IRI-based Set Selection (논문 SetR 모사)
            self.objective_fn = RigorousObjectiveFunction(config)
            logger.info("Initialized Unified Optimizer in FIXED mode")
            logger.info("  Available methods: fl_greedy, fl_improved, fl_recall_optimized, fl_iri_based, fl_rigorous, fl_clustered, hybrid, adaptive_fl")

        elif mode == 'rl':
            # RL mode with learned policy
            if rl_model_path is None:
                raise ValueError("rl_model_path required for mode='rl'")

            from .rl_set_selector import RLSetSelector

            self.rl_selector = RLSetSelector(
                model_path=rl_model_path,
                encoder=config.encoder if hasattr(config, 'encoder') else None
            )
            logger.info(f"Initialized Unified Optimizer in RL mode with model: {rl_model_path}")

        else:
            raise ValueError(f"Unknown mode: {mode}. Must be 'fixed' or 'rl'")

    def optimize(
        self,
        candidates: List[Document],
        iri: IRI,
        history: Optional[List[Document]] = None,
        k: Optional[int] = None,
        method: Optional[str] = None,
        query: Optional[str] = None
    ) -> SetSelectionResult:
        """
        Main optimization entry point with automatic method selection

        Args:
            candidates: Candidate documents
            iri: Information requirements
            history: Conversation history
            k: Number of documents to select
            method: Optimization method (auto-selected if None)
            query: Query string (required if mode='rl')

        Returns:
            SetSelectionResult with selected documents and scores
        """
        if k is None:
            k = self.config.final_select_k

        # RL mode has priority
        if self.mode == 'rl':
            if query is None:
                raise ValueError("query parameter required for RL mode")

            logger.info(f"Using RL mode with model: {self.rl_model_path}")
            start_time = time.time()

            selected, stats = self.rl_selector.select(
                query=query,
                candidates=candidates,
                iri=iri,
                k=k,
                history=history
            )

            # Convert to SetSelectionResult format
            return self._make_result(selected, stats, time.time() - start_time)

        # Fixed mode (original behavior)
        if method is None:
            method = self._select_method(candidates, iri, k)

        logger.info(f"Using optimization method: {method}")

        start_time = time.time()

        # Route to appropriate solver
        if method == "fl_greedy":
            selected, stats = self.fl_solver.solve(candidates, iri, k, history, query=query)

        elif method == "fl_improved":
            # Coverage-driven improved FL
            selected, stats = self.improved_fl.solve(candidates, iri, k, history, query=query)

        elif method == "fl_recall_optimized":
            # Recall-optimized with two-stage selection
            selected, stats = self.recall_optimized_fl.solve(candidates, iri, k, history, query=query)

        elif method == "fl_iri_based":
            # NEW: IRI-based Set Selection (논문 SetR 알고리즘 모사)
            selected, stats = self.iri_based_fl.solve(candidates, iri, k, history, query=query)

        elif method == "fl_rigorous":
            # Use mathematically rigorous FL
            selected, stats = self.rigorous_fl.solve(candidates, iri, k, history)

        elif method == "fl_clustered":
            selected, stats = self.advanced_fl.solve_with_clustering(
                candidates, iri, k, history
            )

        elif method == "hybrid":
            selected, stats = self._hybrid_optimization(
                candidates, iri, k, history, query
            )

        elif method == "adaptive_fl":
            selected, stats = self._adaptive_fl(
                candidates, iri, k, history, query
            )

        else:
            # Fallback to IRI-based set selection (true set selection)
            selected, stats = self.iri_based_fl.solve(candidates, iri, k, history, query=query)

        # Compute final scores using rigorous objective
        final_scores = self.objective_fn.compute(selected, iri, history, verbose=True)

        time_taken = time.time() - start_time

        return SetSelectionResult(
            selected_documents=list(selected),
            objective_score=final_scores["total"],
            component_scores=final_scores,
            optimization_method=method,
            time_taken=time_taken,
            metadata={
                "num_candidates": len(candidates),
                "k": k,
                **stats
            }
        )

    def _select_method(
        self,
        candidates: List[Document],
        iri: IRI,
        k: int
    ) -> str:
        """
        Automatically select best optimization method based on problem characteristics
        """
        n = len(candidates)
        num_aspects = len(iri.entities) + len(iri.attributes) + len(iri.operations)
        num_modalities = len(iri.required_modalities) if iri.required_modalities else 1

        # Decision rules based on problem size and characteristics
        if n > 500:
            # Large scale: use clustering
            return "fl_clustered"

        elif n > 200 and k > 20:
            # Medium-large with many selections: adaptive
            return "adaptive_fl"

        elif num_modalities > 2 and num_aspects > 5:
            # Complex multi-aspect, multi-modal: hybrid
            return "hybrid"

        elif k >= 3 and k <= 10:
            # Standard QA (k=3-10): use IRI-based set selection
            # This is the RECOMMENDED method for HotpotQA, ASQA, etc.
            # Reason: True set selection based on information requirements (논문 SetR 모사)
            return "fl_iri_based"

        elif n < 100 and num_aspects > 3:
            # Small-medium with complex query: use rigorous FL
            return "fl_rigorous"

        else:
            # Fallback: IRI-based set selection (true set selection)
            return "fl_iri_based"

    def _hybrid_optimization(
        self,
        candidates: List[Document],
        iri: IRI,
        k: int,
        history: Optional[List[Document]] = None,
        query: Optional[str] = None
    ) -> Tuple[Set[Document], Dict]:
        """
        Hybrid approach: FL for initial selection, then refinement with diversity
        """
        # Phase 1: Use FL to get initial coverage-focused selection
        k_initial = min(k * 2, len(candidates))  # Select more initially
        initial_selected, fl_stats = self.fl_solver.solve(
            candidates, iri, k_initial, history, query=query
        )

        # Phase 2: Refine selection for diversity using DPP-style scoring
        refined = self._diversity_refinement(
            list(initial_selected), k, iri
        )

        stats = {
            "method": "hybrid",
            "initial_selection": len(initial_selected),
            "final_selection": len(refined),
            **fl_stats
        }

        return refined, stats

    def _diversity_refinement(
        self,
        initial_docs: List[Document],
        k: int,
        iri: IRI
    ) -> Set[Document]:
        """
        Refine selection to maximize diversity while maintaining coverage
        """
        if len(initial_docs) <= k:
            return set(initial_docs)

        # Build similarity matrix
        n = len(initial_docs)
        similarity = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                if i == j:
                    similarity[i, j] = 1.0
                elif initial_docs[i].embedding is not None and initial_docs[j].embedding is not None:
                    sim = np.dot(initial_docs[i].embedding, initial_docs[j].embedding)
                    similarity[i, j] = max(0, sim)
                else:
                    similarity[i, j] = 0.5

        # Greedy selection maximizing diversity
        selected_indices = []
        remaining = list(range(n))

        # First document: best coverage score
        coverage_scores = [
            self._estimate_coverage(initial_docs[i], iri)
            for i in range(n)
        ]
        first_idx = np.argmax(coverage_scores)
        selected_indices.append(first_idx)
        remaining.remove(first_idx)

        # Subsequent documents: balance coverage and diversity
        while len(selected_indices) < k and remaining:
            best_idx = None
            best_score = -float('inf')

            for idx in remaining:
                # Coverage component
                cov_score = coverage_scores[idx]

                # Diversity component (min similarity to selected)
                min_sim = min(
                    similarity[idx, s_idx]
                    for s_idx in selected_indices
                )
                div_score = 1 - min_sim

                # Combined score
                score = 0.6 * cov_score + 0.4 * div_score

                if score > best_score:
                    best_score = score
                    best_idx = idx

            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining.remove(best_idx)

        return {initial_docs[i] for i in selected_indices}

    def _estimate_coverage(self, doc: Document, iri: IRI) -> float:
        """
        Quick coverage estimation for a single document
        """
        score = 0.0

        # Check entity coverage
        if doc.modality.value == "text":
            content_lower = doc.content.lower()
            for entity in iri.entities:
                if entity.lower() in content_lower:
                    score += 1.0

            for attr in iri.attributes:
                if attr.lower() in content_lower:
                    score += 0.8

        # Modality match
        if iri.required_modalities and doc.modality.value in iri.required_modalities:
            score += 0.5

        # Normalize
        max_score = len(iri.entities) + 0.8 * len(iri.attributes) + 0.5
        return score / max_score if max_score > 0 else 0.0

    def _adaptive_fl(
        self,
        candidates: List[Document],
        iri: IRI,
        k: int,
        history: Optional[List[Document]] = None,
        query: Optional[str] = None
    ) -> Tuple[Set[Document], Dict]:
        """
        Adaptive FL that adjusts parameters based on intermediate results
        """
        # Start with standard parameters
        self.fl_solver.connection_threshold = 0.3
        self.fl_solver.alpha = 0.9

        # Initial solution
        selected, stats = self.fl_solver.solve(candidates, iri, k, history, query=query)

        # Check coverage quality
        coverage = stats.get("coverage", 0)

        if coverage < 0.5:
            # Poor coverage: relax constraints and retry
            logger.debug("Low coverage detected, adjusting parameters")

            self.fl_solver.connection_threshold = 0.2  # Lower threshold
            self.fl_solver.alpha = 0.5  # Less redundancy penalty

            selected, stats = self.fl_solver.solve(candidates, iri, k, history, query=query)
            stats["adaptive_adjustment"] = "relaxed_constraints"

        elif coverage > 0.9:
            # Very high coverage: can focus more on diversity
            logger.debug("High coverage achieved, optimizing for diversity")

            # Use hybrid approach for diversity
            selected, hybrid_stats = self._hybrid_optimization(
                candidates, iri, k, history, query
            )
            stats.update(hybrid_stats)
            stats["adaptive_adjustment"] = "diversity_focus"

        return selected, stats

    def batch_optimize(
        self,
        queries: List[Tuple[List[Document], IRI, int]],
        shared_history: Optional[List[Document]] = None
    ) -> List[SetSelectionResult]:
        """
        Optimize multiple queries in batch (can share computation)
        """
        results = []

        # Pre-compute shared structures if beneficial
        all_docs = set()
        for docs, _, _ in queries:
            all_docs.update(docs)

        # Could pre-compute embeddings, similarities, etc.

        for candidates, iri, k in queries:
            result = self.optimize(candidates, iri, shared_history, k)
            results.append(result)

        return results

    def explain_selection(
        self,
        result: SetSelectionResult,
        iri: IRI
    ) -> Dict[str, Any]:
        """
        Explain why documents were selected
        """
        explanations = {
            "method_used": result.optimization_method,
            "objective_score": result.objective_score,
            "component_contributions": result.component_scores,
            "document_roles": []
        }

        for doc in result.selected_documents:
            role = {
                "doc_id": doc.doc_id,
                "modality": doc.modality.value,
                "covers_entities": [],
                "covers_attributes": [],
                "contribution": "unknown"
            }

            # Analyze what this document covers
            if doc.modality.value == "text":
                content_lower = doc.content.lower()
                role["covers_entities"] = [
                    e for e in iri.entities
                    if e.lower() in content_lower
                ]
                role["covers_attributes"] = [
                    a for a in iri.attributes
                    if a.lower() in content_lower
                ]

            # Determine main contribution
            if role["covers_entities"]:
                role["contribution"] = "entity_coverage"
            elif doc.modality.value in ["chart", "table"]:
                role["contribution"] = "visual_information"
            else:
                role["contribution"] = "supporting_context"

            explanations["document_roles"].append(role)

        return explanations