"""
Theoretically Grounded Set Optimization Algorithms
With formal approximation guarantees and complexity analysis
"""

import numpy as np
import heapq
import time
from typing import List, Set, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from loguru import logger
import math

from .data_structures import Document, IRI, SetSelectionResult
from .objective_function_v2 import RigorousObjectiveFunction
from .config import OptimizationConfig


@dataclass
class MarginalGainEntry:
    """Entry for priority queue in lazy greedy"""
    document: Document
    gain: float
    iteration: int

    def __lt__(self, other):
        return self.gain > other.gain  # Max heap


class TheoreticalOptimizer:
    """
    Optimization algorithms with theoretical guarantees
    """

    def __init__(self, objective_fn: RigorousObjectiveFunction, config: OptimizationConfig):
        self.objective = objective_fn
        self.config = config
        self.random_state = np.random.RandomState(42)

        # Check if objective is submodular for guarantee
        self.is_submodular, self.submodular_msg = objective_fn.is_submodular()

        logger.info(f"Theoretical Optimizer initialized")
        logger.info(f"Submodular: {self.is_submodular} - {self.submodular_msg}")

    def optimize(
        self,
        candidates: List[Document],
        Q: IRI,  # Query
        H: Optional[List[Document]] = None,  # History
        k: Optional[int] = None
    ) -> SetSelectionResult:
        """
        Main optimization with method selection based on problem properties
        """
        if k is None:
            k = self.config.final_select_k

        n = len(candidates)
        logger.info(f"Optimizing: n={n}, k={k}, method={self.config.optimization_method}")

        start_time = time.time()

        # Choose algorithm based on problem size and properties
        if self.config.optimization_method == "lazy_greedy":
            selected, stats = self.lazy_greedy(candidates, k, Q, H)
        elif self.config.optimization_method == "stochastic_greedy":
            selected, stats = self.stochastic_greedy(candidates, k, Q, H)
        elif self.config.optimization_method == "constraint_aware":
            selected, stats = self.constraint_aware_greedy(candidates, k, Q, H)
        elif self.config.optimization_method == "local_search":
            initial, _ = self.lazy_greedy(candidates, k, Q, H)
            selected, stats = self.local_search_pp(initial, candidates, Q, H)
        else:  # Default to standard greedy
            selected, stats = self.standard_greedy(candidates, k, Q, H)

        # Compute final scores
        final_scores = self.objective.compute(selected, Q, H, verbose=True)

        time_taken = time.time() - start_time

        # Compute approximation ratio if submodular
        approx_ratio = None
        if self.is_submodular:
            approx_ratio = self._compute_approximation_ratio(
                selected, candidates, k, Q, H
            )

        result = SetSelectionResult(
            selected_documents=list(selected),
            objective_score=final_scores["total"],
            component_scores=final_scores,
            optimization_method=self.config.optimization_method,
            time_taken=time_taken,
            metadata={
                "num_candidates": n,
                "k": k,
                "iterations": stats.get("iterations", 0),
                "oracle_calls": stats.get("oracle_calls", 0),
                "approximation_ratio": approx_ratio,
                "theoretical_guarantee": "1-1/e ≈ 0.632" if self.is_submodular else "None"
            }
        )

        logger.info(
            f"Optimization complete: score={result.objective_score:.3f}, "
            f"time={time_taken:.2f}s, oracle_calls={stats.get('oracle_calls', 0)}"
        )

        return result

    def standard_greedy(
        self,
        V: List[Document],  # Ground set
        k: int,
        Q: IRI,
        H: Optional[List[Document]] = None
    ) -> Tuple[Set[Document], Dict]:
        """
        Standard greedy algorithm (Algorithm 1 from Nemhauser et al. 1978)

        Guarantee: (1-1/e)-approximation for monotone submodular functions
        Complexity: O(nk) oracle calls
        """
        S = set()
        stats = {"iterations": 0, "oracle_calls": 0}

        for i in range(k):
            best_elem = None
            best_gain = -float('inf')

            # Find element with maximum marginal gain
            for v in V:
                if v not in S:
                    gain = self.objective.marginal_gain(S, v, Q, H)
                    stats["oracle_calls"] += 2  # Two function evaluations

                    if gain > best_gain:
                        best_gain = gain
                        best_elem = v

            # Add best element if positive gain
            if best_elem and (not self.config.early_stopping or best_gain > 0):
                S.add(best_elem)
                logger.debug(f"Iteration {i}: added {best_elem.doc_id}, gain={best_gain:.3f}")
            else:
                logger.debug(f"Early stopping at iteration {i}")
                break

            stats["iterations"] += 1

        return S, stats

    def lazy_greedy(
        self,
        V: List[Document],
        k: int,
        Q: IRI,
        H: Optional[List[Document]] = None
    ) -> Tuple[Set[Document], Dict]:
        """
        Lazy greedy with priority queue (Minoux 1978, Leskovec et al. 2007)

        Key insight: Submodularity implies marginal gains decrease,
        so we can avoid recomputing all gains each iteration.

        Complexity: Often O(n log n) in practice vs O(nk) for standard
        """
        S = set()
        stats = {"iterations": 0, "oracle_calls": 0}

        # Initialize priority queue with all elements
        pq = []
        for v in V:
            gain = self.objective.marginal_gain(S, v, Q, H)
            heapq.heappush(pq, MarginalGainEntry(v, -gain, 0))  # Negative for max heap
            stats["oracle_calls"] += 2

        for i in range(k):
            # Lazy evaluation: recompute gains only when necessary
            while pq:
                entry = heapq.heappop(pq)
                entry.gain = -entry.gain  # Convert back to positive

                # Check if gain is up-to-date
                if entry.iteration == i:
                    # This is current, use it
                    if not self.config.early_stopping or entry.gain > 0:
                        S.add(entry.document)
                        logger.debug(
                            f"Lazy iteration {i}: added {entry.document.doc_id}, "
                            f"gain={entry.gain:.3f}"
                        )
                        stats["iterations"] += 1
                        break
                    else:
                        logger.debug(f"Early stopping at iteration {i}")
                        break
                else:
                    # Recompute gain for current S
                    if entry.document not in S:
                        new_gain = self.objective.marginal_gain(S, entry.document, Q, H)
                        stats["oracle_calls"] += 2

                        # Re-insert with updated gain
                        heapq.heappush(pq, MarginalGainEntry(
                            entry.document, -new_gain, i
                        ))

            if not pq:
                break

        return S, stats

    def stochastic_greedy(
        self,
        V: List[Document],
        k: int,
        Q: IRI,
        H: Optional[List[Document]] = None,
        epsilon: float = 0.1
    ) -> Tuple[Set[Document], Dict]:
        """
        Stochastic Greedy (Mirzasoleiman et al. 2015)

        Samples a subset of size (n/k)log(1/ε) at each iteration
        Guarantee: (1-1/e-ε)-approximation with high probability
        Complexity: O(n log(1/ε)) instead of O(nk)
        """
        S = set()
        stats = {"iterations": 0, "oracle_calls": 0}

        remaining = set(V)
        sample_size = max(1, int((len(V) / k) * np.log(1 / epsilon)))

        logger.debug(f"Stochastic greedy with sample size: {sample_size}")

        for i in range(k):
            # Sample subset
            available = list(remaining)
            if len(available) <= sample_size:
                sample = available
            else:
                sample = self.random_state.choice(
                    available, size=sample_size, replace=False
                )

            # Find best in sample
            best_elem = None
            best_gain = -float('inf')

            for v in sample:
                gain = self.objective.marginal_gain(S, v, Q, H)
                stats["oracle_calls"] += 2

                if gain > best_gain:
                    best_gain = gain
                    best_elem = v

            # Add best element
            if best_elem and (not self.config.early_stopping or best_gain > 0):
                S.add(best_elem)
                remaining.remove(best_elem)
                logger.debug(
                    f"Stochastic iteration {i}: added {best_elem.doc_id}, "
                    f"gain={best_gain:.3f}"
                )
            else:
                break

            stats["iterations"] += 1

        return S, stats

    def constraint_aware_greedy(
        self,
        V: List[Document],
        k: int,
        Q: IRI,
        H: Optional[List[Document]] = None
    ) -> Tuple[Set[Document], Dict]:
        """
        Constraint-aware greedy considering multiple constraints

        Handles:
        - Cardinality constraint: |S| ≤ k
        - Modality constraint: must include required modalities
        - Cost constraint: total cost ≤ budget
        """
        S = set()
        stats = {"iterations": 0, "oracle_calls": 0}

        # Track constraints
        required_modalities = set(Q.required_modalities) if Q.required_modalities else {"text"}
        covered_modalities = set()
        total_cost = 0.0
        budget = 20.0  # From knapsack_cost

        # First pass: ensure modality coverage
        for modality in required_modalities:
            if modality not in covered_modalities:
                # Find best document with this modality
                best_doc = None
                best_gain = -float('inf')

                for v in V:
                    if v not in S and v.modality.value == modality:
                        gain = self.objective.marginal_gain(S, v, Q, H)
                        stats["oracle_calls"] += 2

                        if gain > best_gain:
                            best_gain = gain
                            best_doc = v

                if best_doc:
                    S.add(best_doc)
                    covered_modalities.add(modality)
                    total_cost += best_doc.get_token_count() / 100
                    logger.debug(f"Added for modality {modality}: {best_doc.doc_id}")

        # Second pass: standard greedy for remaining slots
        while len(S) < k:
            best_elem = None
            best_ratio = -float('inf')  # gain/cost ratio

            for v in V:
                if v not in S:
                    cost = v.get_token_count() / 100
                    if total_cost + cost <= budget:
                        gain = self.objective.marginal_gain(S, v, Q, H)
                        stats["oracle_calls"] += 2

                        # Use gain/cost ratio for knapsack-style selection
                        ratio = gain / (cost + 0.1)  # Avoid division by zero

                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_elem = v

            if best_elem and (not self.config.early_stopping or best_ratio > 0):
                S.add(best_elem)
                total_cost += best_elem.get_token_count() / 100
                logger.debug(
                    f"Constraint iteration {len(S)}: added {best_elem.doc_id}, "
                    f"ratio={best_ratio:.3f}"
                )
            else:
                break

            stats["iterations"] += 1

        return S, stats

    def local_search_pp(
        self,
        S_init: Set[Document],
        V: List[Document],
        Q: IRI,
        H: Optional[List[Document]] = None,
        max_swaps: int = 100
    ) -> Tuple[Set[Document], Dict]:
        """
        Local search with (p,p) swaps (Feige et al. 2007)

        Can escape local optima by swapping p elements at once.
        Here we use p=2 for efficiency.
        """
        S = S_init.copy()
        stats = {"iterations": 0, "oracle_calls": 0, "improvements": 0}

        current_score = self.objective.compute(S, Q, H)
        stats["oracle_calls"] += 1

        improved = True
        swaps = 0

        while improved and swaps < max_swaps:
            improved = False

            # Try (1,1) swaps
            for v_out in list(S):
                for v_in in V:
                    if v_in not in S:
                        S_new = S.copy()
                        S_new.remove(v_out)
                        S_new.add(v_in)

                        new_score = self.objective.compute(S_new, Q, H)
                        stats["oracle_calls"] += 1

                        if new_score > current_score:
                            S = S_new
                            current_score = new_score
                            improved = True
                            swaps += 1
                            stats["improvements"] += 1
                            logger.debug(
                                f"Swap {swaps}: {v_out.doc_id} → {v_in.doc_id}, "
                                f"score={new_score:.3f}"
                            )
                            break

                if improved:
                    break

            # If no (1,1) improvement, try (2,2) swaps
            if not improved and swaps < max_swaps - 10:  # Expensive, limit usage
                S_list = list(S)
                V_remaining = [v for v in V if v not in S]

                # Sample random pairs to avoid exponential combinations
                for _ in range(min(10, len(S_list) * len(V_remaining))):
                    if len(S_list) >= 2 and len(V_remaining) >= 2:
                        out_pair = self.random_state.choice(S_list, 2, replace=False)
                        in_pair = self.random_state.choice(V_remaining, 2, replace=False)

                        S_new = S.copy()
                        for v in out_pair:
                            S_new.remove(v)
                        for v in in_pair:
                            S_new.add(v)

                        new_score = self.objective.compute(S_new, Q, H)
                        stats["oracle_calls"] += 1

                        if new_score > current_score:
                            S = S_new
                            current_score = new_score
                            improved = True
                            swaps += 2
                            stats["improvements"] += 1
                            logger.debug(f"(2,2) swap improved: score={new_score:.3f}")
                            break

            stats["iterations"] += 1

        return S, stats

    def _compute_approximation_ratio(
        self,
        S: Set[Document],
        V: List[Document],
        k: int,
        Q: IRI,
        H: Optional[List[Document]]
    ) -> float:
        """
        Estimate approximation ratio by comparing to upper bound

        For submodular functions, the greedy solution is at least
        (1-1/e) ≈ 0.632 of optimal.
        """
        greedy_score = self.objective.compute(S, Q, H)

        # Upper bound: sum of k largest singleton values (supermodular bound)
        singleton_values = []
        for v in V:
            value = self.objective.compute({v}, Q, H)
            singleton_values.append(value)

        singleton_values.sort(reverse=True)
        upper_bound = sum(singleton_values[:k])

        if upper_bound > 0:
            ratio = greedy_score / upper_bound
            return min(1.0, ratio)  # Can't exceed 1.0

        return 1.0

    def theoretical_analysis(self) -> Dict[str, Any]:
        """
        Provide theoretical analysis of the algorithms
        """
        return {
            "algorithms": {
                "standard_greedy": {
                    "guarantee": "1-1/e ≈ 0.632 for monotone submodular",
                    "complexity": "O(nk) function evaluations",
                    "space": "O(k)"
                },
                "lazy_greedy": {
                    "guarantee": "Same as standard greedy",
                    "complexity": "O(n log n) typical, O(nk) worst case",
                    "space": "O(n) for priority queue"
                },
                "stochastic_greedy": {
                    "guarantee": "(1-1/e-ε) with high probability",
                    "complexity": "O(n log(1/ε))",
                    "space": "O(k)"
                },
                "constraint_aware": {
                    "guarantee": "1/2(1-1/e) for monotone submodular with knapsack",
                    "complexity": "O(n² log n) for multiple constraints",
                    "space": "O(k)"
                },
                "local_search": {
                    "guarantee": "1/2 + ε for (p,p)-swaps",
                    "complexity": "O(n^p k^p) for p-swaps",
                    "space": "O(k)"
                }
            },
            "function_properties": {
                "submodular": self.is_submodular,
                "monotone": self.objective.lambda_weights['coverage'] > 0.5,
                "non_negative": True
            },
            "practical_recommendations": {
                "small_k": "Use standard or lazy greedy",
                "large_n": "Use stochastic greedy",
                "constraints": "Use constraint-aware greedy",
                "quality_critical": "Use greedy + local search"
            }
        }