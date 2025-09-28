"""
Fixed configuration for optimization algorithms
Extends existing config with required parameters
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class OptimizationConfig:
    """Enhanced configuration for document selection optimization"""

    # Core parameters (compatible with existing config.py)
    objective_weights: Dict[str, float] = field(default_factory=lambda: {
        'coverage': 0.3,
        'redundancy': 0.2,
        'history': 0.2,
        'modality': 0.2,
        'cost': 0.1
    })
    final_select_k: int = 5
    optimization_method: str = "greedy"  # greedy, two_opt, dpp
    max_iterations: int = 100
    early_stopping: bool = True

    # Additional parameters for unified optimizer
    algorithm: str = "fl_greedy"  # fl_greedy, fl_rigorous, fl_clustered, hybrid, adaptive
    epsilon: float = 0.3  # Exploration vs exploitation tradeoff
    lambda_param: float = 0.5  # Regularization parameter

    # Diversity and relevance weights
    diversity_weight: float = 0.4
    relevance_weight: float = 0.6

    # FL-specific parameters
    use_lazy_evaluation: bool = True
    connection_threshold: float = 0.2  # Min similarity to consider connection
    capacity_factor: float = 3.0  # How many aspects a doc can cover

    # Advanced FL parameters
    sigma: float = 0.5  # RBF kernel bandwidth
    alpha: float = 0.9  # Decay factor for redundancy
    beta: float = 2.0  # Concavity parameter

    # Clustering parameters (for fl_clustered)
    num_clusters: int = 5
    clustering_method: str = "kmeans"  # kmeans, spectral, dbscan

    # Adaptive parameters
    adaptive_threshold: float = 0.7
    min_coverage_per_aspect: float = 0.3

    # DPP parameters (for diversity)
    dpp_lambda: float = 0.5
    kernel_type: str = "rbf"  # rbf, linear, polynomial

    # Performance parameters
    max_candidates: int = 100  # Max documents to consider
    batch_size: int = 20  # Batch processing size
    use_gpu: bool = False  # Use GPU for similarity computation

    # Debug and logging
    verbose: bool = False
    log_scores: bool = True
    debug_mode: bool = False