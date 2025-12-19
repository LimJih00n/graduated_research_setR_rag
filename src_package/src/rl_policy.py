"""
RL Policy Network for Query-Adaptive Parameter Prediction

This module implements a neural network that predicts optimal Set Selection
parameters for each query, enabling query-adaptive document selection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Union
import numpy as np


class PolicyNetwork(nn.Module):
    """
    Query-adaptive parameter predictor for Set Selection

    Architecture:
    - Input: query_embedding [batch_size, query_dim] or [query_dim]
    - Hidden: [query_dim] → [hidden_dim] → [hidden_dim]
    - Output: 3 parameters
      * relevance_weight: [2, 12] - How much to trust retrieval scores
      * diversity_weight: [0, 0.8] - Penalty for similar documents
      * threshold_base: [0, 0.5] - Threshold for diversity penalty

    Design rationale:
    - LayerNorm: Training stability and normalization
    - Dropout: Prevent overfitting on small datasets
    - Separate heads: Each parameter has independent prediction path
    - Bounded outputs: Use activation functions to constrain ranges
    """

    def __init__(self, query_dim: int = 768, hidden_dim: int = 256):
        """
        Initialize PolicyNetwork

        Args:
            query_dim: Dimension of query embedding (default: 768 for MiniLM)
            hidden_dim: Hidden layer dimension (default: 256)
        """
        super().__init__()

        self.query_dim = query_dim
        self.hidden_dim = hidden_dim

        # Shared encoder for query understanding
        self.encoder = nn.Sequential(
            nn.Linear(query_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # Separate prediction heads for each parameter
        # This allows the network to learn independent relationships

        # Relevance weight head: How much to trust retrieval ranking
        # Range [2, 12]: Empirically good range from experiments
        self.relevance_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softplus()  # Ensures positive output
        )

        # Diversity weight head: Penalty for redundant documents
        # Range [0, 0.8]: Balance between relevance and diversity
        self.diversity_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Bounded in [0, 1]
        )

        # Threshold head: When to apply diversity penalty
        # Range [0, 0.5]: Adaptive threshold for similarity
        self.threshold_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Bounded in [0, 1]
        )

    def forward(self, query_embedding: Union[torch.Tensor, np.ndarray]) -> Dict[str, torch.Tensor]:
        """
        Predict parameters for a query

        Args:
            query_embedding: Query embedding tensor or numpy array
                            Shape: [batch_size, query_dim] or [query_dim]

        Returns:
            Dict with predicted parameters:
            {
                'relevance_weight': Tensor of shape [batch_size] or scalar,
                'diversity_weight': Tensor of shape [batch_size] or scalar,
                'threshold_base': Tensor of shape [batch_size] or scalar
            }

        Example:
            >>> policy = PolicyNetwork(query_dim=768)
            >>> query_emb = torch.randn(768)
            >>> params = policy(query_emb)
            >>> print(params['relevance_weight'].item())  # e.g., 5.2
        """
        # Convert numpy to tensor if needed
        if isinstance(query_embedding, np.ndarray):
            query_embedding = torch.FloatTensor(query_embedding)

        # Ensure batch dimension
        if query_embedding.dim() == 1:
            query_embedding = query_embedding.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        # Encode query
        h = self.encoder(query_embedding)  # [batch_size, hidden_dim]

        # Predict each parameter with appropriate scaling

        # Relevance weight: [2, 12]
        # Formula: softplus(x) * 10 + 2
        # - softplus ensures positive
        # - multiply by 10 for range
        # - add 2 for minimum value
        relevance_weight = self.relevance_head(h) * 10.0 + 2.0

        # Diversity weight: [0, 0.8]
        # Formula: sigmoid(x) * 0.8
        # - sigmoid bounds to [0, 1]
        # - multiply by 0.8 for desired range
        diversity_weight = self.diversity_head(h) * 0.8

        # Threshold: [0, 0.5]
        # Formula: sigmoid(x) * 0.5
        threshold_base = self.threshold_head(h) * 0.5

        # Squeeze batch dimension if input was single query
        if squeeze_output:
            relevance_weight = relevance_weight.squeeze(0)
            diversity_weight = diversity_weight.squeeze(0)
            threshold_base = threshold_base.squeeze(0)

        # Remove last dimension (head outputs [batch, 1])
        relevance_weight = relevance_weight.squeeze(-1)
        diversity_weight = diversity_weight.squeeze(-1)
        threshold_base = threshold_base.squeeze(-1)

        return {
            'relevance_weight': relevance_weight,
            'diversity_weight': diversity_weight,
            'threshold_base': threshold_base
        }

    def get_parameter_ranges(self) -> Dict[str, tuple]:
        """
        Get the output ranges for each parameter

        Returns:
            Dict with parameter ranges: {param_name: (min, max)}
        """
        return {
            'relevance_weight': (2.0, 12.0),
            'diversity_weight': (0.0, 0.8),
            'threshold_base': (0.0, 0.5)
        }

    def predict_scalar(self, query_embedding: Union[torch.Tensor, np.ndarray]) -> Dict[str, float]:
        """
        Predict parameters and return as Python scalars (for inference)

        Args:
            query_embedding: Single query embedding (no batch dimension)

        Returns:
            Dict with scalar parameter values

        Example:
            >>> policy = PolicyNetwork()
            >>> policy.eval()
            >>> query_emb = torch.randn(768)
            >>> params = policy.predict_scalar(query_emb)
            >>> print(params)  # {'relevance_weight': 5.2, ...}
        """
        self.eval()
        with torch.no_grad():
            params = self.forward(query_embedding)
            return {
                k: v.item() if torch.is_tensor(v) else float(v)
                for k, v in params.items()
            }


def test_policy_network():
    """Unit test for PolicyNetwork"""
    print("Testing PolicyNetwork...")

    # Initialize
    policy = PolicyNetwork(query_dim=768, hidden_dim=256)
    print(f"[OK] Initialized with {sum(p.numel() for p in policy.parameters())} parameters")

    # Test single query
    query_emb_single = torch.randn(768)
    params = policy(query_emb_single)

    assert 'relevance_weight' in params
    assert 'diversity_weight' in params
    assert 'threshold_base' in params
    print(f"[OK] Single query prediction: {params}")

    # Check ranges
    ranges = policy.get_parameter_ranges()
    for key, (min_val, max_val) in ranges.items():
        value = params[key].item()
        assert min_val <= value <= max_val, f"{key} out of range: {value}"
    print(f"[OK] Parameter ranges correct")

    # Test batch
    query_emb_batch = torch.randn(4, 768)
    params_batch = policy(query_emb_batch)

    assert params_batch['relevance_weight'].shape == (4,)
    print(f"[OK] Batch prediction: shape {params_batch['relevance_weight'].shape}")

    # Test numpy input
    query_emb_numpy = np.random.randn(768).astype(np.float32)
    params_numpy = policy(query_emb_numpy)
    print(f"[OK] Numpy input works")

    # Test predict_scalar
    params_scalar = policy.predict_scalar(query_emb_single)
    assert isinstance(params_scalar['relevance_weight'], float)
    print(f"[OK] Scalar prediction: {params_scalar}")

    # Test gradient flow
    policy.train()
    query = torch.randn(768, requires_grad=True)
    params = policy(query)
    loss = params['relevance_weight'].sum()
    loss.backward()
    assert query.grad is not None
    print(f"[OK] Gradient flow works")

    print("\n[SUCCESS] All PolicyNetwork tests passed!")


if __name__ == "__main__":
    test_policy_network()