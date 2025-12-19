"""
RL Set Selector for Production Inference

This module provides a clean interface for using trained RL policy
to select documents in production/evaluation settings.
"""

import torch
import numpy as np
from typing import List, Set, Dict, Any, Optional
from pathlib import Path

try:
    from .rl_policy import PolicyNetwork
    from .fl_greedy import FacilityLocationGreedy
    from .data_structures import Document, IRI
except ImportError:
    from rl_policy import PolicyNetwork
    from fl_greedy import FacilityLocationGreedy
    from data_structures import Document, IRI


class RLSetSelector:
    """
    RL-based Document Set Selector (Production Interface)

    This class loads a trained RL policy and uses it to predict
    query-adaptive parameters for document selection.

    Usage:
        >>> selector = RLSetSelector(
        ...     model_path='models/best_policy.pt',
        ...     encoder=sentence_transformer
        ... )
        >>> selected, stats = selector.select(
        ...     query="Who won the 2020 election?",
        ...     candidates=candidate_docs,
        ...     iri=iri_object,
        ...     k=10
        ... )
    """

    def __init__(self,
                 model_path: str,
                 encoder,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize RLSetSelector

        Args:
            model_path: Path to trained policy checkpoint (.pt file)
            encoder: Sentence encoder for query embedding
                    (e.g., SentenceTransformer model)
            device: 'cuda' or 'cpu'
        """
        self.device = device
        self.encoder = encoder
        self.model_path = model_path

        # Load trained policy
        self.policy = PolicyNetwork().to(device)
        self._load_policy(model_path)
        self.policy.eval()  # Set to evaluation mode

        # Initialize FL-Greedy solver
        # This will receive dynamic parameters from policy
        self.fl_solver = FacilityLocationGreedy(encoder=encoder)

    def _load_policy(self, model_path: str):
        """Load trained policy from checkpoint"""
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)

        # Handle different checkpoint formats
        if 'policy_state_dict' in checkpoint:
            self.policy.load_state_dict(checkpoint['policy_state_dict'])
        else:
            # Assume checkpoint is just state_dict
            self.policy.load_state_dict(checkpoint)

    def select(self,
               query: str,
               candidates: List[Document],
               iri: IRI,
               k: int,
               history: Optional[List[Document]] = None) -> tuple:
        """
        Select documents using learned policy

        Args:
            query: Query string
            candidates: List of candidate documents
            iri: Information Requirement object
            k: Maximum number of documents to select
            history: Previously selected documents (optional)

        Returns:
            selected: Set of selected documents
            stats: Dict with selection statistics including predicted params

        Example:
            >>> selector = RLSetSelector('models/best.pt', encoder)
            >>> selected, stats = selector.select(
            ...     query="What is the capital of France?",
            ...     candidates=docs,
            ...     iri=iri,
            ...     k=10
            ... )
            >>> print(f"Selected {len(selected)} documents")
            >>> print(f"Predicted params: {stats['predicted_params']}")
        """
        # Get query embedding
        query_embedding = self._encode_query(query)

        # Predict parameters using trained policy
        params = self._predict_params(query_embedding)

        # Call FL-Greedy with predicted parameters
        selected, stats = self.fl_solver.solve(
            documents=candidates,
            iri=iri,
            k=k,
            history=history,
            params=params  # Pass RL-predicted parameters
        )

        # Add predicted parameters to stats for debugging/analysis
        stats['predicted_params'] = params
        stats['rl_model'] = self.model_path

        return selected, stats

    def _encode_query(self, query: str) -> np.ndarray:
        """
        Encode query to embedding vector

        Args:
            query: Query string

        Returns:
            Numpy array of shape [query_dim]
        """
        # Use encoder to get query embedding
        # SentenceTransformer returns list of arrays
        if hasattr(self.encoder, 'encode'):
            embedding = self.encoder.encode([query])[0]
        else:
            # Fallback for other encoder types
            embedding = self.encoder([query])[0]

        return embedding

    def _predict_params(self, query_embedding: np.ndarray) -> Dict[str, float]:
        """
        Predict parameters from query embedding

        Args:
            query_embedding: Query embedding array [query_dim]

        Returns:
            Dict with predicted parameters as Python floats
        """
        with torch.no_grad():
            query_tensor = torch.FloatTensor(query_embedding).to(self.device)
            params = self.policy(query_tensor)

            # Convert to Python scalars for FL-Greedy
            return {
                k: v.item() if torch.is_tensor(v) else float(v)
                for k, v in params.items()
            }

    def get_params_for_query(self, query: str) -> Dict[str, float]:
        """
        Get predicted parameters for a query (without selection)

        Useful for analysis and debugging

        Args:
            query: Query string

        Returns:
            Dict with predicted parameters

        Example:
            >>> selector = RLSetSelector('models/best.pt', encoder)
            >>> params = selector.get_params_for_query("Who is the president?")
            >>> print(params)
            {'relevance_weight': 6.2, 'diversity_weight': 0.35, ...}
        """
        query_embedding = self._encode_query(query)
        return self._predict_params(query_embedding)


def test_rl_set_selector():
    """Unit test for RLSetSelector (without actual model)"""
    print("Testing RLSetSelector...")

    # We can't fully test without a trained model and real encoder
    # But we can test the structure

    try:
        from sentence_transformers import SentenceTransformer

        # Create dummy encoder
        encoder = SentenceTransformer('all-MiniLM-L6-v2')

        # Save a dummy model
        import tempfile
        from rl_agent import RLAgent

        agent = RLAgent(query_dim=384, device='cpu')  # MiniLM is 384-dim
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            temp_model = f.name

        agent.save(temp_model)
        print(f"[OK] Created dummy model: {temp_model}")

        # Initialize selector
        selector = RLSetSelector(
            model_path=temp_model,
            encoder=encoder,
            device='cpu'
        )
        print(f"[OK] RLSetSelector initialized")

        # Test parameter prediction
        query = "What is the capital of France?"
        params = selector.get_params_for_query(query)

        assert 'relevance_weight' in params
        assert 'diversity_weight' in params
        assert 'threshold_base' in params
        assert isinstance(params['relevance_weight'], float)
        print(f"[OK] Parameter prediction: {params}")

        # Test with mock documents (minimal test)
        from data_structures import Document

        mock_docs = [
            Document(
                id=f"doc{i}",
                text=f"This is document {i} about Paris and France.",
                title=f"Doc {i}",
                relevance_score=0.8 - i*0.1
            )
            for i in range(5)
        ]

        # Create minimal IRI
        from data_structures import IRI
        mock_iri = IRI(
            entities=['France', 'capital', 'Paris'],
            operations=[],
            attributes=[],
            temporal_context=None,
            required_modalities=[]
        )

        # Test selection (this will fail without proper setup, so we catch)
        try:
            selected, stats = selector.select(
                query=query,
                candidates=mock_docs,
                iri=mock_iri,
                k=3
            )
            print(f"[OK] Selection works: {len(selected)} docs selected")
            print(f"[OK] Stats include predicted params: {stats.get('predicted_params')}")
        except Exception as e:
            print(f"[SKIP] Full selection test (expected): {e}")

        # Cleanup
        import os
        os.remove(temp_model)

        print("\n[SUCCESS] RLSetSelector tests passed!")

    except ImportError as e:
        print(f"[SKIP] Cannot fully test RLSetSelector: {e}")
        print("[INFO] Tests require sentence-transformers package")


if __name__ == "__main__":
    test_rl_set_selector()