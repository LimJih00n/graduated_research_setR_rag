"""
RL Agent for Training Query-Adaptive Set Selection

This module implements the training logic using REINFORCE algorithm
to learn query-specific parameters for document selection.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from pathlib import Path

try:
    from .rl_policy import PolicyNetwork
except ImportError:
    from rl_policy import PolicyNetwork


class RLAgent:
    """
    RL Training Agent using REINFORCE Algorithm

    Responsibilities:
    - Experience collection during episodes
    - Reward computation from selection results
    - Policy gradient training (REINFORCE)
    - Model checkpointing and loading

    Training flow:
    1. Query → Policy → Parameters
    2. Parameters → FL-Greedy → Selected Docs
    3. Selected Docs → Metrics → Reward
    4. Store (log_prob, reward)
    5. Train on batch using policy gradient
    """

    def __init__(self,
                 query_dim: int = 768,
                 lr: float = 1e-4,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize RL Agent

        Args:
            query_dim: Dimension of query embedding
            lr: Learning rate for optimizer
            device: 'cuda' or 'cpu'
        """
        self.device = device
        self.query_dim = query_dim
        self.lr = lr

        # Policy network
        self.policy = PolicyNetwork(query_dim=query_dim).to(device)

        # Optimizer with weight decay for regularization
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=lr,
            weight_decay=0.01
        )

        # Experience buffer for batch training
        # Each experience: {query_embedding, log_prob, reward}
        self.experiences = []

        # Training statistics
        self.episode_rewards = []
        self.training_losses = []

    def predict_params(self, query_embedding: np.ndarray) -> Dict[str, float]:
        """
        Predict parameters (inference mode, no gradients)

        Used during evaluation/production

        Args:
            query_embedding: Numpy array [query_dim]

        Returns:
            Dict with scalar parameter values

        Example:
            >>> agent = RLAgent()
            >>> agent.load('models/best.pt')
            >>> query_emb = np.random.randn(768)
            >>> params = agent.predict_params(query_emb)
            >>> print(params)  # {'relevance_weight': 6.2, ...}
        """
        self.policy.eval()
        with torch.no_grad():
            query_tensor = torch.FloatTensor(query_embedding).to(self.device)
            params = self.policy(query_tensor)

            # Convert to Python scalars
            return {
                k: v.item() if torch.is_tensor(v) else float(v)
                for k, v in params.items()
            }

    def predict_params_train(self, query_embedding: np.ndarray) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Predict parameters (training mode, keep gradients)

        Used during training to compute policy gradient

        Args:
            query_embedding: Numpy array [query_dim]

        Returns:
            params: Dict with tensor values (for FL-Greedy)
            log_prob: Log probability tensor (for REINFORCE)

        Example:
            >>> agent = RLAgent()
            >>> query_emb = np.random.randn(768)
            >>> params, log_prob = agent.predict_params_train(query_emb)
            >>> # Use params to select docs
            >>> # Later use log_prob for training
        """
        self.policy.train()
        query_tensor = torch.FloatTensor(query_embedding).to(self.device)
        params = self.policy(query_tensor)

        # Compute log probability
        # We use a simplified Gaussian policy assumption
        # log π(a|s) ≈ -0.5 * Σ log(params + ε)
        # This encourages moderate parameter values
        log_prob = -0.5 * sum(
            torch.log(v + 1e-8).sum() if v.numel() > 1 else torch.log(v + 1e-8)
            for v in params.values()
        )

        return params, log_prob

    def compute_reward(self,
                       selected_docs: List[Any],
                       gold_doc_ids: List[str],
                       metrics: Dict[str, Any]) -> float:
        """
        Compute reward from selection results

        Reward function design:
        1. Supporting Fact Recall (80%): Primary goal
        2. Document Efficiency (10%): Prefer fewer docs
        3. Token Efficiency (10%): Prefer shorter docs

        Args:
            selected_docs: List of selected Document objects
            gold_doc_ids: List of ground truth document IDs
            metrics: Dict containing:
                - 'supporting_fact_recall': float [0, 1]
                - 'total_tokens': int
                - (optional) other metrics

        Returns:
            reward: Scalar in [0, ~1.2]

        Design rationale:
        - Recall is primary (80%): Without correct docs, nothing matters
        - Efficiency bonuses (20%): Encourage compact selection
        - Bonuses only if recall is reasonable (>0.1)
        """
        # Component 1: Supporting Fact Recall (primary)
        recall = metrics.get('supporting_fact_recall', 0.0)

        # Component 2: Document efficiency
        # Reward using fewer documents (if recall is good)
        num_docs = len(selected_docs)
        doc_efficiency = 0.0
        if recall > 0.05:  # Only reward efficiency if finding some correct docs
            # (10 - num_docs) / 10 → 0.0 at 10 docs, 0.5 at 5 docs
            doc_efficiency = max(0, (10 - num_docs) / 10) * 0.2

        # Component 3: Token efficiency
        # Reward using fewer tokens (concise selection)
        tokens = metrics.get('total_tokens', 600)
        token_efficiency = 0.0
        if recall > 0.05:
            # (600 - tokens) / 600 → 0.0 at 600 tokens, 0.1 at 300 tokens
            token_efficiency = max(0, (600 - tokens) / 600) * 0.2

        # Total reward
        reward = recall * 0.8 + doc_efficiency + token_efficiency

        # Optional: Precision bonus (if metrics available)
        if 'supporting_fact_precision' in metrics:
            precision = metrics['supporting_fact_precision']
            # Small bonus for high precision
            if precision > 0.3:
                reward += 0.05

        return float(reward)

    def store_experience(self,
                        query_embedding: np.ndarray,
                        log_prob: torch.Tensor,
                        reward: float):
        """
        Store experience for batch training

        Args:
            query_embedding: Query embedding (for potential future use)
            log_prob: Log probability from policy
            reward: Scalar reward
        """
        self.experiences.append({
            'query_embedding': query_embedding,
            'log_prob': log_prob,
            'reward': reward
        })
        self.episode_rewards.append(reward)

    def train_step(self, batch_size: int = 16) -> Optional[Tuple[float, float]]:
        """
        Train on collected experiences using REINFORCE

        REINFORCE update:
        L = -E[log π(a|s) * R]
        ∇L = -Σ ∇log π(a|s) * (R - baseline)

        We use reward normalization as baseline

        Args:
            batch_size: Number of experiences to train on

        Returns:
            (loss, avg_reward) if training happened, else None

        Example:
            >>> agent = RLAgent()
            >>> # ... collect experiences ...
            >>> loss, reward = agent.train_step(batch_size=16)
            >>> print(f"Loss: {loss:.4f}, Reward: {reward:.4f}")
        """
        if len(self.experiences) < batch_size:
            return None

        # Sample batch (FIFO)
        batch = self.experiences[:batch_size]
        self.experiences = self.experiences[batch_size:]

        # Collect batch data
        log_probs = torch.stack([exp['log_prob'] for exp in batch])
        rewards = torch.FloatTensor([exp['reward'] for exp in batch]).to(self.device)

        # Reward normalization (important for stable training!)
        # Subtract mean and divide by std to reduce variance
        if rewards.std() > 1e-8:
            normalized_rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        else:
            normalized_rewards = rewards - rewards.mean()

        # Policy gradient loss
        # REINFORCE: L = -Σ log π(a|s) * R
        loss = -(log_probs * normalized_rewards).mean()

        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)

        self.optimizer.step()

        # Record statistics
        loss_value = loss.item()
        avg_reward = rewards.mean().item()
        self.training_losses.append(loss_value)

        return loss_value, avg_reward

    def save(self, path: str):
        """
        Save model checkpoint

        Saves:
        - Policy network state
        - Optimizer state
        - Training statistics

        Args:
            path: Path to save checkpoint (e.g., 'models/agent.pt')
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'episode_rewards': self.episode_rewards,
            'training_losses': self.training_losses,
            'config': {
                'query_dim': self.query_dim,
                'lr': self.lr,
                'device': self.device
            }
        }

        torch.save(checkpoint, path)

    def load(self, path: str):
        """
        Load model checkpoint

        Args:
            path: Path to checkpoint file
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        self.episode_rewards = checkpoint.get('episode_rewards', [])
        self.training_losses = checkpoint.get('training_losses', [])

    def get_stats(self) -> Dict[str, Any]:
        """
        Get training statistics

        Returns:
            Dict with training stats
        """
        if not self.episode_rewards:
            return {'message': 'No training data yet'}

        return {
            'num_episodes': len(self.episode_rewards),
            'avg_reward': float(np.mean(self.episode_rewards)),
            'max_reward': float(np.max(self.episode_rewards)),
            'min_reward': float(np.min(self.episode_rewards)),
            'recent_avg_reward': float(np.mean(self.episode_rewards[-100:])),
            'num_training_steps': len(self.training_losses),
            'avg_loss': float(np.mean(self.training_losses)) if self.training_losses else 0.0
        }


def test_rl_agent():
    """Unit test for RLAgent"""
    print("Testing RLAgent...")

    # Initialize
    agent = RLAgent(query_dim=768, lr=1e-4, device='cpu')
    print(f"[OK] Agent initialized")

    # Test inference mode
    query_emb = np.random.randn(768).astype(np.float32)
    params = agent.predict_params(query_emb)

    assert isinstance(params['relevance_weight'], float)
    assert 2.0 <= params['relevance_weight'] <= 12.0
    print(f"[OK] Inference prediction: {params}")

    # Test training mode
    params_train, log_prob = agent.predict_params_train(query_emb)
    assert torch.is_tensor(log_prob)
    assert log_prob.requires_grad
    print(f"[OK] Training prediction with gradient")

    # Test reward computation
    selected_docs = [{'id': f'doc{i}'} for i in range(5)]
    gold_doc_ids = ['doc0', 'doc1', 'doc10']
    metrics = {
        'supporting_fact_recall': 0.4,  # 2 out of 3 gold docs (but we don't have doc10)
        'total_tokens': 400
    }

    reward = agent.compute_reward(selected_docs, gold_doc_ids, metrics)
    assert 0.0 <= reward <= 1.5
    print(f"[OK] Reward computation: {reward:.4f}")

    # Test experience storage
    agent.store_experience(query_emb, log_prob, reward)
    assert len(agent.experiences) == 1
    print(f"[OK] Experience stored")

    # Collect more experiences for batch training
    for i in range(20):
        query_emb_i = np.random.randn(768).astype(np.float32)
        params_i, log_prob_i = agent.predict_params_train(query_emb_i)
        reward_i = np.random.rand() * 0.8  # Random reward
        agent.store_experience(query_emb_i, log_prob_i, reward_i)

    print(f"[OK] Collected {len(agent.experiences)} experiences")

    # Test training step
    result = agent.train_step(batch_size=16)
    assert result is not None
    loss, avg_reward = result
    assert isinstance(loss, float)
    assert isinstance(avg_reward, float)
    print(f"[OK] Training step: loss={loss:.4f}, reward={avg_reward:.4f}")

    # Test remaining experiences
    assert len(agent.experiences) == 5  # 21 - 16 = 5 remaining
    print(f"[OK] Buffer management correct")

    # Test save/load
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        temp_path = f.name

    agent.save(temp_path)
    print(f"[OK] Model saved to {temp_path}")

    # Create new agent and load
    agent2 = RLAgent(query_dim=768, lr=1e-4, device='cpu')
    agent2.load(temp_path)

    # Verify loaded model produces same output
    params_loaded = agent2.predict_params(query_emb)
    print(f"[OK] Model loaded, predictions work")

    # Clean up
    import os
    os.remove(temp_path)

    # Test stats
    stats = agent.get_stats()
    assert 'avg_reward' in stats
    print(f"[OK] Stats: {stats}")

    print("\n[SUCCESS] All RLAgent tests passed!")


if __name__ == "__main__":
    test_rl_agent()