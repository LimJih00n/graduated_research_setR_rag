#!/usr/bin/env python3
"""
RL Set Selector Training Script

Train a policy network to predict query-adaptive parameters for document selection.

Usage:
    # Quick test
    python train_rl_selector.py --num_train 50 --num_epochs 2

    # Full training
    python train_rl_selector.py --num_train 1000 --num_epochs 10

    # With validation
    python train_rl_selector.py --num_train 1000 --num_val 100 --num_epochs 10
"""

import argparse
import json
import time
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Any

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)

# Core imports
from src.rl_agent import RLAgent
from src.iri_extractor_2025 import IRI2025Extractor
from src.fl_greedy import FacilityLocationGreedy
from src.data_structures import Document, IRI
from src.config import IRIConfig

# For search
from sentence_transformers import SentenceTransformer
import torch
from src.bm25_searcher_fast import FastBM25Searcher


class RLSetSelectorTrainer:
    """
    Trainer for RL-based Set Selector

    Pipeline:
    1. Load MuSiQue dataset
    2. For each query:
       - Search candidates (BM25)
       - Extract IRI
       - Predict params with RL
       - Select docs with FL-Greedy
       - Compute reward (supporting fact recall)
       - Store experience
    3. Train policy with REINFORCE
    4. Validate and save
    """

    def __init__(self,
                 query_dim: int = 384,  # MiniLM dimension
                 lr: float = 1e-4,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize trainer

        Args:
            query_dim: Query embedding dimension (384 for MiniLM)
            lr: Learning rate
            device: 'cuda' or 'cpu'
        """
        self.device = device
        logger.info(f"🖥️ Device: {device}")

        # RL Agent
        self.agent = RLAgent(query_dim=query_dim, lr=lr, device=device)
        logger.info(f"🤖 RL Agent initialized")

        # Encoder (for query embeddings)
        self.encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.encoder.to(device)
        logger.info(f"📝 Encoder loaded: all-MiniLM-L6-v2")

        # IRI Extractor
        iri_config = IRIConfig()
        iri_config.use_llm = False  # Fast extraction
        self.iri_extractor = IRI2025Extractor(iri_config)
        logger.info(f"🔍 IRI Extractor initialized")

        # BM25 Searcher
        searcher_path = Path("indices") / "musique_full" / "bm25"
        if searcher_path.exists():
            self.searcher = FastBM25Searcher(str(searcher_path))
            logger.info(f"🔎 BM25 Searcher loaded: {searcher_path}")
        else:
            self.searcher = None
            logger.warning(f"⚠️ BM25 index not found: {searcher_path}")

        # FL-Greedy solver (for document selection)
        from src.config import OptimizationConfig
        config = OptimizationConfig()
        config.encoder = self.encoder
        self.fl_solver = FacilityLocationGreedy(config)
        logger.info(f"⚙️ FL-Greedy solver initialized")

        # Statistics
        self.train_stats = []
        self.val_stats = []

    def load_dataset(self, split: str = 'train', num_samples: int = None) -> List[Dict]:
        """
        Load MuSiQue dataset

        Args:
            split: 'train' or 'dev'
            num_samples: Number of samples to load (None = all)

        Returns:
            List of samples
        """
        dataset_path = Path("datasets") / "musique" / "data" / f"{split}.json"

        if not dataset_path.exists():
            logger.error(f"Dataset not found: {dataset_path}")
            return []

        with open(dataset_path, encoding='utf-8') as f:
            data = json.load(f)

        if num_samples is not None:
            data = data[:num_samples]

        logger.info(f"📚 Loaded {len(data)} samples from {split}.json")
        return data

    def process_sample(self, sample: Dict, k: int = 10) -> Dict[str, Any]:
        """
        Process one sample: search, select, compute reward

        Args:
            sample: MuSiQue sample
            k: Number of documents to select

        Returns:
            Dict with results and metrics
        """
        query = sample['question']
        gold_doc_ids = []

        # Extract gold document IDs from paragraphs
        if 'paragraphs' in sample:
            for para in sample['paragraphs']:
                if para.get('is_supporting', False):
                    gold_doc_ids.append(para['idx'])

        # Search candidates
        if self.searcher is None:
            logger.warning("No searcher available, skipping sample")
            return None

        try:
            candidates, search_time = self.searcher.search(query, k=100)
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return None

        if len(candidates) == 0:
            logger.warning(f"No candidates found for query: {query[:50]}...")
            return None

        # Extract IRI
        iri = self.iri_extractor.extract_iri(query)

        # Get query embedding
        query_embedding = self.encoder.encode([query])[0]

        # Predict params with RL (training mode)
        params, log_prob = self.agent.predict_params_train(query_embedding)

        # Convert params to scalars for FL-Greedy
        params_scalar = {k: v.item() if torch.is_tensor(v) else v for k, v in params.items()}

        # Select documents with predicted params
        try:
            selected_docs, stats = self.fl_solver.solve(
                documents=candidates,
                iri=iri,
                k=k,
                history=None,
                params=params_scalar
            )
        except Exception as e:
            logger.error(f"Selection failed: {e}")
            return None

        # Compute metrics
        selected_ids = {doc.id for doc in selected_docs}
        gold_ids = set(gold_doc_ids)

        if len(gold_ids) == 0:
            recall = 0.0
        else:
            recall = len(selected_ids & gold_ids) / len(gold_ids)

        precision = len(selected_ids & gold_ids) / len(selected_ids) if len(selected_ids) > 0 else 0.0

        # Compute total tokens
        total_tokens = sum(len(doc.text.split()) for doc in selected_docs)

        # Compute reward
        metrics = {
            'supporting_fact_recall': recall,
            'supporting_fact_precision': precision,
            'total_tokens': total_tokens
        }

        reward = self.agent.compute_reward(selected_docs, gold_doc_ids, metrics)

        # Store experience
        self.agent.store_experience(query_embedding, log_prob, reward)

        return {
            'query': query,
            'num_candidates': len(candidates),
            'num_selected': len(selected_docs),
            'predicted_params': params_scalar,
            'recall': recall,
            'precision': precision,
            'tokens': total_tokens,
            'reward': reward
        }

    def train_epoch(self,
                   train_data: List[Dict],
                   batch_size: int = 16,
                   k: int = 10) -> Dict[str, float]:
        """
        Train one epoch

        Args:
            train_data: Training samples
            batch_size: Batch size for training
            k: Number of documents to select

        Returns:
            Dict with epoch statistics
        """
        self.agent.policy.train()

        epoch_rewards = []
        epoch_losses = []
        epoch_recalls = []

        pbar = tqdm(train_data, desc="Training")

        for sample in pbar:
            # Process sample
            result = self.process_sample(sample, k=k)

            if result is None:
                continue

            epoch_rewards.append(result['reward'])
            epoch_recalls.append(result['recall'])

            # Update progress bar
            pbar.set_postfix({
                'reward': f"{np.mean(epoch_rewards[-10:]):.3f}",
                'recall': f"{np.mean(epoch_recalls[-10:]):.3f}"
            })

            # Train when we have enough experiences
            if len(self.agent.experiences) >= batch_size:
                loss, avg_reward = self.agent.train_step(batch_size)
                if loss is not None:
                    epoch_losses.append(loss)

        # Train on remaining experiences
        while len(self.agent.experiences) >= batch_size:
            loss, avg_reward = self.agent.train_step(batch_size)
            if loss is not None:
                epoch_losses.append(loss)

        return {
            'avg_reward': float(np.mean(epoch_rewards)) if epoch_rewards else 0.0,
            'avg_recall': float(np.mean(epoch_recalls)) if epoch_recalls else 0.0,
            'avg_loss': float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            'num_samples': len(epoch_rewards)
        }

    def validate(self, val_data: List[Dict], k: int = 10) -> Dict[str, float]:
        """
        Validate on held-out data

        Args:
            val_data: Validation samples
            k: Number of documents to select

        Returns:
            Dict with validation statistics
        """
        self.agent.policy.eval()

        val_rewards = []
        val_recalls = []
        val_tokens = []

        pbar = tqdm(val_data, desc="Validating")

        for sample in pbar:
            query = sample['question']
            gold_doc_ids = []

            if 'paragraphs' in sample:
                for para in sample['paragraphs']:
                    if para.get('is_supporting', False):
                        gold_doc_ids.append(para['idx'])

            # Search
            if self.searcher is None:
                continue

            try:
                candidates, _ = self.searcher.search(query, k=100)
            except:
                continue

            if len(candidates) == 0:
                continue

            # Extract IRI
            iri = self.iri_extractor.extract_iri(query)

            # Get query embedding
            query_embedding = self.encoder.encode([query])[0]

            # Predict params (inference mode)
            params = self.agent.predict_params(query_embedding)

            # Select documents
            try:
                selected_docs, _ = self.fl_solver.solve(
                    documents=candidates,
                    iri=iri,
                    k=k,
                    params=params
                )
            except:
                continue

            # Compute metrics
            selected_ids = {doc.id for doc in selected_docs}
            gold_ids = set(gold_doc_ids)

            recall = len(selected_ids & gold_ids) / len(gold_ids) if len(gold_ids) > 0 else 0.0
            tokens = sum(len(doc.text.split()) for doc in selected_docs)

            metrics = {
                'supporting_fact_recall': recall,
                'total_tokens': tokens
            }

            reward = self.agent.compute_reward(selected_docs, gold_doc_ids, metrics)

            val_rewards.append(reward)
            val_recalls.append(recall)
            val_tokens.append(tokens)

            pbar.set_postfix({
                'reward': f"{np.mean(val_rewards[-10:]):.3f}",
                'recall': f"{np.mean(val_recalls[-10:]):.3f}"
            })

        self.agent.policy.train()

        return {
            'avg_reward': float(np.mean(val_rewards)) if val_rewards else 0.0,
            'avg_recall': float(np.mean(val_recalls)) if val_recalls else 0.0,
            'avg_tokens': float(np.mean(val_tokens)) if val_tokens else 0.0,
            'num_samples': len(val_rewards)
        }

    def train(self,
             num_train_samples: int = 1000,
             num_val_samples: int = 100,
             num_epochs: int = 10,
             batch_size: int = 16,
             k: int = 10,
             save_dir: str = 'models'):
        """
        Full training pipeline

        Args:
            num_train_samples: Number of training samples
            num_val_samples: Number of validation samples
            num_epochs: Number of epochs
            batch_size: Batch size
            k: Number of documents to select
            save_dir: Directory to save models
        """
        logger.info("=" * 80)
        logger.info("🚀 Starting RL Set Selector Training")
        logger.info("=" * 80)
        logger.info(f"📊 Configuration:")
        logger.info(f"   - Training samples: {num_train_samples}")
        logger.info(f"   - Validation samples: {num_val_samples}")
        logger.info(f"   - Epochs: {num_epochs}")
        logger.info(f"   - Batch size: {batch_size}")
        logger.info(f"   - k (documents): {k}")
        logger.info(f"   - Device: {self.device}")
        logger.info("=" * 80)

        # Create save directory
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Load datasets
        train_data = self.load_dataset('train', num_train_samples)
        val_data = self.load_dataset('dev', num_val_samples) if num_val_samples > 0 else []

        if len(train_data) == 0:
            logger.error("No training data available!")
            return

        best_val_reward = -float('inf')

        # Training loop
        for epoch in range(num_epochs):
            logger.info(f"\n{'='*80}")
            logger.info(f"📈 Epoch {epoch+1}/{num_epochs}")
            logger.info(f"{'='*80}")

            epoch_start = time.time()

            # Train
            train_stats = self.train_epoch(train_data, batch_size, k)
            self.train_stats.append(train_stats)

            logger.info(f"\n✅ Epoch {epoch+1} Training Complete:")
            logger.info(f"   - Reward: {train_stats['avg_reward']:.4f}")
            logger.info(f"   - Recall: {train_stats['avg_recall']:.4f}")
            logger.info(f"   - Loss: {train_stats['avg_loss']:.4f}")
            logger.info(f"   - Samples: {train_stats['num_samples']}")

            # Validate
            if len(val_data) > 0:
                val_stats = self.validate(val_data, k)
                self.val_stats.append(val_stats)

                logger.info(f"\n📊 Validation Results:")
                logger.info(f"   - Reward: {val_stats['avg_reward']:.4f}")
                logger.info(f"   - Recall: {val_stats['avg_recall']:.4f}")
                logger.info(f"   - Tokens: {val_stats['avg_tokens']:.1f}")
                logger.info(f"   - Samples: {val_stats['num_samples']}")

                # Save best model
                if val_stats['avg_reward'] > best_val_reward:
                    best_val_reward = val_stats['avg_reward']
                    best_model_path = save_path / 'rl_policy_best.pt'
                    self.agent.save(str(best_model_path))
                    logger.info(f"   💾 Best model saved: {best_model_path}")

            # Save epoch checkpoint
            epoch_model_path = save_path / f'rl_policy_epoch{epoch+1}.pt'
            self.agent.save(str(epoch_model_path))
            logger.info(f"   💾 Epoch model saved: {epoch_model_path}")

            epoch_time = time.time() - epoch_start
            logger.info(f"   ⏱️ Epoch time: {epoch_time:.1f}s")

        logger.info(f"\n{'='*80}")
        logger.info("🎉 Training Complete!")
        logger.info(f"{'='*80}")
        logger.info(f"📈 Final Statistics:")
        logger.info(f"   - Best validation reward: {best_val_reward:.4f}")
        logger.info(f"   - Models saved in: {save_path}")

        # Save training history
        history_path = save_path / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump({
                'train_stats': self.train_stats,
                'val_stats': self.val_stats,
                'config': {
                    'num_train_samples': num_train_samples,
                    'num_val_samples': num_val_samples,
                    'num_epochs': num_epochs,
                    'batch_size': batch_size,
                    'k': k,
                    'device': self.device
                }
            }, f, indent=2)
        logger.info(f"   - Training history saved: {history_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Train RL Set Selector',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--num_train', type=int, default=1000,
                       help='Number of training samples')
    parser.add_argument('--num_val', type=int, default=100,
                       help='Number of validation samples')
    parser.add_argument('--num_epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for training')
    parser.add_argument('--k', type=int, default=10,
                       help='Number of documents to select')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='models',
                       help='Directory to save models')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use')
    parser.add_argument('--quick', action='store_true',
                       help='Quick test (50 train, 20 val, 2 epochs)')

    args = parser.parse_args()

    # Quick mode
    if args.quick:
        args.num_train = 50
        args.num_val = 20
        args.num_epochs = 2
        logger.info("🚀 Quick mode enabled")

    # Device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    # Initialize trainer
    trainer = RLSetSelectorTrainer(
        query_dim=384,  # MiniLM
        lr=args.lr,
        device=device
    )

    # Train
    trainer.train(
        num_train_samples=args.num_train,
        num_val_samples=args.num_val,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        k=args.k,
        save_dir=args.save_dir
    )


if __name__ == "__main__":
    main()