#!/usr/bin/env python3
"""
Memory-efficient BM25 index builder for 35M Wikipedia documents
Uses streaming and batch processing to handle large corpus
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Generator
import time
import gc
import psutil
from loguru import logger
from tqdm import tqdm
import multiprocessing as mp
from functools import partial

# For sparse matrix storage (memory efficient)
from scipy.sparse import csr_matrix, save_npz, load_npz

class MemoryEfficientBM25Builder:
    def __init__(self,
                 corpus_dir: Path,
                 output_dir: Path,
                 batch_size: int = 10000,
                 vocab_size_limit: int = 500000,
                 min_doc_freq: int = 2,
                 max_memory_gb: float = 8.0):
        """
        Initialize memory-efficient BM25 builder

        Args:
            corpus_dir: Directory with corpus chunks
            output_dir: Directory to save BM25 indices
            batch_size: Documents to process at once
            vocab_size_limit: Maximum vocabulary size
            min_doc_freq: Minimum document frequency for terms
            max_memory_gb: Maximum memory usage in GB
        """
        self.corpus_dir = Path(corpus_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.batch_size = batch_size
        self.vocab_size_limit = vocab_size_limit
        self.min_doc_freq = min_doc_freq
        self.max_memory_gb = max_memory_gb

        # BM25 parameters
        self.k1 = 1.2
        self.b = 0.75

        # Vocabulary and stats
        self.vocab = {}  # term -> id
        self.doc_freqs = {}  # term -> document frequency
        self.doc_lengths = []  # document lengths
        self.doc_ids = []  # document IDs

        # Paths for intermediate files
        self.vocab_file = self.output_dir / "vocab.pkl"
        self.stats_file = self.output_dir / "stats.pkl"
        self.tf_dir = self.output_dir / "tf_batches"
        self.tf_dir.mkdir(exist_ok=True)

    def check_memory(self):
        """Check current memory usage"""
        process = psutil.Process()
        memory_gb = process.memory_info().rss / (1024 ** 3)

        if memory_gb > self.max_memory_gb * 0.9:
            logger.warning(f"High memory usage: {memory_gb:.2f} GB")
            gc.collect()
            return False
        return True

    def tokenize(self, text: str) -> List[str]:
        """Simple tokenizer (can be improved)"""
        # Convert to lowercase and split
        tokens = text.lower().split()

        # Remove punctuation and filter
        tokens = [
            ''.join(c for c in token if c.isalnum())
            for token in tokens
        ]

        # Filter short tokens
        tokens = [t for t in tokens if len(t) > 2 and len(t) < 20]

        return tokens

    def stream_documents(self) -> Generator[tuple, None, None]:
        """Stream documents from corpus"""
        # Look for chunk directories with passages.pkl files
        chunk_dirs = sorted([d for d in self.corpus_dir.iterdir() if d.is_dir() and d.name.startswith('chunk_')])

        if not chunk_dirs:
            # Try JSON files as fallback
            chunk_files = sorted(self.corpus_dir.glob("chunk_*.json"))
            logger.info(f"Found {len(chunk_files)} JSON chunk files")

            for chunk_file in chunk_files:
                try:
                    with open(chunk_file, 'r', encoding='utf-8') as f:
                        chunk_data = json.load(f)
                        for doc_id, content in chunk_data.items():
                            if isinstance(content, dict):
                                text = content.get('text', '') or content.get('content', '')
                            else:
                                text = str(content)
                            if text:
                                yield doc_id, text
                except Exception as e:
                    logger.error(f"Error processing {chunk_file}: {e}")
        else:
            logger.info(f"Found {len(chunk_dirs)} chunk directories")

            for chunk_dir in chunk_dirs:
                passages_file = chunk_dir / "passages.pkl"
                if passages_file.exists():
                    try:
                        with open(passages_file, 'rb') as f:
                            passages = pickle.load(f)

                            # Handle different passage formats
                            if isinstance(passages, dict):
                                # New format: dict with 'texts' key
                                texts = passages.get('texts', [])
                                for idx, text in enumerate(texts):
                                    doc_id = f"{chunk_dir.name}_{idx}"
                                    if text:
                                        yield doc_id, text
                            elif isinstance(passages, list):
                                # Old format: list of passages
                                for idx, passage in enumerate(passages):
                                    if isinstance(passage, dict):
                                        doc_id = passage.get('id', f"{chunk_dir.name}_{idx}")
                                        text = passage.get('text', '') or passage.get('content', '')
                                    elif isinstance(passage, str):
                                        doc_id = f"{chunk_dir.name}_{idx}"
                                        text = passage
                                    else:
                                        continue
                                    if text:
                                        yield doc_id, text

                    except Exception as e:
                        logger.error(f"Error processing {passages_file}: {e}")

                # Clear memory periodically
                if not self.check_memory():
                    gc.collect()

    def build_vocabulary(self):
        """First pass: Build vocabulary with document frequency"""
        logger.info("Building vocabulary (Pass 1/2)...")

        term_docs = {}  # term -> set of doc indices
        doc_count = 0

        with tqdm(desc="Building vocab") as pbar:
            for doc_id, text in self.stream_documents():
                tokens = self.tokenize(text)
                unique_tokens = set(tokens)

                for token in unique_tokens:
                    if token not in term_docs:
                        term_docs[token] = set()
                    term_docs[token].add(doc_count)

                doc_count += 1
                pbar.update(1)

                # Periodic memory management
                if doc_count % 100000 == 0:
                    # Aggressive pruning to control memory
                    if len(term_docs) > self.vocab_size_limit:
                        # Keep only top N terms by document frequency
                        sorted_terms = sorted(term_docs.items(),
                                            key=lambda x: len(x[1]),
                                            reverse=True)[:self.vocab_size_limit]
                        term_docs = dict(sorted_terms)
                    else:
                        # Prune low-frequency terms
                        term_docs = {
                            term: docs
                            for term, docs in term_docs.items()
                            if len(docs) >= self.min_doc_freq
                        }
                    gc.collect()

                    memory_gb = psutil.Process().memory_info().rss / (1024 ** 3)
                    logger.info(f"Processed {doc_count:,} docs, {len(term_docs):,} terms, {memory_gb:.2f}GB memory")

        # Filter vocabulary by document frequency
        logger.info(f"Filtering vocabulary from {len(term_docs):,} terms...")

        sorted_terms = sorted(
            term_docs.items(),
            key=lambda x: len(x[1]),
            reverse=True
        )[:self.vocab_size_limit]

        # Create vocabulary mapping
        self.vocab = {term: idx for idx, (term, _) in enumerate(sorted_terms)}
        self.doc_freqs = {term: len(docs) for term, docs in sorted_terms}

        logger.info(f"Final vocabulary size: {len(self.vocab):,}")

        # Save vocabulary
        with open(self.vocab_file, 'wb') as f:
            pickle.dump({
                'vocab': self.vocab,
                'doc_freqs': self.doc_freqs
            }, f)

        # Clear memory
        del term_docs
        gc.collect()

    def compute_tf_batches(self):
        """Second pass: Compute term frequencies in batches"""
        logger.info("Computing term frequencies (Pass 2/2)...")

        batch_docs = []
        batch_ids = []
        batch_idx = 0

        with tqdm(desc="Computing TF") as pbar:
            for doc_id, text in self.stream_documents():
                tokens = self.tokenize(text)

                # Filter tokens by vocabulary
                tokens = [t for t in tokens if t in self.vocab]

                batch_docs.append(tokens)
                batch_ids.append(doc_id)
                self.doc_lengths.append(len(tokens))
                self.doc_ids.append(doc_id)

                pbar.update(1)

                if len(batch_docs) >= self.batch_size:
                    self._save_tf_batch(batch_docs, batch_ids, batch_idx)
                    batch_docs = []
                    batch_ids = []
                    batch_idx += 1

                    if not self.check_memory():
                        gc.collect()

        # Save remaining batch
        if batch_docs:
            self._save_tf_batch(batch_docs, batch_ids, batch_idx)

        # Save document stats
        with open(self.stats_file, 'wb') as f:
            pickle.dump({
                'doc_lengths': self.doc_lengths,
                'doc_ids': self.doc_ids,
                'num_docs': len(self.doc_ids),
                'avg_doc_length': np.mean(self.doc_lengths)
            }, f)

    def _save_tf_batch(self, docs: List[List[str]], doc_ids: List[str], batch_idx: int):
        """Save term frequency batch as sparse matrix"""
        n_docs = len(docs)
        n_terms = len(self.vocab)

        # Build sparse matrix
        row_ind = []
        col_ind = []
        data = []

        for doc_idx, tokens in enumerate(docs):
            # Count term frequencies
            tf_counts = {}
            for token in tokens:
                if token in self.vocab:
                    term_idx = self.vocab[token]
                    tf_counts[term_idx] = tf_counts.get(term_idx, 0) + 1

            # Add to sparse matrix data
            for term_idx, count in tf_counts.items():
                row_ind.append(doc_idx)
                col_ind.append(term_idx)
                data.append(count)

        # Create sparse matrix
        tf_matrix = csr_matrix((data, (row_ind, col_ind)), shape=(n_docs, n_terms))

        # Save to disk
        batch_file = self.tf_dir / f"batch_{batch_idx:05d}.npz"
        save_npz(batch_file, tf_matrix)

        # Save document IDs for this batch
        id_file = self.tf_dir / f"batch_{batch_idx:05d}_ids.pkl"
        with open(id_file, 'wb') as f:
            pickle.dump(doc_ids, f)

        logger.debug(f"Saved batch {batch_idx} with {n_docs} documents")

    def build_bm25_index(self):
        """Build final BM25 index from TF batches"""
        logger.info("Building final BM25 index...")

        # Load stats
        with open(self.stats_file, 'rb') as f:
            stats = pickle.load(f)

        with open(self.vocab_file, 'rb') as f:
            vocab_data = pickle.load(f)
            self.vocab = vocab_data['vocab']
            self.doc_freqs = vocab_data['doc_freqs']

        N = stats['num_docs']
        avgdl = stats['avg_doc_length']

        # Compute IDF scores
        idf_scores = {}
        for term, df in self.doc_freqs.items():
            # BM25 IDF formula
            idf = np.log((N - df + 0.5) / (df + 0.5))
            idf_scores[term] = max(idf, 0)  # Ensure non-negative

        # Save IDF scores
        idf_file = self.output_dir / "idf_scores.pkl"
        with open(idf_file, 'wb') as f:
            pickle.dump(idf_scores, f)

        logger.info(f"BM25 index built for {N:,} documents with {len(self.vocab):,} terms")

        # Save index metadata
        metadata_file = self.output_dir / "bm25_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump({
                'num_documents': N,
                'vocab_size': len(self.vocab),
                'avg_doc_length': avgdl,
                'k1': self.k1,
                'b': self.b,
                'num_batches': len(list(self.tf_dir.glob("batch_*.npz")))
            }, f, indent=2)

    def build_all(self):
        """Run complete BM25 index building pipeline"""
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("Starting BM25 index construction for 35M documents")
        logger.info(f"Max memory: {self.max_memory_gb}GB")
        logger.info(f"Batch size: {self.batch_size}")
        logger.info("=" * 60)

        # Step 1: Build vocabulary
        self.build_vocabulary()

        # Step 2: Compute term frequencies
        self.compute_tf_batches()

        # Step 3: Build BM25 index
        self.build_bm25_index()

        elapsed = time.time() - start_time
        logger.info(f"Total build time: {elapsed/3600:.2f} hours")
        logger.info(f"Index saved to: {self.output_dir}")

        return self.output_dir


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Build BM25 index for Wikipedia corpus')
    parser.add_argument('--corpus-dir', type=str,
                       default='corpus_cache/precomputed_embeddings/cohere_chunked',
                       help='Directory with corpus chunks')
    parser.add_argument('--output-dir', type=str,
                       default='corpus_cache/bm25_index_full',
                       help='Output directory for BM25 index')
    parser.add_argument('--batch-size', type=int, default=10000,
                       help='Batch size for processing')
    parser.add_argument('--max-memory', type=float, default=8.0,
                       help='Maximum memory usage in GB')
    parser.add_argument('--vocab-limit', type=int, default=500000,
                       help='Maximum vocabulary size')

    args = parser.parse_args()

    builder = MemoryEfficientBM25Builder(
        corpus_dir=Path(args.corpus_dir),
        output_dir=Path(args.output_dir),
        batch_size=args.batch_size,
        vocab_size_limit=args.vocab_limit,
        max_memory_gb=args.max_memory
    )

    builder.build_all()


if __name__ == "__main__":
    main()