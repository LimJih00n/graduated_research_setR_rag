#!/usr/bin/env python3
"""
Incremental BM25 index builder for 35M Wikipedia documents
Saves vocabulary incrementally to avoid memory overflow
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
from collections import Counter
from scipy.sparse import csr_matrix, save_npz

class IncrementalBM25Builder:
    def __init__(self,
                 corpus_dir: Path,
                 output_dir: Path,
                 batch_size: int = 100000,  # Process 100k docs at a time
                 vocab_size_limit: int = 500000,
                 min_doc_freq: int = 3,
                 max_memory_gb: float = 6.0):
        """
        Initialize incremental BM25 builder

        Args:
            corpus_dir: Directory with corpus chunks
            output_dir: Directory to save BM25 indices
            batch_size: Documents to process before saving
            vocab_size_limit: Maximum vocabulary size
            min_doc_freq: Minimum document frequency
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

        # Paths for intermediate files
        self.vocab_batches_dir = self.output_dir / "vocab_batches"
        self.vocab_batches_dir.mkdir(exist_ok=True)
        self.tf_dir = self.output_dir / "tf_batches"
        self.tf_dir.mkdir(exist_ok=True)

        # Global counters
        self.total_docs = 0
        self.doc_lengths = []
        self.doc_ids = []

    def check_memory(self):
        """Check and log memory usage"""
        process = psutil.Process()
        memory_gb = process.memory_info().rss / (1024 ** 3)

        if memory_gb > self.max_memory_gb:
            logger.warning(f"Memory limit exceeded: {memory_gb:.2f}GB > {self.max_memory_gb}GB")
            gc.collect()
            return False
        return True

    def tokenize(self, text: str) -> List[str]:
        """Simple tokenizer"""
        tokens = text.lower().split()
        tokens = [''.join(c for c in token if c.isalnum()) for token in tokens]
        tokens = [t for t in tokens if 2 < len(t) < 20]
        return tokens

    def stream_documents(self) -> Generator[tuple, None, None]:
        """Stream documents from corpus"""
        chunk_dirs = sorted([d for d in self.corpus_dir.iterdir()
                           if d.is_dir() and d.name.startswith('chunk_')])

        logger.info(f"Found {len(chunk_dirs)} chunk directories")

        for chunk_dir in chunk_dirs:
            passages_file = chunk_dir / "passages.pkl"
            if passages_file.exists():
                try:
                    with open(passages_file, 'rb') as f:
                        passages = pickle.load(f)

                    # Handle dict format
                    if isinstance(passages, dict):
                        texts = passages.get('texts', [])
                        for idx, text in enumerate(texts):
                            doc_id = f"{chunk_dir.name}_{idx}"
                            if text:
                                yield doc_id, text

                except Exception as e:
                    logger.error(f"Error processing {passages_file}: {e}")

    def build_vocabulary_incremental(self):
        """Build vocabulary with incremental saves"""
        logger.info("=" * 60)
        logger.info("Pass 1: Building vocabulary incrementally")
        logger.info("=" * 60)

        batch_idx = 0
        batch_vocab = Counter()
        doc_count = 0

        with tqdm(desc="Building vocab") as pbar:
            for doc_id, text in self.stream_documents():
                tokens = set(self.tokenize(text))  # Unique tokens per doc

                # Count document frequency
                for token in tokens:
                    batch_vocab[token] += 1

                doc_count += 1
                self.total_docs += 1
                pbar.update(1)

                # Save batch when reaching batch size
                if doc_count >= self.batch_size:
                    # Save current batch
                    batch_file = self.vocab_batches_dir / f"vocab_batch_{batch_idx:04d}.pkl"

                    # Filter low-frequency terms before saving
                    filtered_vocab = {
                        term: freq for term, freq in batch_vocab.items()
                        if freq >= 2  # Keep terms appearing in at least 2 docs
                    }

                    with open(batch_file, 'wb') as f:
                        pickle.dump(filtered_vocab, f)

                    logger.info(f"Saved batch {batch_idx}: {len(filtered_vocab):,} terms from {doc_count:,} docs")

                    # Clear memory
                    batch_vocab.clear()
                    doc_count = 0
                    batch_idx += 1
                    gc.collect()

                    # Check memory
                    memory_gb = psutil.Process().memory_info().rss / (1024 ** 3)
                    logger.info(f"Memory usage: {memory_gb:.2f}GB")

        # Save remaining documents
        if batch_vocab:
            batch_file = self.vocab_batches_dir / f"vocab_batch_{batch_idx:04d}.pkl"
            filtered_vocab = {
                term: freq for term, freq in batch_vocab.items()
                if freq >= 2
            }
            with open(batch_file, 'wb') as f:
                pickle.dump(filtered_vocab, f)
            logger.info(f"Saved final batch {batch_idx}: {len(filtered_vocab):,} terms")

    def _merge_two_vocab_files(self, file1: Path, file2: Path) -> Dict:
        """Merge two vocabulary files efficiently"""
        merged = Counter()

        # Load and merge first file
        with open(file1, 'rb') as f:
            vocab1 = pickle.load(f)
            merged.update(vocab1)

        # Load and merge second file
        with open(file2, 'rb') as f:
            vocab2 = pickle.load(f)
            merged.update(vocab2)

        # Keep only frequent terms to control size
        if len(merged) > self.vocab_size_limit * 1.5:
            # Keep top terms
            merged = Counter(dict(merged.most_common(self.vocab_size_limit)))

        return dict(merged)

    def merge_vocabulary_batches(self):
        """Merge vocabulary batches using external sorting to avoid memory issues"""
        logger.info("=" * 60)
        logger.info("Merging vocabulary batches (memory-efficient)")
        logger.info("=" * 60)

        batch_files = sorted(self.vocab_batches_dir.glob("vocab_batch_*.pkl"))
        logger.info(f"Found {len(batch_files)} vocabulary batches to merge")

        # Step 1: Merge in chunks and save intermediate results
        merge_round = 0
        current_files = batch_files

        while len(current_files) > 1:
            next_files = []
            merge_round += 1

            # Merge pairs of files
            for i in range(0, len(current_files), 2):
                if i + 1 < len(current_files):
                    # Merge two files
                    merged = self._merge_two_vocab_files(
                        current_files[i],
                        current_files[i + 1]
                    )
                else:
                    # Odd file, just copy
                    merged = current_files[i]

                # Save merged result
                merge_file = self.vocab_batches_dir / f"merge_r{merge_round}_{i//2:04d}.pkl"
                if merged != current_files[i]:  # Only save if actually merged
                    with open(merge_file, 'wb') as f:
                        pickle.dump(merged, f)
                    next_files.append(merge_file)
                else:
                    next_files.append(merged)

            current_files = next_files
            logger.info(f"Merge round {merge_round}: {len(next_files)} files remaining")
            gc.collect()

        # Step 2: Load final merged vocabulary
        with open(current_files[0], 'rb') as f:
            global_vocab = pickle.load(f)

        logger.info(f"Total unique terms before filtering: {len(global_vocab):,}")

        # Step 3: Keep only top N terms
        if len(global_vocab) > self.vocab_size_limit:
            # Sort and keep top terms
            sorted_terms = sorted(global_vocab.items(),
                                key=lambda x: x[1],
                                reverse=True)[:self.vocab_size_limit]
            global_vocab = dict(sorted_terms)

        # Final filtering
        logger.info(f"Total unique terms: {len(global_vocab):,}")

        # Create term to ID mapping (global_vocab is already filtered)
        vocab_map = {term: idx for idx, term in enumerate(global_vocab.keys())}
        doc_freqs = global_vocab  # global_vocab already contains term: frequency pairs

        # Save final vocabulary
        vocab_file = self.output_dir / "vocab.pkl"
        with open(vocab_file, 'wb') as f:
            pickle.dump({
                'vocab': vocab_map,
                'doc_freqs': doc_freqs
            }, f)

        logger.info(f"Final vocabulary size: {len(vocab_map):,}")

        # Compute IDF scores
        N = self.total_docs
        idf_scores = {}
        for term, df in doc_freqs.items():
            idf = np.log((N - df + 0.5) / (df + 0.5))
            idf_scores[term] = max(idf, 0)

        # Save IDF scores
        idf_file = self.output_dir / "idf_scores.pkl"
        with open(idf_file, 'wb') as f:
            pickle.dump(idf_scores, f)

        return vocab_map

    def compute_tf_incremental(self, vocab_map: Dict[str, int]):
        """Compute term frequencies incrementally"""
        logger.info("=" * 60)
        logger.info("Pass 2: Computing term frequencies")
        logger.info("=" * 60)

        batch_docs = []
        batch_ids = []
        batch_idx = 0
        tf_batch_size = 10000  # Save every 10k docs

        with tqdm(desc="Computing TF", total=self.total_docs) as pbar:
            for doc_id, text in self.stream_documents():
                tokens = self.tokenize(text)

                # Filter by vocabulary
                tokens = [t for t in tokens if t in vocab_map]

                batch_docs.append(tokens)
                batch_ids.append(doc_id)
                self.doc_lengths.append(len(tokens))
                self.doc_ids.append(doc_id)

                pbar.update(1)

                if len(batch_docs) >= tf_batch_size:
                    self._save_tf_batch(batch_docs, batch_ids, batch_idx, vocab_map)
                    batch_docs = []
                    batch_ids = []
                    batch_idx += 1

                    if not self.check_memory():
                        gc.collect()

        # Save remaining batch
        if batch_docs:
            self._save_tf_batch(batch_docs, batch_ids, batch_idx, vocab_map)

        # Save document stats
        stats_file = self.output_dir / "stats.pkl"
        with open(stats_file, 'wb') as f:
            pickle.dump({
                'doc_lengths': self.doc_lengths,
                'doc_ids': self.doc_ids,
                'num_docs': len(self.doc_ids),
                'avg_doc_length': np.mean(self.doc_lengths)
            }, f)

    def _save_tf_batch(self, docs: List[List[str]], doc_ids: List[str],
                      batch_idx: int, vocab_map: Dict[str, int]):
        """Save term frequency batch as sparse matrix"""
        n_docs = len(docs)
        n_terms = len(vocab_map)

        # Build sparse matrix
        row_ind = []
        col_ind = []
        data = []

        for doc_idx, tokens in enumerate(docs):
            tf_counts = Counter(tokens)
            for token, count in tf_counts.items():
                if token in vocab_map:
                    term_idx = vocab_map[token]
                    row_ind.append(doc_idx)
                    col_ind.append(term_idx)
                    data.append(count)

        # Create sparse matrix
        tf_matrix = csr_matrix((data, (row_ind, col_ind)), shape=(n_docs, n_terms))

        # Save
        batch_file = self.tf_dir / f"batch_{batch_idx:05d}.npz"
        save_npz(batch_file, tf_matrix)

        # Save document IDs
        id_file = self.tf_dir / f"batch_{batch_idx:05d}_ids.pkl"
        with open(id_file, 'wb') as f:
            pickle.dump(doc_ids, f)

        logger.debug(f"Saved TF batch {batch_idx} with {n_docs} documents")

    def build_all(self):
        """Run complete incremental BM25 index building"""
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("Starting INCREMENTAL BM25 index construction")
        logger.info(f"Batch size: {self.batch_size:,} docs")
        logger.info(f"Memory limit: {self.max_memory_gb}GB")
        logger.info("=" * 60)

        # Check for existing vocabulary batches
        vocab_batches_exist = self.vocab_batches_dir.exists() and \
                            len(list(self.vocab_batches_dir.glob("vocab_batch_*.pkl"))) > 0

        # Check for merged vocabulary
        vocab_file = self.output_dir / "vocab.pkl"
        vocab_map = None

        if vocab_file.exists():
            logger.info("Found existing vocabulary file, loading...")
            with open(vocab_file, 'rb') as f:
                vocab_data = pickle.load(f)
                vocab_map = vocab_data['vocab_map']
                logger.info(f"Loaded vocabulary with {len(vocab_map):,} terms")
                logger.info("Skipping Phase 1 (vocabulary building) and Phase 2 (merging)")
        elif vocab_batches_exist:
            logger.info("Found existing vocabulary batches, skipping Phase 1")
            logger.info("Proceeding to Phase 2: Merge vocabulary batches")
            vocab_map = self.merge_vocabulary_batches()
        else:
            # Step 1: Build vocabulary incrementally
            logger.info("Phase 1: Building vocabulary incrementally")
            self.build_vocabulary_incremental()

            # Step 2: Merge vocabulary batches
            logger.info("Phase 2: Merging vocabulary batches")
            vocab_map = self.merge_vocabulary_batches()

        # Step 3: Compute TF incrementally
        logger.info("Phase 3: Computing TF incrementally")
        self.compute_tf_incremental(vocab_map)

        # Save metadata
        metadata_file = self.output_dir / "bm25_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump({
                'num_documents': self.total_docs,
                'vocab_size': len(vocab_map),
                'avg_doc_length': np.mean(self.doc_lengths) if self.doc_lengths else 0,
                'k1': self.k1,
                'b': self.b,
                'num_tf_batches': len(list(self.tf_dir.glob("batch_*.npz")))
            }, f, indent=2)

        elapsed = time.time() - start_time
        logger.info(f"Total build time: {elapsed/3600:.2f} hours")
        logger.info(f"Index saved to: {self.output_dir}")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Build incremental BM25 index')
    parser.add_argument('--corpus-dir', type=str,
                       default='corpus_cache/precomputed_embeddings/cohere_chunked')
    parser.add_argument('--output-dir', type=str,
                       default='corpus_cache/bm25_index_incremental')
    parser.add_argument('--batch-size', type=int, default=100000)
    parser.add_argument('--max-memory', type=float, default=6.0)
    parser.add_argument('--vocab-limit', type=int, default=500000)

    args = parser.parse_args()

    builder = IncrementalBM25Builder(
        corpus_dir=Path(args.corpus_dir),
        output_dir=Path(args.output_dir),
        batch_size=args.batch_size,
        vocab_size_limit=args.vocab_limit,
        max_memory_gb=args.max_memory
    )

    builder.build_all()


if __name__ == "__main__":
    main()