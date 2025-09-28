#!/usr/bin/env python3
"""
Optimized FAISS searcher with memory-mapped indices
"""

import numpy as np
import faiss
import pickle
import time
from pathlib import Path
from typing import List, Tuple
from dataclasses import dataclass
from loguru import logger
from concurrent.futures import ThreadPoolExecutor, as_completed

@dataclass
class SearchResult:
    score: float
    chunk_idx: int
    doc_idx: int
    batch_idx: int
    metadata: dict

class OptimizedChunkedFAISSSearcher:
    def __init__(self, index_dir: Path, use_mmap: bool = True):
        """
        Initialize with memory-mapped indices for efficiency

        Args:
            index_dir: Directory containing FAISS indices
            use_mmap: Use memory-mapped files (recommended)
        """
        self.index_dir = Path(index_dir)
        self.use_mmap = use_mmap

        # Find all index files
        self.batch_files = sorted(self.index_dir.glob("batch_*.faiss"))
        self.metadata_files = [
            f.parent / f"metadata_{f.stem.split('_')[1]}.pkl"
            for f in self.batch_files
        ]

        logger.info(f"Found {len(self.batch_files)} FAISS index files")

        if self.use_mmap:
            logger.info("Using memory-mapped indices (low memory usage)")

        # Get total vectors (without loading all indices)
        total_vectors = 0
        dimension = None

        for idx_file in self.batch_files[:1]:  # Check first file only
            # Quick read to get dimensions
            index = faiss.read_index(str(idx_file), faiss.IO_FLAG_MMAP if use_mmap else 0)
            dimension = index.d
            del index

        logger.info(f"Dimension: {dimension}")

    def search_single_batch(self, batch_data: Tuple, query_embedding: np.ndarray, top_k: int) -> List[SearchResult]:
        """
        Search a single batch (for parallel execution)
        """
        batch_idx, index_file, metadata_file = batch_data
        results = []

        try:
            # Load with memory mapping
            flags = faiss.IO_FLAG_MMAP if self.use_mmap else 0
            batch_index = faiss.read_index(str(index_file), flags)

            # Load metadata
            with open(metadata_file, 'rb') as f:
                batch_metadata = pickle.load(f)

            # Search
            D, I = batch_index.search(query_embedding, min(top_k, batch_index.ntotal))

            # Convert to SearchResult
            for score, idx in zip(D[0], I[0]):
                if idx >= 0:
                    chunk_idx, doc_idx = batch_metadata[idx]
                    result = SearchResult(
                        score=float(score),
                        chunk_idx=chunk_idx,
                        doc_idx=doc_idx,
                        batch_idx=batch_idx,
                        metadata={'batch': batch_idx}
                    )
                    results.append(result)

            # No need to explicitly delete with mmap

        except Exception as e:
            logger.error(f"Error searching batch {batch_idx}: {e}")

        return results

    def search(self, query_embedding: np.ndarray, top_k: int = 10, max_workers: int = 2) -> List[SearchResult]:
        """
        Optimized parallel search with controlled memory usage

        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            max_workers: Number of parallel workers (2-4 recommended)
        """
        # Normalize query
        query_norm = query_embedding.copy()
        query_norm = query_norm / np.linalg.norm(query_norm)
        query_norm = query_norm.reshape(1, -1).astype('float32')

        logger.info(f"Searching {len(self.batch_files)} indices with {max_workers} workers...")
        start_time = time.time()

        all_results = []
        batch_data = [
            (i, self.batch_files[i], self.metadata_files[i])
            for i in range(len(self.batch_files))
        ]

        # Parallel search with controlled workers
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.search_single_batch, batch, query_norm, top_k): batch
                for batch in batch_data
            }

            for future in as_completed(futures):
                try:
                    batch_results = future.result()
                    all_results.extend(batch_results)
                except Exception as e:
                    logger.error(f"Batch search failed: {e}")

        # Get top-k overall
        all_results.sort(key=lambda x: x.score, reverse=True)
        final_results = all_results[:top_k]

        elapsed = time.time() - start_time
        logger.info(f"Search completed in {elapsed:.2f}s")

        return final_results

# Quick test
if __name__ == "__main__":
    searcher = OptimizedChunkedFAISSSearcher(
        Path("corpus_cache/faiss_indices/temp_chunks"),
        use_mmap=True
    )

    # Test with random query
    query = np.random.randn(768).astype('float32')
    results = searcher.search(query, top_k=5, max_workers=2)

    print(f"Found {len(results)} results")
    for r in results[:3]:
        print(f"  Score: {r.score:.3f}, Doc: {r.doc_idx}")