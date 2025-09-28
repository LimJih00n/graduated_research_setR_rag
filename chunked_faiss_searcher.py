#!/usr/bin/env python3
"""
Distributed FAISS search across multiple index files
No merging needed - searches all indices and combines results
"""

import numpy as np
import faiss
import pickle
from pathlib import Path
from typing import List, Tuple
from dataclasses import dataclass
import time
from loguru import logger
import heapq

@dataclass
class SearchResult:
    """Search result from FAISS"""
    text: str = ""
    metadata: dict = None
    score: float = 0.0
    chunk_idx: int = 0
    doc_idx: int = 0
    batch_idx: int = 0

    def __lt__(self, other):
        return self.score > other.score


class ChunkedFAISSSearcher:
    """Search across multiple FAISS index files without merging"""

    def __init__(self, index_dir: Path = None):
        """Initialize with directory containing batch_*.faiss files"""

        if index_dir is None:
            index_dir = Path("corpus_cache/faiss_indices/temp_chunks")

        self.index_dir = index_dir
        self.batch_files = sorted(index_dir.glob("batch_*.faiss"))
        self.metadata_files = sorted(index_dir.glob("batch_*_metadata.pkl"))

        if not self.batch_files:
            raise ValueError(f"No FAISS index files found in {index_dir}")

        logger.info(f"✅ Found {len(self.batch_files)} FAISS index files")

        # Don't load all indices at once - load on demand
        self.current_index = None
        self.current_batch_idx = None
        self.current_metadata = None

        # Get dimension from first index
        temp_index = faiss.read_index(str(self.batch_files[0]))
        self.dimension = temp_index.d
        first_batch_size = temp_index.ntotal
        del temp_index

        # Estimate total vectors without loading all indices
        # Assuming most batches are similar size except the last one
        estimated_batch_size = 5000000  # We know from build process
        self.total_vectors = (len(self.batch_files) - 1) * estimated_batch_size + 167920  # Last batch is smaller

        logger.info(f"📊 Total vectors: {self.total_vectors:,}")
        logger.info(f"📐 Dimension: {self.dimension}")

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[SearchResult]:
        """
        Search across all batch indices without loading them all at once

        Args:
            query_embedding: Query vector
            top_k: Number of results to return

        Returns:
            List of SearchResult objects
        """

        # Normalize query
        query_norm = query_embedding.astype('float32').reshape(1, -1)
        query_norm = query_norm / np.linalg.norm(query_norm)

        # Collect top-k from each batch
        all_results = []

        logger.info(f"🔍 Searching {len(self.batch_files)} index files for top-{top_k}...")
        start_time = time.time()

        for batch_idx, (index_file, metadata_file) in enumerate(zip(self.batch_files, self.metadata_files)):
            # Load index
            batch_index = faiss.read_index(str(index_file))

            # Load metadata
            with open(metadata_file, 'rb') as f:
                batch_metadata = pickle.load(f)

            # Search this batch
            D, I = batch_index.search(query_norm, min(top_k, batch_index.ntotal))

            # Convert to SearchResult
            for score, idx in zip(D[0], I[0]):
                if idx >= 0:  # Valid result
                    chunk_idx, doc_idx = batch_metadata[idx]
                    result = SearchResult(
                        score=float(score),
                        chunk_idx=chunk_idx,
                        doc_idx=doc_idx,
                        batch_idx=batch_idx,
                        metadata={'batch': batch_idx}
                    )
                    all_results.append(result)

            # Clear this batch from memory
            del batch_index
            del batch_metadata

            if batch_idx % 2 == 0:
                logger.debug(f"  Searched batch {batch_idx+1}/{len(self.batch_files)}")

        # Get top-k overall results
        all_results.sort(key=lambda x: x.score, reverse=True)
        final_results = all_results[:top_k]

        elapsed = time.time() - start_time
        logger.info(f"✅ Search completed in {elapsed:.2f}s")

        return final_results

    def search_with_text(self, query_embedding: np.ndarray, top_k: int,
                        chunk_loader) -> List[SearchResult]:
        """
        Search and load actual text content

        Args:
            query_embedding: Query vector
            top_k: Number of results
            chunk_loader: Function to load text from (chunk_idx, doc_idx)
        """

        # Get results
        results = self.search(query_embedding, top_k)

        # Load text for each result
        for result in results:
            try:
                text, metadata = chunk_loader(result.chunk_idx, result.doc_idx)
                result.text = text
                result.metadata.update(metadata)
            except Exception as e:
                logger.warning(f"Failed to load text for chunk {result.chunk_idx}, doc {result.doc_idx}: {e}")

        return results


def convert_to_distributed_search():
    """
    Convert existing batch files to be searchable without merging
    Just organize them properly
    """

    source_dir = Path("corpus_cache/faiss_indices/temp_chunks")

    if not source_dir.exists():
        logger.error(f"Source directory {source_dir} does not exist")
        logger.info("Run build_faiss_index_incremental.py first")
        return

    batch_files = sorted(source_dir.glob("batch_*.faiss"))

    if not batch_files:
        logger.error("No batch files found")
        return

    logger.info(f"✅ Found {len(batch_files)} batch files ready for distributed search")

    # Create index info file
    index_info = {
        'num_batches': len(batch_files),
        'batch_files': [f.name for f in batch_files],
        'total_vectors': sum(faiss.read_index(str(f)).ntotal for f in batch_files),
        'search_mode': 'distributed'
    }

    info_path = source_dir / "index_info.json"
    import json
    with open(info_path, 'w') as f:
        json.dump(index_info, f, indent=2)

    logger.info(f"✅ Index info saved to {info_path}")
    logger.info(f"📊 Total vectors: {index_info['total_vectors']:,}")
    logger.info("\n🎉 Ready for distributed search! No merging needed.")


if __name__ == "__main__":
    # Test distributed search
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "convert":
        convert_to_distributed_search()
    else:
        # Test search
        logger.info("🧪 Testing distributed FAISS search...")

        try:
            searcher = ChunkedFAISSSearcher()

            # Random test query
            test_query = np.random.randn(searcher.dimension).astype('float32')
            results = searcher.search(test_query, top_k=5)

            logger.info(f"✅ Found {len(results)} results")
            for i, r in enumerate(results, 1):
                logger.info(f"  {i}. Score: {r.score:.4f}, Chunk: {r.chunk_idx}, Doc: {r.doc_idx}")

        except Exception as e:
            logger.error(f"Search failed: {e}")
            logger.info("\nRun 'python chunked_faiss_searcher.py convert' first")