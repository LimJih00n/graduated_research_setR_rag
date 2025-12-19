"""
Fast BM25 Searcher with optimizations for large-scale search
"""
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from loguru import logger
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import heapq
from scipy.sparse import load_npz

class FastBM25Searcher:
    """Optimized BM25 searcher with parallel batch processing"""

    def __init__(self, index_dir: str = "./indices/bm25_index",
                 max_workers: int = 8,
                 early_termination_threshold: float = 0.01):
        """
        Initialize fast BM25 searcher

        Args:
            index_dir: Directory containing BM25 index
            max_workers: Number of parallel workers for batch processing
            early_termination_threshold: Skip docs with very low scores
        """
        self.index_dir = Path(index_dir)
        self.max_workers = max_workers
        self.early_termination = early_termination_threshold

        # Load metadata
        meta_file = self.index_dir / "metadata.pkl"
        with open(meta_file, 'rb') as f:
            metadata = pickle.load(f)

        self.num_docs = metadata['num_docs']
        self.num_batches = metadata['num_batches']
        self.vocab = metadata['vocab']
        self.idf_scores = metadata['idf_scores']
        self.doc_lengths = np.array(metadata['doc_lengths'])
        self.avgdl = metadata['avgdl']
        self.doc_ids = metadata.get('doc_ids', list(range(self.num_docs)))

        # BM25 parameters
        self.k1 = 1.2
        self.b = 0.75

        # Cache for loaded batches (LRU-style)
        self.batch_cache = {}
        self.cache_size = 20  # Keep 20 batches in memory

        logger.info(f"FastBM25 initialized: {self.num_docs:,} docs, {len(self.vocab):,} terms")
        logger.info(f"Using {max_workers} workers for parallel search")

    def compute_query_vector(self, query: str) -> Dict[int, float]:
        """Compute optimized query vector"""
        # Tokenize
        tokens = query.lower().split()

        # Count term frequencies
        tf_counts = {}
        for token in tokens:
            if token in self.vocab:
                term_idx = self.vocab[token]
                tf_counts[term_idx] = tf_counts.get(term_idx, 0) + 1

        # Compute query weights - only for terms that exist
        query_vector = {}
        for term_idx, tf in tf_counts.items():
            # Get IDF directly by term index lookup
            term = next((k for k, v in self.vocab.items() if v == term_idx), None)
            if term:
                idf = self.idf_scores.get(term, 0)
                if idf > 0:  # Only include terms with positive IDF
                    query_vector[term_idx] = tf * idf

        return query_vector

    def load_batch(self, batch_idx: int):
        """Load batch with caching"""
        if batch_idx in self.batch_cache:
            return self.batch_cache[batch_idx]

        tf_dir = self.index_dir / "tf_batches"
        batch_file = tf_dir / f"batch_{batch_idx:05d}.npz"

        if not batch_file.exists():
            return None

        # Load sparse matrix
        tf_matrix = load_npz(batch_file)

        # Update cache (simple LRU)
        if len(self.batch_cache) >= self.cache_size:
            # Remove oldest
            oldest = next(iter(self.batch_cache))
            del self.batch_cache[oldest]

        self.batch_cache[batch_idx] = tf_matrix
        return tf_matrix

    def search_batch_fast(self, args: Tuple[int, Dict[int, float], int]) -> List[Tuple[float, int]]:
        """Fast batch search with early termination"""
        batch_idx, query_vector, top_k_batch = args

        # Load batch
        tf_matrix = self.load_batch(batch_idx)
        if tf_matrix is None:
            return []

        # Compute doc offset
        batch_start = batch_idx * 10000
        n_docs = tf_matrix.shape[0]

        # Extract only needed columns (query terms)
        query_terms = list(query_vector.keys())
        if not query_terms:
            return []

        # Filter to valid term indices
        valid_terms = [t for t in query_terms if t < tf_matrix.shape[1]]
        if not valid_terms:
            return []

        # Get sub-matrix for query terms only
        query_tf = tf_matrix[:, valid_terms].tocsr()

        # Vectorized BM25 computation
        scores = np.zeros(n_docs)

        for i, term_idx in enumerate(valid_terms):
            query_weight = query_vector[term_idx]

            # Get term frequencies for all docs
            tf_col = query_tf[:, i].toarray().flatten()

            # Skip if no documents contain this term
            if tf_col.sum() == 0:
                continue

            # Vectorized BM25 scoring
            doc_lens = self.doc_lengths[batch_start:batch_start + n_docs]

            # BM25 formula (vectorized)
            norm_factor = self.k1 * (1 - self.b + self.b * doc_lens / self.avgdl)
            term_scores = (tf_col * (self.k1 + 1)) / (tf_col + norm_factor)

            # Apply query weight
            scores += query_weight * term_scores

        # Get top-k from this batch
        # Use argpartition for faster top-k selection
        if len(scores) > top_k_batch:
            top_indices = np.argpartition(scores, -top_k_batch)[-top_k_batch:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        else:
            top_indices = np.argsort(scores)[::-1]

        # Create results with global doc indices
        results = []
        for local_idx in top_indices:
            score = scores[local_idx]
            if score > self.early_termination:  # Early termination for very low scores
                global_idx = batch_start + local_idx
                results.append((score, global_idx))

        return results

    def search(self, query: str, top_k: int = 100) -> List[Dict]:
        """
        Fast parallel BM25 search

        Returns list of dicts with doc_id and score
        """
        start_time = time.time()

        # Compute query vector
        query_vector = self.compute_query_vector(query)

        if not query_vector:
            logger.warning("No valid terms in query")
            return []

        # Prepare batch tasks
        batch_tasks = []
        for batch_idx in range(self.num_batches):
            # Each batch should return more candidates for better recall
            batch_tasks.append((batch_idx, query_vector, top_k * 2))

        # Parallel batch processing
        all_scores = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self.search_batch_fast, task): task
                      for task in batch_tasks}

            for future in as_completed(futures):
                try:
                    batch_results = future.result()
                    all_scores.extend(batch_results)

                    # Keep memory usage low
                    if len(all_scores) > top_k * 10:
                        all_scores = heapq.nlargest(top_k * 5, all_scores)
                except Exception as e:
                    logger.error(f"Batch search failed: {e}")

        # Get final top-k
        all_scores = heapq.nlargest(top_k, all_scores)

        # Format results
        results = []
        for score, doc_idx in all_scores:
            doc_id = self.doc_ids[doc_idx] if doc_idx < len(self.doc_ids) else f"doc_{doc_idx}"
            results.append({
                'doc_id': doc_id,
                'score': float(score),
                'metadata': {'doc_idx': doc_idx}
            })

        elapsed = time.time() - start_time
        logger.info(f"BM25 search completed in {elapsed:.2f}s, found {len(results)} results")

        return results


class HybridSearchOptimizer:
    """Optimized hybrid search with intelligent routing"""

    def __init__(self, cohere_searcher, bm25_searcher):
        self.cohere = cohere_searcher
        self.bm25 = bm25_searcher

    def should_use_bm25(self, query: str) -> bool:
        """Determine if BM25 would be beneficial for this query"""

        # Use BM25 for queries with:
        # 1. Proper names (capitalized words)
        # 2. Specific numbers or dates
        # 3. Technical terms or acronyms

        tokens = query.split()

        # Check for proper names
        has_proper_names = sum(1 for t in tokens if t[0].isupper()) >= 2

        # Check for numbers
        has_numbers = any(any(c.isdigit() for c in t) for t in tokens)

        # Check for acronyms (all caps, length > 1)
        has_acronyms = any(t.isupper() and len(t) > 1 for t in tokens)

        # Decision
        return has_proper_names or has_numbers or has_acronyms

    def adaptive_hybrid_search(self, query: str, top_k: int = 100) -> List[Dict]:
        """Adaptive hybrid search based on query characteristics"""

        # Always get Cohere results (fast with FAISS)
        cohere_results = self.cohere.search(query, top_k)

        # Conditionally use BM25
        if self.should_use_bm25(query):
            logger.info("Query contains names/numbers - using hybrid search")
            bm25_results = self.bm25.search(query, top_k)

            # Merge with reciprocal rank fusion
            return self.reciprocal_rank_fusion(
                cohere_results, bm25_results, top_k
            )
        else:
            logger.info("Query is semantic - using Cohere only")
            return cohere_results

    def reciprocal_rank_fusion(self, results1: List[Dict], results2: List[Dict],
                               top_k: int, k: int = 60) -> List[Dict]:
        """Reciprocal Rank Fusion for combining results"""

        # Calculate RRF scores
        rrf_scores = {}

        # Process first result set
        for rank, result in enumerate(results1):
            doc_id = result['doc_id']
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (k + rank + 1)

        # Process second result set
        for rank, result in enumerate(results2):
            doc_id = result['doc_id']
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (k + rank + 1)

        # Sort by RRF score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        # Create final results
        doc_map = {r['doc_id']: r for r in results1 + results2}

        final_results = []
        for doc_id, rrf_score in sorted_docs[:top_k]:
            result = doc_map[doc_id].copy()
            result['rrf_score'] = rrf_score
            final_results.append(result)

        return final_results