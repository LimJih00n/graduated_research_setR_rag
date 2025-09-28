#!/usr/bin/env python3
"""
Memory-efficient BM25 searcher for 35M Wikipedia documents
Uses pre-built index and batch processing
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from loguru import logger
import time
import gc
from scipy.sparse import load_npz
import heapq

@dataclass
class BM25Result:
    doc_id: str
    score: float
    text: Optional[str] = None
    metadata: Dict[str, Any] = None

class MemoryEfficientBM25Searcher:
    def __init__(self, index_dir: Path, chunk_loader=None):
        """
        Initialize BM25 searcher

        Args:
            index_dir: Directory with BM25 index
            chunk_loader: Optional loader for document content
        """
        self.index_dir = Path(index_dir)
        self.chunk_loader = chunk_loader

        # Load metadata
        metadata_file = self.index_dir / "bm25_metadata.json"
        with open(metadata_file, 'r') as f:
            self.metadata = json.load(f)

        self.k1 = self.metadata['k1']
        self.b = self.metadata['b']
        self.avgdl = self.metadata['avg_doc_length']
        self.num_docs = self.metadata.get('num_documents', 0)
        # Use num_tf_batches if num_batches not available
        self.num_batches = self.metadata.get('num_batches', self.metadata.get('num_tf_batches', 0))

        # Load vocabulary
        vocab_file = self.index_dir / "vocab.pkl"
        with open(vocab_file, 'rb') as f:
            vocab_data = pickle.load(f)
            self.vocab = vocab_data['vocab']
            self.doc_freqs = vocab_data['doc_freqs']

        # Load IDF scores
        idf_file = self.index_dir / "idf_scores.pkl"
        with open(idf_file, 'rb') as f:
            self.idf_scores = pickle.load(f)

        # Load document stats
        stats_file = self.index_dir / "stats.pkl"
        with open(stats_file, 'rb') as f:
            stats = pickle.load(f)
            self.doc_lengths = stats['doc_lengths']
            self.doc_ids = stats['doc_ids']

        logger.info(f"Loaded BM25 index: {self.num_docs:,} docs, {len(self.vocab):,} terms")

    def tokenize(self, text: str) -> List[str]:
        """Simple tokenizer (must match the builder)"""
        tokens = text.lower().split()
        tokens = [
            ''.join(c for c in token if c.isalnum())
            for token in tokens
        ]
        tokens = [t for t in tokens if len(t) > 2 and len(t) < 20]
        return tokens

    def compute_query_vector(self, query: str) -> Dict[int, float]:
        """Compute query term weights"""
        tokens = self.tokenize(query)
        query_vector = {}

        # Count query term frequencies
        tf_counts = {}
        for token in tokens:
            if token in self.vocab:
                term_idx = self.vocab[token]
                tf_counts[term_idx] = tf_counts.get(term_idx, 0) + 1

        # Compute query weights with IDF
        for term_idx, tf in tf_counts.items():
            term = [k for k, v in self.vocab.items() if v == term_idx][0]
            idf = self.idf_scores.get(term, 0)
            query_vector[term_idx] = tf * idf

        return query_vector

    def search_batch(self, batch_idx: int, query_vector: Dict[int, float],
                    doc_offset: int, top_k: int) -> List[Tuple[float, int]]:
        """Search a single batch"""
        tf_dir = self.index_dir / "tf_batches"

        # Load TF matrix for this batch
        batch_file = tf_dir / f"batch_{batch_idx:05d}.npz"
        if not batch_file.exists():
            return []

        tf_matrix = load_npz(batch_file)

        # Load document IDs for this batch
        id_file = tf_dir / f"batch_{batch_idx:05d}_ids.pkl"
        with open(id_file, 'rb') as f:
            batch_doc_ids = pickle.load(f)

        # Compute BM25 scores for this batch
        scores = []
        n_docs, n_terms = tf_matrix.shape

        for local_doc_idx in range(n_docs):
            global_doc_idx = doc_offset + local_doc_idx
            doc_length = self.doc_lengths[global_doc_idx]

            # Get document's term frequencies
            doc_tf = tf_matrix.getrow(local_doc_idx)

            # Compute BM25 score
            score = 0.0
            for term_idx, query_weight in query_vector.items():
                if term_idx < n_terms:
                    tf = doc_tf[0, term_idx]
                    if tf > 0:
                        # BM25 scoring formula
                        norm_tf = (tf * (self.k1 + 1)) / (
                            tf + self.k1 * (1 - self.b + self.b * doc_length / self.avgdl)
                        )
                        score += query_weight * norm_tf

            if score > 0:
                scores.append((score, global_doc_idx))

        # Return top-k from this batch
        scores.sort(reverse=True)
        return scores[:top_k]

    def search(self, query: str, top_k: int = 20, load_text: bool = False) -> List[BM25Result]:
        """
        Search using BM25

        Args:
            query: Search query
            top_k: Number of results to return
            load_text: Whether to load document text

        Returns:
            List of BM25 results
        """
        logger.info(f"BM25 search: '{query[:50]}...'")
        start_time = time.time()

        # Compute query vector
        query_vector = self.compute_query_vector(query)

        if not query_vector:
            logger.warning("No valid terms in query")
            return []

        # Search all batches
        all_scores = []
        doc_offset = 0

        for batch_idx in range(self.num_batches):
            # Get batch size
            batch_start = batch_idx * 10000  # Assuming batch_size=10000
            batch_end = min(batch_start + 10000, self.num_docs)
            batch_size = batch_end - batch_start

            # Search this batch
            batch_scores = self.search_batch(batch_idx, query_vector, doc_offset, top_k * 2)
            all_scores.extend(batch_scores)

            doc_offset += batch_size

            # Keep only top candidates to save memory
            if len(all_scores) > top_k * 10:
                all_scores = heapq.nlargest(top_k * 10, all_scores)

            # Clear memory periodically
            if batch_idx % 100 == 0:
                gc.collect()

        # Get final top-k
        all_scores = heapq.nlargest(top_k, all_scores)

        # Create results
        results = []
        for score, doc_idx in all_scores:
            doc_id = self.doc_ids[doc_idx]

            result = BM25Result(
                doc_id=doc_id,
                score=score,
                metadata={'doc_idx': doc_idx}
            )

            # Load text if requested
            if load_text and self.chunk_loader:
                try:
                    text = self.chunk_loader.load_document(doc_id)
                    result.text = text
                except:
                    pass

            results.append(result)

        elapsed = time.time() - start_time
        logger.info(f"Found {len(results)} results in {elapsed:.2f}s")

        return results

    def hybrid_rerank(self, query: str, dense_results: List[Dict],
                     alpha: float = 0.5, top_k: int = 20) -> List[Dict]:
        """
        Hybrid reranking with dense retrieval results

        Args:
            query: Search query
            dense_results: Results from dense retrieval (e.g., Cohere)
            alpha: Weight for BM25 scores (0-1)
            top_k: Number of final results

        Returns:
            Reranked results
        """
        # Get BM25 scores
        bm25_results = self.search(query, top_k=top_k * 2)

        # Create score dictionaries
        bm25_scores = {r.doc_id: r.score for r in bm25_results}
        dense_scores = {r.get('doc_id'): r.get('score', 0) for r in dense_results}

        # Normalize scores
        if bm25_scores:
            max_bm25 = max(bm25_scores.values())
            bm25_scores = {k: v/max_bm25 for k, v in bm25_scores.items()}

        if dense_scores:
            max_dense = max(dense_scores.values())
            if max_dense > 0:
                dense_scores = {k: v/max_dense for k, v in dense_scores.items()}

        # Combine scores
        all_doc_ids = set(bm25_scores.keys()) | set(dense_scores.keys())
        combined_scores = {}

        for doc_id in all_doc_ids:
            bm25_score = bm25_scores.get(doc_id, 0)
            dense_score = dense_scores.get(doc_id, 0)
            combined_scores[doc_id] = alpha * bm25_score + (1 - alpha) * dense_score

        # Sort and create final results
        sorted_docs = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)

        # Build result list
        results = []
        dense_dict = {r.get('doc_id'): r for r in dense_results}
        bm25_dict = {r.doc_id: r for r in bm25_results}

        for doc_id, score in sorted_docs[:top_k]:
            # Prefer dense result structure if available
            if doc_id in dense_dict:
                result = dense_dict[doc_id].copy()
                result['hybrid_score'] = score
                result['bm25_score'] = bm25_scores.get(doc_id, 0)
            elif doc_id in bm25_dict:
                result = {
                    'doc_id': doc_id,
                    'text': bm25_dict[doc_id].text or '',
                    'score': score,
                    'hybrid_score': score,
                    'bm25_score': bm25_scores.get(doc_id, 0),
                    'dense_score': 0
                }
            else:
                continue

            results.append(result)

        logger.info(f"Hybrid reranking: {len(results)} results (α={alpha})")
        return results


# Usage example
if __name__ == "__main__":
    # Test the searcher
    index_dir = Path("corpus_cache/bm25_index_full")

    if not index_dir.exists():
        print(f"Index not found at {index_dir}")
        print("Please run: python build_bm25_index_full.py")
        exit(1)

    searcher = MemoryEfficientBM25Searcher(index_dir)

    # Test queries
    test_queries = [
        "Scott Derrickson Ed Wood American nationality",
        "government position woman portrayed",
        "science fantasy young adult series"
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        results = searcher.search(query, top_k=5)

        for i, result in enumerate(results, 1):
            print(f"{i}. Doc ID: {result.doc_id}, Score: {result.score:.3f}")