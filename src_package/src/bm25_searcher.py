#!/usr/bin/env python3
"""
BM25 searcher for Wikipedia corpus
Fast keyword-based search using sparse retrieval
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from loguru import logger
import time

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False
    logger.warning("rank-bm25 not installed. Install with: pip install rank-bm25")

@dataclass
class BM25SearchResult:
    doc_id: str
    text: str
    score: float
    metadata: dict

class BM25Searcher:
    def __init__(self, corpus_path: Path = None, cache_dir: Path = None):
        """
        Initialize BM25 searcher

        Args:
            corpus_path: Path to corpus JSON files
            cache_dir: Directory to cache BM25 index
        """
        self.corpus_path = corpus_path or Path("corpus_cache/chunks")
        self.cache_dir = cache_dir or Path("corpus_cache/bm25_index")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.bm25 = None
        self.documents = []
        self.doc_ids = []

        # Try to load from cache
        self.index_file = self.cache_dir / "bm25_index.pkl"
        self.docs_file = self.cache_dir / "bm25_docs.pkl"

        if self.index_file.exists() and self.docs_file.exists():
            self._load_index()
        else:
            logger.info("BM25 index not found. Building from corpus...")
            self._build_index()

    def _load_index(self):
        """Load pre-built BM25 index from cache"""
        logger.info("Loading BM25 index from cache...")
        start = time.time()

        with open(self.index_file, 'rb') as f:
            self.bm25 = pickle.load(f)

        with open(self.docs_file, 'rb') as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.doc_ids = data['doc_ids']

        elapsed = time.time() - start
        logger.info(f"Loaded BM25 index with {len(self.documents):,} documents in {elapsed:.2f}s")

    def _build_index(self):
        """Build BM25 index from corpus"""
        if not HAS_BM25:
            raise ImportError("rank-bm25 required for building index")

        logger.info("Building BM25 index from corpus...")
        start = time.time()

        # Load documents from chunks
        tokenized_docs = []
        chunk_files = list(self.corpus_path.glob("chunk_*.json"))[:100]  # Start with 100 chunks for testing

        logger.info(f"Loading {len(chunk_files)} chunk files...")

        for chunk_file in chunk_files:
            with open(chunk_file, 'r', encoding='utf-8') as f:
                chunk_data = json.load(f)

                for doc_id, content in chunk_data.items():
                    # Extract text
                    if isinstance(content, dict):
                        text = content.get('text', '') or content.get('content', '')
                    else:
                        text = str(content)

                    # Simple tokenization (can be improved)
                    tokens = text.lower().split()

                    if tokens:  # Only add non-empty documents
                        tokenized_docs.append(tokens)
                        self.documents.append(text)
                        self.doc_ids.append(doc_id)

        logger.info(f"Building BM25 index for {len(tokenized_docs):,} documents...")

        # Build BM25 index
        self.bm25 = BM25Okapi(tokenized_docs)

        # Save to cache
        logger.info("Saving BM25 index to cache...")
        with open(self.index_file, 'wb') as f:
            pickle.dump(self.bm25, f)

        with open(self.docs_file, 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'doc_ids': self.doc_ids
            }, f)

        elapsed = time.time() - start
        logger.info(f"Built and saved BM25 index in {elapsed:.2f}s")

    def search(self, query: str, top_k: int = 20) -> List[BM25SearchResult]:
        """
        Search using BM25

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of search results
        """
        if not self.bm25:
            raise ValueError("BM25 index not initialized")

        logger.info(f"BM25 search: '{query[:50]}...'")
        start = time.time()

        # Tokenize query (same as documents)
        query_tokens = query.lower().split()

        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)

        # Get top-k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]

        # Create results
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include documents with positive scores
                result = BM25SearchResult(
                    doc_id=self.doc_ids[idx],
                    text=self.documents[idx],
                    score=float(scores[idx]),
                    metadata={'bm25_rank': len(results) + 1}
                )
                results.append(result)

        elapsed = time.time() - start
        logger.info(f"Found {len(results)} results in {elapsed:.3f}s")

        return results

    def hybrid_search(self, query: str, cohere_results: List[Dict],
                     bm25_weight: float = 0.5, top_k: int = 20) -> List[Dict]:
        """
        Combine BM25 and Cohere results

        Args:
            query: Search query
            cohere_results: Results from Cohere search
            bm25_weight: Weight for BM25 scores (0-1)
            top_k: Number of final results

        Returns:
            Combined and re-ranked results
        """
        # Get BM25 results
        bm25_results = self.search(query, top_k=top_k*2)  # Get more for merging

        # Normalize scores
        if bm25_results:
            max_bm25 = max(r.score for r in bm25_results)
            for r in bm25_results:
                r.score = r.score / max_bm25 if max_bm25 > 0 else 0

        if cohere_results:
            max_cohere = max(r.get('score', 0) for r in cohere_results)
            for r in cohere_results:
                r['score'] = r.get('score', 0) / max_cohere if max_cohere > 0 else 0

        # Combine results
        combined = {}

        # Add BM25 results
        for r in bm25_results:
            combined[r.doc_id] = {
                'doc_id': r.doc_id,
                'text': r.text,
                'bm25_score': r.score * bm25_weight,
                'cohere_score': 0,
                'metadata': r.metadata
            }

        # Add/update with Cohere results
        cohere_weight = 1 - bm25_weight
        for r in cohere_results:
            doc_id = r.get('doc_id', '')
            if doc_id in combined:
                combined[doc_id]['cohere_score'] = r.get('score', 0) * cohere_weight
            else:
                combined[doc_id] = {
                    'doc_id': doc_id,
                    'text': r.get('text', ''),
                    'bm25_score': 0,
                    'cohere_score': r.get('score', 0) * cohere_weight,
                    'metadata': r.get('metadata', {})
                }

        # Calculate final scores and sort
        final_results = []
        for doc_id, doc in combined.items():
            doc['score'] = doc['bm25_score'] + doc['cohere_score']
            final_results.append(doc)

        final_results.sort(key=lambda x: x['score'], reverse=True)

        return final_results[:top_k]


# Quick test
if __name__ == "__main__":
    # Install rank-bm25 if needed
    import subprocess
    import sys

    if not HAS_BM25:
        print("Installing rank-bm25...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "rank-bm25"])
        print("Please restart the script")
        exit()

    # Test search
    searcher = BM25Searcher()

    test_queries = [
        "Scott Derrickson Ed Wood nationality",
        "American director filmmaker",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        results = searcher.search(query, top_k=5)

        for i, result in enumerate(results, 1):
            print(f"{i}. Score: {result.score:.3f}")
            print(f"   {result.text[:100]}...")