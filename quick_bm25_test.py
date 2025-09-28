#!/usr/bin/env python3
"""
Quick BM25 test
"""

from src.bm25_searcher_full import MemoryEfficientBM25Searcher
from pathlib import Path

def test():
    bm25_path = Path("corpus_cache/bm25_index_incremental")
    searcher = MemoryEfficientBM25Searcher(index_dir=bm25_path)

    print(f"BM25 loaded: {searcher.num_docs:,} docs")
    print(f"Vocabulary: {len(searcher.vocab):,} terms")
    print(f"Batches: {searcher.num_batches}")

    # Quick search test (just first batch)
    results = searcher.search("test", top_k=3)
    print(f"Search results: {len(results)}")
    return len(results) > 0

if __name__ == "__main__":
    success = test()
    print(f"BM25 working: {success}")