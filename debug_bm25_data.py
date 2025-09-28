#!/usr/bin/env python3
"""
Debug BM25 data to see what's actually there
"""

import pickle
import json
import numpy as np
from pathlib import Path
from scipy.sparse import load_npz

def debug_bm25():
    """Debug BM25 index data"""

    bm25_dir = Path("corpus_cache/bm25_index_incremental")

    # 1. Check metadata
    print("=== BM25 Metadata ===")
    with open(bm25_dir / "bm25_metadata.json", 'r') as f:
        metadata = json.load(f)
    print(f"Metadata: {metadata}")

    # 2. Check stats.pkl (first 100KB only)
    print("\n=== Stats File ===")
    try:
        with open(bm25_dir / "stats.pkl", 'rb') as f:
            # Read in chunks to avoid memory issues
            chunk = f.read(1024 * 100)  # First 100KB
            print(f"Stats file size: {(bm25_dir / 'stats.pkl').stat().st_size / 1024 / 1024:.1f} MB")
            # Don't load the whole file - it's too big
    except Exception as e:
        print(f"Error reading stats: {e}")

    # 3. Check vocab
    print("\n=== Vocabulary ===")
    try:
        with open(bm25_dir / "vocab.pkl", 'rb') as f:
            vocab_data = pickle.load(f)
        print(f"Vocab keys: {list(vocab_data.keys())}")
        if 'vocab' in vocab_data:
            print(f"Vocab size: {len(vocab_data['vocab'])}")
            # Show first few terms
            sample_terms = list(vocab_data['vocab'].keys())[:10]
            print(f"Sample terms: {sample_terms}")
    except Exception as e:
        print(f"Error reading vocab: {e}")

    # 4. Check first batch
    print("\n=== First Batch ===")
    tf_dir = bm25_dir / "tf_batches"
    try:
        # Load first TF matrix
        batch_file = tf_dir / "batch_00000.npz"
        if batch_file.exists():
            tf_matrix = load_npz(batch_file)
            print(f"TF matrix shape: {tf_matrix.shape}")
            print(f"TF matrix type: {type(tf_matrix)}")
            print(f"Non-zero elements: {tf_matrix.nnz}")

        # Load first IDs
        ids_file = tf_dir / "batch_00000_ids.pkl"
        if ids_file.exists():
            with open(ids_file, 'rb') as f:
                doc_ids = pickle.load(f)
            print(f"Document IDs count: {len(doc_ids)}")
            print(f"Sample IDs: {doc_ids[:5] if len(doc_ids) > 5 else doc_ids}")

    except Exception as e:
        print(f"Error reading first batch: {e}")

    # 5. Count total batches
    print("\n=== Batch Count ===")
    batch_files = list(tf_dir.glob("batch_*.npz"))
    print(f"Total batch files: {len(batch_files)}")

    # Estimate total documents
    estimated_docs = len(batch_files) * 10000  # Assuming 10k per batch
    print(f"Estimated documents (if 10k per batch): {estimated_docs:,}")

if __name__ == "__main__":
    debug_bm25()