#!/usr/bin/env python3
"""
Build FAISS index with sampling for memory-constrained systems
Uses only 10% of data for practical fast search on 32GB RAM systems
"""

import json
import pickle
import numpy as np
import faiss
from pathlib import Path
import time
import gc
from loguru import logger
import sys
import random

def build_faiss_index_sampled(sample_rate=0.1):
    """
    Build FAISS index with sampling to fit in memory

    Args:
        sample_rate: Fraction of data to use (0.1 = 10% = ~3.5M documents)
    """

    logger.info("=" * 80)
    logger.info("🚀 Building FAISS Index (Sampled Mode for 32GB RAM)")
    logger.info("=" * 80)

    # Paths
    base_dir = Path("corpus_cache/precomputed_embeddings/cohere_chunked")
    master_index_path = base_dir / "master_index.json"
    faiss_output_dir = Path("corpus_cache/faiss_indices")
    faiss_output_dir.mkdir(parents=True, exist_ok=True)

    # Load master index
    logger.info("📄 Loading master index...")
    with open(master_index_path, 'r', encoding='utf-8') as f:
        master_index = json.load(f)

    total_docs = master_index['total_documents']
    total_chunks = master_index['total_chunks']
    sampled_docs = int(total_docs * sample_rate)

    logger.info(f"✅ Found {total_docs:,} documents in {total_chunks} chunks")
    logger.info(f"📊 Sampling {sample_rate*100:.1f}% = ~{sampled_docs:,} documents")
    logger.info(f"💾 Estimated memory usage: ~{sampled_docs * 768 * 4 / (1024**3):.1f} GB")

    # Get embedding dimension
    first_chunk = master_index['chunks'][0]
    chunk_dir = base_dir / first_chunk['directory']

    embedding_file = None
    for emb_info in first_chunk['embeddings']:
        if emb_info['model'] == 'cohere':
            embedding_file = chunk_dir / emb_info['file']
            break

    sample_embeddings = np.load(embedding_file)
    dimension = sample_embeddings.shape[1]
    logger.info(f"📐 Embedding dimension: {dimension}")

    # Initialize FAISS index
    logger.info("🔨 Creating FAISS index with IVF for efficiency...")

    # Use IVF with fewer clusters for sampled data
    nlist = 1024  # Number of clusters (less than before)

    # Create quantizer and IVF index
    quantizer = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)

    # Collect sampled embeddings
    all_embeddings = []
    all_metadata = []

    # Calculate documents per chunk to sample
    docs_per_chunk = 100000  # Each chunk has 100k docs
    sample_per_chunk = int(docs_per_chunk * sample_rate)

    logger.info(f"📦 Sampling {sample_per_chunk:,} documents per chunk...")
    start_time = time.time()

    for chunk_idx in range(total_chunks):
        if chunk_idx % 20 == 0:
            logger.info(f"\n📍 Progress: Chunk {chunk_idx}/{total_chunks} ({chunk_idx*100/total_chunks:.1f}%)")
            logger.info(f"   Current samples: {len(all_embeddings) * sample_per_chunk:,}")

            # Memory check
            current_memory_gb = len(all_embeddings) * sample_per_chunk * dimension * 4 / (1024**3)
            logger.info(f"   Memory used: ~{current_memory_gb:.1f} GB")

        chunk_info = master_index['chunks'][chunk_idx]
        chunk_dir = base_dir / chunk_info['directory']

        # Find Cohere embeddings
        embedding_file = None
        for emb_info in chunk_info['embeddings']:
            if emb_info['model'] == 'cohere':
                embedding_file = chunk_dir / emb_info['file']
                break

        if not embedding_file:
            continue

        try:
            # Load embeddings
            embeddings = np.load(embedding_file)

            # Random sampling of indices
            total_in_chunk = len(embeddings)
            sample_indices = np.random.choice(
                total_in_chunk,
                min(sample_per_chunk, total_in_chunk),
                replace=False
            )
            sample_indices = np.sort(sample_indices)

            # Get sampled embeddings
            sampled_embeddings = embeddings[sample_indices]

            # Normalize for cosine similarity
            norms = np.linalg.norm(sampled_embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            sampled_embeddings_norm = sampled_embeddings / norms

            # Add to collection
            all_embeddings.append(sampled_embeddings_norm.astype('float32'))

            # Store metadata (chunk_idx, doc_idx)
            for doc_idx in sample_indices:
                all_metadata.append((chunk_idx, int(doc_idx)))

            # Clear memory immediately
            del embeddings
            del sampled_embeddings
            gc.collect()

        except Exception as e:
            logger.error(f"❌ Failed to process chunk {chunk_idx}: {e}")
            continue

    # Concatenate all sampled embeddings
    logger.info("\n🔗 Concatenating sampled embeddings...")
    all_embeddings_array = np.vstack(all_embeddings).astype('float32')
    logger.info(f"✅ Total sampled shape: {all_embeddings_array.shape}")

    # Clear list to save memory
    del all_embeddings
    gc.collect()

    # Train the IVF index
    logger.info("🎓 Training FAISS index on samples...")
    train_size = min(100000, len(all_embeddings_array))
    index.train(all_embeddings_array[:train_size])

    # Add vectors to index in batches
    logger.info("➕ Adding vectors to index...")
    batch_size = 100000
    for i in range(0, len(all_embeddings_array), batch_size):
        batch = all_embeddings_array[i:i+batch_size]
        index.add(batch)
        if i % 500000 == 0:
            logger.info(f"   Added {i:,}/{len(all_embeddings_array):,} vectors")

    logger.info(f"\n✅ Index built with {index.ntotal:,} vectors")

    # Save index and metadata
    logger.info("💾 Saving FAISS index...")

    # Save FAISS index
    faiss_index_path = faiss_output_dir / "cohere_index_sampled.faiss"
    faiss.write_index(index, str(faiss_index_path))
    logger.info(f"✅ FAISS index saved to {faiss_index_path}")

    # Save metadata
    metadata_path = faiss_output_dir / "cohere_metadata_sampled.pkl"
    with open(metadata_path, 'wb') as f:
        pickle.dump({
            'metadata': all_metadata,
            'dimension': dimension,
            'total_docs': len(all_metadata),
            'sample_rate': sample_rate,
            'master_index_path': str(master_index_path)
        }, f)
    logger.info(f"✅ Metadata saved to {metadata_path}")

    elapsed = time.time() - start_time
    logger.info(f"\n🎉 FAISS index built successfully in {elapsed/60:.1f} minutes!")
    logger.info(f"   Index size: {faiss_index_path.stat().st_size / 1024**3:.2f} GB")
    logger.info(f"   Total vectors: {index.ntotal:,} (sampled from {total_docs:,})")
    logger.info("=" * 80)

    # Test the index
    logger.info("\n🧪 Testing FAISS index...")
    test_query = np.random.randn(1, dimension).astype('float32')
    test_query = test_query / np.linalg.norm(test_query)

    start = time.time()
    D, I = index.search(test_query, 10)
    search_time = time.time() - start

    logger.info(f"✅ Test search completed in {search_time*1000:.2f}ms")
    logger.info(f"   Top score: {D[0][0]:.4f}")

    return str(faiss_index_path), str(metadata_path)


if __name__ == "__main__":
    try:
        # Use 10% sampling for 32GB RAM systems
        build_faiss_index_sampled(sample_rate=0.1)
    except Exception as e:
        logger.error(f"❌ Failed to build FAISS index: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)