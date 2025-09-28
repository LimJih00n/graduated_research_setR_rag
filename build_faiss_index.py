#!/usr/bin/env python3
"""
Build FAISS index from chunked embeddings for fast similarity search
This converts 500+ seconds search to <1 second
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

def build_faiss_index():
    """Build FAISS index from Cohere chunked embeddings"""

    logger.info("=" * 80)
    logger.info("🚀 Building FAISS Index for Fast Search")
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
    logger.info(f"✅ Found {total_docs:,} documents in {total_chunks} chunks")

    # Get embedding dimension from first chunk
    first_chunk = master_index['chunks'][0]
    chunk_dir = base_dir / first_chunk['directory']

    # Find embedding file for Cohere model
    embedding_file = None
    for emb_info in first_chunk['embeddings']:
        if emb_info['model'] == 'cohere':
            embedding_file = chunk_dir / emb_info['file']
            break

    if not embedding_file:
        logger.error("❌ No Cohere embeddings found")
        return

    # Get dimension
    sample_embeddings = np.load(embedding_file)
    dimension = sample_embeddings.shape[1]
    logger.info(f"📐 Embedding dimension: {dimension}")

    # Initialize FAISS index
    logger.info("🔨 Creating FAISS index...")

    # Use IndexFlatIP for inner product (cosine similarity with normalized vectors)
    # For 35M vectors, we'll use IndexIVFFlat for efficiency
    nlist = 4096  # Number of clusters

    # Create quantizer
    quantizer = faiss.IndexFlatIP(dimension)

    # Create IVF index
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)

    # For GPU acceleration (if available)
    if faiss.get_num_gpus() > 0:
        logger.info("🎮 GPU detected, using GPU acceleration")
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)

    # Collect all embeddings and metadata
    logger.info("📊 Loading all embeddings...")
    all_embeddings = []
    all_metadata = []  # Store (chunk_idx, doc_idx) pairs

    start_time = time.time()

    for chunk_idx, chunk_info in enumerate(master_index['chunks']):
        if chunk_idx % 10 == 0:
            logger.info(f"  Progress: {chunk_idx}/{total_chunks} chunks loaded")

        chunk_dir = base_dir / chunk_info['directory']

        # Load passages for metadata
        with open(chunk_dir / chunk_info['passages_file'], 'rb') as f:
            passages = pickle.load(f)

        # Find Cohere embeddings
        embedding_file = None
        for emb_info in chunk_info['embeddings']:
            if emb_info['model'] == 'cohere':
                embedding_file = chunk_dir / emb_info['file']
                break

        if not embedding_file:
            continue

        # Load embeddings
        embeddings = np.load(embedding_file)

        # Normalize for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1
        embeddings_norm = embeddings / norms

        # Add to collection
        all_embeddings.append(embeddings_norm)

        # Store metadata (chunk_idx, doc_indices)
        for doc_idx in range(len(embeddings)):
            all_metadata.append((chunk_idx, doc_idx))

        # Memory management
        if chunk_idx % 50 == 0:
            gc.collect()

    # Concatenate all embeddings
    logger.info("🔗 Concatenating embeddings...")
    all_embeddings = np.vstack(all_embeddings).astype('float32')
    logger.info(f"✅ Total embeddings shape: {all_embeddings.shape}")

    # Train the index (for IVF)
    logger.info("🎓 Training FAISS index...")
    train_size = min(100000, len(all_embeddings))
    train_indices = np.random.choice(len(all_embeddings), train_size, replace=False)
    index.train(all_embeddings[train_indices])

    # Add vectors to index
    logger.info("➕ Adding vectors to index...")
    batch_size = 100000
    for i in range(0, len(all_embeddings), batch_size):
        batch = all_embeddings[i:i+batch_size]
        index.add(batch)
        if i % (batch_size * 10) == 0:
            logger.info(f"  Added {i:,}/{len(all_embeddings):,} vectors")

    logger.info(f"✅ Index built with {index.ntotal:,} vectors")

    # Save index and metadata
    logger.info("💾 Saving FAISS index...")

    # Move index back to CPU for saving
    if faiss.get_num_gpus() > 0:
        index = faiss.index_gpu_to_cpu(index)

    # Save FAISS index
    faiss_index_path = faiss_output_dir / "cohere_index.faiss"
    faiss.write_index(index, str(faiss_index_path))
    logger.info(f"✅ FAISS index saved to {faiss_index_path}")

    # Save metadata
    metadata_path = faiss_output_dir / "cohere_metadata.pkl"
    with open(metadata_path, 'wb') as f:
        pickle.dump({
            'metadata': all_metadata,
            'dimension': dimension,
            'total_docs': len(all_metadata),
            'master_index_path': str(master_index_path)
        }, f)
    logger.info(f"✅ Metadata saved to {metadata_path}")

    elapsed = time.time() - start_time
    logger.info(f"\n🎉 FAISS index built successfully in {elapsed:.2f} seconds!")
    logger.info(f"   Index size: {faiss_index_path.stat().st_size / 1024**3:.2f} GB")
    logger.info("=" * 80)

    # Test the index
    logger.info("\n🧪 Testing FAISS index...")
    test_query = np.random.randn(1, dimension).astype('float32')
    test_query = test_query / np.linalg.norm(test_query)

    start = time.time()
    D, I = index.search(test_query, 10)
    search_time = time.time() - start

    logger.info(f"✅ Test search completed in {search_time*1000:.2f}ms")
    logger.info(f"   Top 10 scores: {D[0]}")

    return str(faiss_index_path), str(metadata_path)


if __name__ == "__main__":
    try:
        build_faiss_index()
    except Exception as e:
        logger.error(f"❌ Failed to build FAISS index: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)