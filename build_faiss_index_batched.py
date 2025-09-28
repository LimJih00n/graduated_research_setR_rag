#!/usr/bin/env python3
"""
Build FAISS index from chunked embeddings with memory-efficient batched processing
Processes chunks incrementally to avoid memory overflow on 32GB systems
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

def build_faiss_index_batched():
    """Build FAISS index with batched processing to conserve memory"""

    logger.info("=" * 80)
    logger.info("🚀 Building FAISS Index (Memory Efficient Mode)")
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

    # Use IndexFlatIP for simplicity (can switch to IVF later)
    # For memory efficiency, we'll use a simple flat index first
    index = faiss.IndexFlatIP(dimension)

    # Metadata storage
    all_metadata = []  # Store (chunk_idx, doc_idx) pairs

    # Process chunks ONE AT A TIME to conserve memory
    BATCH_SIZE = 1  # Process only 1 chunk at a time (100k documents)
    start_time = time.time()

    logger.info(f"📊 Processing {total_chunks} chunks one by one...")
    logger.info(f"💡 This will take time but won't exceed memory limits")

    for chunk_idx in range(total_chunks):
        if chunk_idx % 10 == 0:
            logger.info(f"\n📦 Processing chunk {chunk_idx}/{total_chunks} ({chunk_idx*100/total_chunks:.1f}%)")
            logger.info(f"   Current index size: {index.ntotal:,} vectors")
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
            # Load embeddings for ONE chunk only
            embeddings = np.load(embedding_file)

            # Normalize for cosine similarity
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            embeddings_norm = embeddings / norms

            # Convert to float32 for FAISS
            embeddings_float32 = embeddings_norm.astype('float32')

            # Add to index immediately
            index.add(embeddings_float32)

            # Store metadata
            for doc_idx in range(len(embeddings)):
                all_metadata.append((chunk_idx, doc_idx))

            if chunk_idx % 10 == 0:
                logger.debug(f"  ✅ Chunk {chunk_idx}: {len(embeddings)} documents added")

            # Immediately clear memory after each chunk
            del embeddings
            del embeddings_norm
            del embeddings_float32
            gc.collect()

        except Exception as e:
            logger.error(f"  ❌ Failed to load chunk {chunk_idx}: {e}")
            continue

    logger.info(f"\n✅ Index built with {index.ntotal:,} vectors")

    # Save index and metadata
    logger.info("\n💾 Saving FAISS index...")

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
    logger.info(f"   Total vectors: {index.ntotal:,}")
    logger.info("=" * 80)

    # Test the index
    logger.info("\n🧪 Testing FAISS index...")
    test_query = np.random.randn(1, dimension).astype('float32')
    test_query = test_query / np.linalg.norm(test_query)

    start = time.time()
    D, I = index.search(test_query, 10)
    search_time = time.time() - start

    logger.info(f"✅ Test search completed in {search_time*1000:.2f}ms")
    logger.info(f"   Top 10 indices: {I[0]}")
    logger.info(f"   Top 10 scores: {D[0]}")

    # Memory usage estimation
    memory_usage = index.ntotal * dimension * 4 / (1024**3)
    logger.info(f"\n📊 Memory usage estimation:")
    logger.info(f"   Index in memory: ~{memory_usage:.2f} GB")
    logger.info(f"   Index on disk: {faiss_index_path.stat().st_size / 1024**3:.2f} GB")

    return str(faiss_index_path), str(metadata_path)


if __name__ == "__main__":
    try:
        build_faiss_index_batched()
    except Exception as e:
        logger.error(f"❌ Failed to build FAISS index: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)