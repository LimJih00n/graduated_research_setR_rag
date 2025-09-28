#!/usr/bin/env python3
"""
Verify FAISS index mapping - check if metadata matches actual vectors
"""

import numpy as np
import faiss
import pickle
from pathlib import Path
from loguru import logger
import json

def verify_mapping():
    """Verify that FAISS index mapping is correct"""

    logger.info("🔍 Verifying FAISS index mapping...")

    # 1. Load first batch FAISS index
    faiss_dir = Path("corpus_cache/faiss_indices/temp_chunks")
    batch_file = faiss_dir / "batch_000.faiss"
    metadata_file = faiss_dir / "batch_000_metadata.pkl"

    if not batch_file.exists():
        logger.error("FAISS batch file not found")
        return

    logger.info("Loading batch 0...")
    batch_index = faiss.read_index(str(batch_file))
    with open(metadata_file, 'rb') as f:
        batch_metadata = pickle.load(f)

    logger.info(f"Batch 0: {batch_index.ntotal} vectors, {len(batch_metadata)} metadata entries")

    # 2. Reconstruct first vector from FAISS
    faiss_vector_0 = batch_index.reconstruct(0)
    logger.info(f"FAISS vector 0 shape: {faiss_vector_0.shape}")
    logger.info(f"FAISS vector 0 norm: {np.linalg.norm(faiss_vector_0):.6f}")

    # 3. Get metadata for first vector
    chunk_idx_0, doc_idx_0 = batch_metadata[0]
    logger.info(f"Metadata[0]: chunk {chunk_idx_0}, doc {doc_idx_0}")

    # 4. Load original embedding from chunk
    base_dir = Path("corpus_cache/precomputed_embeddings/cohere_chunked")
    master_index_path = base_dir / "master_index.json"

    with open(master_index_path, 'r', encoding='utf-8') as f:
        master_index = json.load(f)

    chunk_info = master_index['chunks'][chunk_idx_0]
    chunk_dir = base_dir / chunk_info['directory']

    # Find embedding file
    embedding_file = None
    for emb_info in chunk_info['embeddings']:
        if emb_info['model'] == 'cohere':
            embedding_file = chunk_dir / emb_info['file']
            break

    # Load original embeddings
    logger.info(f"Loading original chunk {chunk_idx_0}...")
    original_embeddings = np.load(embedding_file)
    original_vector = original_embeddings[doc_idx_0]

    # Normalize original (same as in build script)
    original_norm = original_vector / np.linalg.norm(original_vector)

    logger.info(f"Original vector shape: {original_vector.shape}")
    logger.info(f"Original vector norm: {np.linalg.norm(original_vector):.6f}")
    logger.info(f"Original normalized norm: {np.linalg.norm(original_norm):.6f}")

    # 5. Compare vectors
    logger.info("\n📊 Comparing vectors...")

    # Cosine similarity
    similarity = np.dot(faiss_vector_0, original_norm)
    logger.info(f"Cosine similarity: {similarity:.6f}")

    # L2 distance
    l2_distance = np.linalg.norm(faiss_vector_0 - original_norm)
    logger.info(f"L2 distance: {l2_distance:.6f}")

    # Check if they match
    if similarity > 0.999:
        logger.info("✅ Vectors MATCH! Mapping is correct.")
    else:
        logger.error("❌ Vectors DON'T MATCH! Mapping is wrong.")

        # Show first few values
        logger.info(f"FAISS first 5 values: {faiss_vector_0[:5]}")
        logger.info(f"Original first 5 values: {original_norm[:5]}")

    # 6. Test search with known vector
    logger.info("\n🔍 Testing search with known vector...")

    # Search with the original normalized vector
    query = original_norm.astype('float32').reshape(1, -1)
    D, I = batch_index.search(query, 5)

    logger.info(f"Search results: {I[0]}")
    logger.info(f"Search scores: {D[0]}")

    if I[0][0] == 0:
        logger.info("✅ Search found correct document at index 0!")
    else:
        logger.error(f"❌ Search returned wrong index: {I[0][0]} instead of 0")

        # Check what's at the returned index
        if I[0][0] >= 0:
            found_chunk, found_doc = batch_metadata[I[0][0]]
            logger.info(f"Found: chunk {found_chunk}, doc {found_doc}")

if __name__ == "__main__":
    verify_mapping()