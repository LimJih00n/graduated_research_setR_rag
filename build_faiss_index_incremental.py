#!/usr/bin/env python3
"""
Build FAISS index incrementally - save to disk periodically to avoid memory overflow
Perfect for 32GB RAM systems processing 35M vectors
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
import shutil

def build_faiss_index_incremental():
    """Build FAISS index by saving incrementally to disk"""

    logger.info("=" * 80)
    logger.info("🚀 Building FAISS Index (Incremental Save Mode)")
    logger.info("=" * 80)

    # Paths
    base_dir = Path("corpus_cache/precomputed_embeddings/cohere_chunked")
    master_index_path = base_dir / "master_index.json"
    faiss_output_dir = Path("corpus_cache/faiss_indices")
    faiss_output_dir.mkdir(parents=True, exist_ok=True)

    # Temporary directory for incremental saves
    temp_dir = faiss_output_dir / "temp_chunks"
    temp_dir.mkdir(exist_ok=True)

    # Load master index
    logger.info("📄 Loading master index...")
    with open(master_index_path, 'r', encoding='utf-8') as f:
        master_index = json.load(f)

    total_docs = master_index['total_documents']
    total_chunks = master_index['total_chunks']
    logger.info(f"✅ Found {total_docs:,} documents in {total_chunks} chunks")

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

    # Process chunks and save each one separately
    CHUNKS_PER_INDEX = 50  # Save every 50 chunks (5M vectors)
    all_metadata = []
    start_time = time.time()

    logger.info(f"💾 Will create {(total_chunks-1)//CHUNKS_PER_INDEX + 1} partial indices...")

    for batch_idx in range(0, total_chunks, CHUNKS_PER_INDEX):
        batch_end = min(batch_idx + CHUNKS_PER_INDEX, total_chunks)

        logger.info(f"\n📦 Processing chunks {batch_idx}-{batch_end-1}")

        # Create new index for this batch
        batch_index = faiss.IndexFlatIP(dimension)
        batch_metadata = []

        for chunk_idx in range(batch_idx, batch_end):
            if chunk_idx % 10 == 0:
                logger.info(f"  Processing chunk {chunk_idx}/{total_chunks} ({chunk_idx*100/total_chunks:.1f}%)")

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

                # Normalize for cosine similarity
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1
                embeddings_norm = embeddings / norms

                # Add to batch index
                batch_index.add(embeddings_norm.astype('float32'))

                # Store metadata
                for doc_idx in range(len(embeddings)):
                    batch_metadata.append((chunk_idx, doc_idx))

                # Clear memory immediately
                del embeddings
                del embeddings_norm
                gc.collect()

            except Exception as e:
                logger.error(f"  ❌ Failed to process chunk {chunk_idx}: {e}")
                continue

        # Save this batch index to disk
        batch_file = temp_dir / f"batch_{batch_idx//CHUNKS_PER_INDEX:03d}.faiss"
        faiss.write_index(batch_index, str(batch_file))
        logger.info(f"  ✅ Saved batch index to {batch_file.name} ({batch_index.ntotal:,} vectors)")

        # Save batch metadata
        metadata_file = temp_dir / f"batch_{batch_idx//CHUNKS_PER_INDEX:03d}_metadata.pkl"
        with open(metadata_file, 'wb') as f:
            pickle.dump(batch_metadata, f)

        # Add to global metadata
        all_metadata.extend(batch_metadata)

        # Clear batch index from memory
        del batch_index
        del batch_metadata
        gc.collect()

        logger.info(f"  💾 Memory cleared, batch saved to disk")

    # Skip merging - use distributed search instead
    logger.info("\n✅ All batch indices saved successfully!")
    logger.info("🎯 Using distributed search - no merging needed")

    # Save global metadata
    metadata_path = faiss_output_dir / "cohere_metadata_distributed.pkl"
    with open(metadata_path, 'wb') as f:
        pickle.dump({
            'metadata': all_metadata,
            'dimension': dimension,
            'total_docs': len(all_metadata),
            'master_index_path': str(master_index_path),
            'index_mode': 'distributed',
            'batch_dir': str(temp_dir),
            'num_batches': len(list(temp_dir.glob("batch_*.faiss")))
        }, f)
    logger.info(f"✅ Metadata saved to {metadata_path}")

    # Create index info
    batch_files = sorted(temp_dir.glob("batch_*.faiss"))
    index_info = {
        'num_batches': len(batch_files),
        'batch_files': [f.name for f in batch_files],
        'total_vectors': sum(faiss.read_index(str(f)).ntotal for f in batch_files),
        'search_mode': 'distributed'
    }

    info_path = temp_dir / "index_info.json"
    with open(info_path, 'w') as f:
        json.dump(index_info, f, indent=2)

    logger.info(f"✅ Index info saved to {info_path}")

    # Don't delete temp files - they ARE the index!
    logger.info("\n📁 Batch files kept in: {temp_dir}")
    logger.info("   Use ChunkedFAISSSearcher for distributed search")

    elapsed = time.time() - start_time
    logger.info(f"\n🎉 FAISS index built successfully in {elapsed/60:.1f} minutes!")
    logger.info(f"   Index size: {faiss_index_path.stat().st_size / 1024**3:.2f} GB")
    logger.info(f"   Total vectors: {final_index.ntotal:,}")
    logger.info("=" * 80)

    # Test the index
    logger.info("\n🧪 Testing final FAISS index...")
    test_query = np.random.randn(1, dimension).astype('float32')
    test_query = test_query / np.linalg.norm(test_query)

    start = time.time()
    D, I = final_index.search(test_query, 10)
    search_time = time.time() - start

    logger.info(f"✅ Test search completed in {search_time*1000:.2f}ms")
    logger.info(f"   Top 10 scores: {D[0]}")

    return str(faiss_index_path), str(metadata_path)


if __name__ == "__main__":
    try:
        build_faiss_index_incremental()
    except Exception as e:
        logger.error(f"❌ Failed to build FAISS index: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)