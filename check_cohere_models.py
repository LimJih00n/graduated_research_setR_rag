#!/usr/bin/env python3
"""
Check which Cohere embedding model was used for the stored embeddings
"""

import numpy as np
from pathlib import Path
import json
from loguru import logger

def check_stored_embeddings():
    """Check dimension of stored embeddings"""

    # Load first chunk to check dimensions
    base_dir = Path("corpus_cache/precomputed_embeddings/cohere_chunked")
    master_index = base_dir / "master_index.json"

    with open(master_index, 'r', encoding='utf-8') as f:
        index = json.load(f)

    first_chunk = index['chunks'][0]
    chunk_dir = base_dir / first_chunk['directory']

    # Find Cohere embedding file
    for emb_info in first_chunk['embeddings']:
        if emb_info['model'] == 'cohere':
            emb_file = chunk_dir / emb_info['file']
            embeddings = np.load(emb_file)

            logger.info(f"Stored embeddings shape: {embeddings.shape}")
            logger.info(f"Dimension: {embeddings.shape[1]}")
            logger.info(f"Model used: {emb_info['model']}")

            # The stored embeddings are 768-dimensional
            # This means they used the old Cohere model
            # NOT embed-english-v3.0 (which is 1024-dim)
            # NOT embed-english-light-v3.0 (which is 384-dim)
            # LIKELY embed-english-v2.0 or embed-multilingual-v2.0 (768-dim)

            return embeddings.shape[1]

if __name__ == "__main__":
    dim = check_stored_embeddings()

    print("\n" + "="*60)
    print("COHERE MODEL DETECTION")
    print("="*60)

    if dim == 768:
        print("✅ Stored embeddings are 768-dimensional")
        print("📌 This matches embed-english-v2.0 or embed-multilingual-v2.0")
        print("\n⚠️ IMPORTANT: The current Cohere API defaults to v3.0 models!")
        print("   embed-english-v3.0 = 1024 dimensions")
        print("   embed-english-light-v3.0 = 384 dimensions")
        print("\n🔧 SOLUTION: Need to find exact model name used for encoding")
    elif dim == 1024:
        print("Stored embeddings are 1024-dimensional (v3.0)")
    elif dim == 384:
        print("Stored embeddings are 384-dimensional (light v3.0)")
    else:
        print(f"Unknown dimension: {dim}")