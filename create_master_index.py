#!/usr/bin/env python3
"""
Create master_index.json for chunked embeddings
Scans the chunk directories and creates an index file
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
import time
from loguru import logger


def create_master_index(
    base_dir: str = "corpus_cache/precomputed_embeddings/cohere_chunked",
    output_file: str = None
):
    """
    Create master index for chunked embeddings

    Args:
        base_dir: Directory containing chunk_XXXX subdirectories
        output_file: Path for master_index.json (default: base_dir/master_index.json)
    """

    base_path = Path(base_dir)

    if not base_path.exists():
        logger.error(f"Directory {base_path} does not exist")
        return

    if output_file is None:
        output_file = base_path / "master_index.json"
    else:
        output_file = Path(output_file)

    logger.info(f"Creating master index for {base_path}")
    logger.info(f"Output file: {output_file}")

    # Find all chunk directories
    chunk_dirs = sorted([d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("chunk_")])

    if not chunk_dirs:
        logger.error("No chunk directories found")
        return

    logger.info(f"Found {len(chunk_dirs)} chunk directories")

    # Build index
    index = {
        "version": "1.0",
        "created_at": time.time(),
        "base_directory": str(base_path),
        "total_chunks": len(chunk_dirs),
        "total_documents": 0,
        "chunks": []
    }

    total_docs = 0

    for chunk_dir in chunk_dirs:
        logger.info(f"Processing {chunk_dir.name}...")

        chunk_info = {
            "chunk_index": int(chunk_dir.name.split('_')[1]),
            "directory": chunk_dir.name,
            "passages_file": None,
            "embeddings": [],
            "num_documents": 0,
            "metadata": {}
        }

        # Find passages file
        passages_file = chunk_dir / "passages.pkl"
        if passages_file.exists():
            chunk_info["passages_file"] = passages_file.name

            # Load to get document count
            try:
                with open(passages_file, 'rb') as f:
                    passages_data = pickle.load(f)

                if isinstance(passages_data, dict):
                    if 'texts' in passages_data:
                        num_docs = len(passages_data['texts'])
                    elif 'passages' in passages_data:
                        num_docs = len(passages_data['passages'])
                    else:
                        num_docs = len(passages_data)
                elif isinstance(passages_data, list):
                    num_docs = len(passages_data)
                else:
                    num_docs = 0

                chunk_info["num_documents"] = num_docs
                chunk_info["metadata"]["docs_in_chunk"] = num_docs
                total_docs += num_docs

                logger.debug(f"  Found {num_docs} documents in passages file")

            except Exception as e:
                logger.warning(f"  Could not read passages file: {e}")

        # Find embedding files
        for file in chunk_dir.glob("*.npy"):
            # Extract model name from filename
            # Expected format: embeddings_ModelName.npy
            if file.name.startswith("embeddings_"):
                model_name = file.stem.replace("embeddings_", "")
            else:
                model_name = file.stem

            # Get embedding dimensions
            try:
                embeddings = np.load(file, mmap_mode='r')
                shape = embeddings.shape
                dtype = str(embeddings.dtype)

                embedding_info = {
                    "model": model_name,
                    "file": file.name,
                    "shape": shape,
                    "dtype": dtype,
                    "dimensions": shape[1] if len(shape) > 1 else 0
                }

                chunk_info["embeddings"].append(embedding_info)

                logger.debug(f"  Found embeddings: {model_name} with shape {shape}")

            except Exception as e:
                logger.warning(f"  Could not read embedding file {file.name}: {e}")

        # Add chunk to index
        index["chunks"].append(chunk_info)

    # Update totals
    index["total_documents"] = total_docs

    # Get available models
    all_models = set()
    for chunk in index["chunks"]:
        for emb in chunk["embeddings"]:
            all_models.add(emb["model"])

    index["available_models"] = list(all_models)

    # Add statistics
    index["statistics"] = {
        "average_docs_per_chunk": total_docs / len(chunk_dirs) if chunk_dirs else 0,
        "total_chunks": len(chunk_dirs),
        "total_documents": total_docs,
        "models": list(all_models)
    }

    # Save index
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(index, f, indent=2)

    logger.info("=" * 60)
    logger.info("✅ Master index created successfully!")
    logger.info(f"   Total chunks: {len(chunk_dirs)}")
    logger.info(f"   Total documents: {total_docs:,}")
    logger.info(f"   Available models: {', '.join(all_models)}")
    logger.info(f"   Index saved to: {output_file}")
    logger.info("=" * 60)

    return index


def verify_index(index_file: str):
    """Verify that the index file is valid and usable"""

    index_path = Path(index_file)

    if not index_path.exists():
        logger.error(f"Index file {index_path} does not exist")
        return False

    try:
        with open(index_path, 'r') as f:
            index = json.load(f)

        logger.info("Index file loaded successfully")
        logger.info(f"Version: {index.get('version', 'unknown')}")
        logger.info(f"Total chunks: {index.get('total_chunks', 0)}")
        logger.info(f"Total documents: {index.get('total_documents', 0):,}")
        logger.info(f"Available models: {', '.join(index.get('available_models', []))}")

        # Try to use with ChunkedEmbeddingSearcher
        import sys
        sys.path.append(str(Path(__file__).parent))

        from chunked_search import ChunkedEmbeddingSearcher

        searcher = ChunkedEmbeddingSearcher(index_path)
        logger.info("✅ Index is valid and can be used with ChunkedEmbeddingSearcher")

        return True

    except Exception as e:
        logger.error(f"Index verification failed: {e}")
        return False


def main():
    """Main entry point"""

    import argparse

    parser = argparse.ArgumentParser(description='Create master index for chunked embeddings')

    parser.add_argument(
        '--base-dir',
        default='corpus_cache/precomputed_embeddings/cohere_chunked',
        help='Directory containing chunk directories'
    )
    parser.add_argument(
        '--output',
        help='Output file path (default: base_dir/master_index.json)'
    )
    parser.add_argument(
        '--verify',
        action='store_true',
        help='Verify the index after creation'
    )

    args = parser.parse_args()

    # Create index
    index = create_master_index(args.base_dir, args.output)

    # Verify if requested
    if args.verify and index:
        output_file = args.output or Path(args.base_dir) / "master_index.json"
        verify_index(output_file)


if __name__ == "__main__":
    main()