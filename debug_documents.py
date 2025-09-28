#!/usr/bin/env python3
"""
Debug script to check what documents are being retrieved
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.candidate_generator import CandidateGenerator
from src.corpus_manager import UnifiedCorpusManager, CorpusConfig

def check_documents():
    # Initialize corpus manager
    corpus_config = CorpusConfig(
        cohere_index_path=Path("corpus_cache/precomputed_embeddings/cohere_chunked/master_index.json")
    )
    corpus_manager = UnifiedCorpusManager(corpus_config)
    candidate_generator = CandidateGenerator(
        corpus_manager=corpus_manager,
        cache_dir="candidates"
    )

    # Test query
    query = "Were Scott Derrickson and Ed Wood of the same nationality?"

    # Get cached candidates
    candidate_set = candidate_generator.generate_candidates(
        query=query,
        query_id="hotpot_0",
        dataset="wikipedia",
        top_k=5,
        retriever="cohere"
    )

    print(f"Query: {query}")
    print(f"Found {len(candidate_set.candidates)} candidates\n")

    # Check top 3 documents
    for i, doc in enumerate(candidate_set.candidates[:3], 1):
        print(f"Document {i}:")
        print(f"  ID: {doc.get('doc_id', 'N/A')}")
        print(f"  Score: {doc.get('score', 0):.3f}")
        print(f"  Text (first 500 chars):")
        text = doc.get('text', '')[:500]
        print(f"    {text}")
        print()

    # Check if answer is in documents
    doc_texts = ' '.join([doc.get('text', '').lower() for doc in candidate_set.candidates[:5]])

    print("Checking for key information:")
    print(f"  'scott derrickson' in text: {'scott derrickson' in doc_texts}")
    print(f"  'american' in text: {'american' in doc_texts}")
    print(f"  'ed wood' in text: {'ed wood' in doc_texts}")
    print(f"  'edward' in text: {'edward' in doc_texts}")
    print(f"  'nationality' in text: {'nationality' in doc_texts}")

if __name__ == "__main__":
    check_documents()