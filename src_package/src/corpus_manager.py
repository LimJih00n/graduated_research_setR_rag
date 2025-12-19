"""
Unified Corpus Manager
Manages multiple corpus sources (Cohere, Wikipedia, BM25) for hybrid retrieval
"""

import json
import csv
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
import time
from loguru import logger

# Import existing modules
import sys
sys.path.append(str(Path(__file__).parent.parent))
from chunked_search import ChunkedEmbeddingSearcher, SearchResult
from src.data_structures import Document, ModalityType


@dataclass
class CorpusConfig:
    """Configuration for corpus sources"""
    cohere_index_path: Optional[Path] = None
    wikipedia_tsv_path: Optional[Path] = None
    bm25_index_path: Optional[Path] = None
    faiss_index_path: Optional[Path] = None
    max_cache_size: int = 100000  # Max documents to keep in memory


class UnifiedCorpusManager:
    """
    Unified manager for multiple corpus sources
    Supports Cohere embeddings, Wikipedia TSV, and BM25/FAISS indices
    """

    def __init__(self, config: Optional[CorpusConfig] = None):
        """Initialize corpus manager with configuration"""
        if config is None:
            # Default paths
            config = CorpusConfig(
                cohere_index_path=Path("corpus_cache/precomputed_embeddings/cohere_chunked/master_index.json"),
                wikipedia_tsv_path=Path("corpus/wikipedia/psgs_w100.tsv"),
                bm25_index_path=Path("corpus/indices/bm25/"),
                faiss_index_path=Path("corpus/indices/faiss/")
            )

        self.config = config
        self.retrievers = {}
        self._initialize_retrievers()

        # Document cache
        self.doc_cache = {}
        self.cache_stats = {"hits": 0, "misses": 0}

        logger.info("Unified Corpus Manager initialized")
        logger.info(f"Available retrievers: {list(self.retrievers.keys())}")

    def _initialize_retrievers(self):
        """Initialize available retrievers based on existing data"""

        # 1. Cohere Chunked Embeddings
        if self.config.cohere_index_path and self.config.cohere_index_path.exists():
            try:
                self.retrievers["cohere"] = ChunkedEmbeddingSearcher(
                    self.config.cohere_index_path
                )
                # Check if distributed FAISS is available
                distributed_dir = Path("corpus_cache/faiss_indices/temp_chunks")
                if distributed_dir.exists() and list(distributed_dir.glob("batch_*.faiss")):
                    logger.info("✅ Cohere embeddings with distributed FAISS (fast search)")
                else:
                    logger.info("✅ Cohere embeddings retriever initialized (run build_faiss_index_incremental.py for faster search)")
            except Exception as e:
                logger.warning(f"Failed to initialize Cohere retriever: {e}")

        # 2. BM25 Index
        bm25_incremental_path = Path("corpus_cache/bm25_index_incremental")
        if bm25_incremental_path.exists() and (bm25_incremental_path / "bm25_metadata.json").exists():
            try:
                from src.bm25_searcher_full import MemoryEfficientBM25Searcher
                self.retrievers["bm25"] = MemoryEfficientBM25Searcher(
                    index_dir=bm25_incremental_path,
                    chunk_loader=None
                )
                logger.info("✅ BM25 retriever initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize BM25 retriever: {e}")

    def search(
        self,
        query: str,
        top_k: int = 20,
        retriever: str = "cohere",
        return_documents: bool = True
    ) -> Union[List[Document], List[SearchResult]]:
        """
        Search for documents using specified retriever

        Args:
            query: Search query
            top_k: Number of results to return
            retriever: Which retriever to use ("cohere", "bm25", "hybrid")
            return_documents: If True, return Document objects; else SearchResult

        Returns:
            List of Document or SearchResult objects
        """

        # Handle hybrid search
        if retriever == "hybrid":
            results = self._hybrid_search(query, top_k)
        elif retriever not in self.retrievers:
            available = list(self.retrievers.keys()) + ["hybrid"]
            raise ValueError(f"Retriever '{retriever}' not available. Choose from: {available}")
        else:
            # Single retriever (Cohere or BM25)
            results = self._single_search(query, top_k, retriever)

        if return_documents:
            return self._convert_to_documents(results)
        return results

    def _single_search(
        self,
        query: str,
        top_k: int,
        retriever: str
    ) -> List[SearchResult]:
        """Search using a single retriever"""

        start_time = time.time()

        if retriever == "cohere":
            # Use ChunkedEmbeddingSearcher with embedding search
            searcher = self.retrievers["cohere"]

            try:
                # Encode query to embedding using Cohere model
                # For now, we'll use a simple embedding approach
                # In production, you'd use the actual Cohere API or sentence-transformers

                # CRITICAL: Must use Cohere API for query encoding to match document embeddings!
                try:
                    import cohere
                    import os
                    from dotenv import load_dotenv

                    # Load .env file
                    load_dotenv()

                    # Check for Cohere API key
                    if not hasattr(self, '_cohere_client'):
                        api_key = os.getenv('COHERE_API_KEY')
                        if not api_key:
                            logger.error("COHERE_API_KEY environment variable not set!")
                            logger.info("Please set: export COHERE_API_KEY='your-api-key'")
                            logger.info("Get your API key from: https://dashboard.cohere.ai/api-keys")

                            # Fallback to sentence-transformers (will have poor accuracy)
                            logger.warning("Using fallback encoder - accuracy will be poor!")
                            from sentence_transformers import SentenceTransformer
                            self._query_encoder = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
                            self._use_cohere = False
                        else:
                            logger.info("Initializing Cohere client for query encoding...")
                            self._cohere_client = cohere.Client(api_key)
                            self._use_cohere = True
                            logger.info("✅ Cohere client initialized (matching document embeddings)")

                    # Encode query using Cohere or fallback
                    if self._use_cohere:
                        # Use Cohere API (exact same model as documents)
                        logger.info("Encoding query with Cohere API...")
                        response = self._cohere_client.embed(
                            texts=[query],
                            model='embed-multilingual-v2.0',  # 768-dim model matching the stored embeddings!
                            truncate='END'
                        )
                        query_embedding = np.array(response.embeddings[0])
                        logger.info(f"✅ Query encoded with Cohere (dim: {len(query_embedding)})")
                    else:
                        # Fallback encoder (poor accuracy)
                        import torch
                        device = 'cuda' if torch.cuda.is_available() else 'cpu'
                        if device == 'cuda':
                            logger.info(f"Using GPU for encoding (device: {torch.cuda.get_device_name(0)})")

                        if hasattr(self._query_encoder, 'to'):
                            self._query_encoder = self._query_encoder.to(device)

                        query_embedding = self._query_encoder.encode(
                            query,
                            convert_to_tensor=False,
                            show_progress_bar=False,
                            device=device
                        )

                    # Search using embedding
                    results = searcher.search(query_embedding, top_k)

                except ImportError:
                    logger.warning("sentence-transformers not available, using text-based search")
                    # Fallback to text-based approximate matching
                    # This is less accurate but works without additional dependencies
                    results = self._text_based_search_cohere(query, top_k)

            except Exception as e:
                logger.error(f"Cohere search failed: {e}")
                results = []

        elif retriever == "bm25":
            # Use BM25 searcher
            searcher = self.retrievers["bm25"]
            try:
                bm25_results = searcher.search(query, top_k=top_k)
                # Convert BM25 results to SearchResult format
                results = []
                for idx, res in enumerate(bm25_results):
                    result = SearchResult(
                        text=res.text if res.text else f"Document {res.doc_id}",
                        metadata={'doc_id': res.doc_id, 'bm25_rank': idx + 1},
                        score=res.score,
                        chunk_idx=0,
                        doc_idx=idx
                    )
                    results.append(result)
            except Exception as e:
                logger.error(f"BM25 search failed: {e}")
                results = []
        else:
            results = []

        search_time = time.time() - start_time
        logger.info(f"Search with {retriever} took {search_time:.2f}s, found {len(results)} results")

        return results

    def _text_based_search_cohere(self, query: str, top_k: int) -> List[SearchResult]:
        """Fallback text-based search for Cohere corpus"""

        # This is a simplified approach - in practice you'd use the actual embeddings
        results = []
        searcher = self.retrievers["cohere"]

        # Sample a few chunks to search
        sample_chunks = min(5, len(searcher.index['chunks']))

        for chunk_idx in range(sample_chunks):
            try:
                texts, metadata, _ = searcher._load_chunk(chunk_idx)

                # Simple keyword matching
                query_words = set(query.lower().split())

                for i, text in enumerate(texts[:100]):  # Check first 100 docs per chunk
                    doc_words = set(text.lower().split()[:50])
                    overlap = len(query_words & doc_words)

                    if overlap > 0:
                        score = overlap / len(query_words) if query_words else 0

                        result = SearchResult(
                            text=text,
                            metadata=metadata[i] if i < len(metadata) else {},
                            score=score,
                            chunk_idx=chunk_idx,
                            doc_idx=i
                        )
                        results.append(result)

            except Exception as e:
                logger.debug(f"Error processing chunk {chunk_idx}: {e}")

        # Sort by score and return top-k
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def _hybrid_search(
        self,
        query: str,
        top_k: int = 20,
        alpha: float = 0.5
    ) -> List[SearchResult]:
        """
        Hybrid search combining Cohere embeddings and BM25

        Args:
            query: Search query
            top_k: Number of results to return
            alpha: Weight for dense search (1-alpha for BM25)

        Returns:
            Combined and re-ranked results
        """
        logger.info(f"Performing hybrid search with alpha={alpha}")

        # TEMPORARY: Skip BM25 for performance (taking 3+ hours)
        import os
        if os.environ.get('SKIP_BM25', 'false').lower() == 'true':
            logger.warning("BM25 disabled for performance - using Cohere only")
            return self._single_search('cohere', query, k)

        # Get results from both retrievers
        cohere_results = []
        bm25_results = []

        # Get more results for merging
        extended_k = top_k * 2

        # Cohere search
        if "cohere" in self.retrievers:
            try:
                cohere_results = self._single_search(query, extended_k, "cohere")
                logger.info(f"Got {len(cohere_results)} Cohere results")
            except Exception as e:
                logger.warning(f"Cohere search failed in hybrid: {e}")

        # BM25 search
        if "bm25" in self.retrievers:
            try:
                bm25_results = self._single_search(query, extended_k, "bm25")
                logger.info(f"Got {len(bm25_results)} BM25 results")
            except Exception as e:
                logger.warning(f"BM25 search failed in hybrid: {e}")

        # Combine results using reciprocal rank fusion
        combined_scores = {}

        # Process Cohere results
        for rank, result in enumerate(cohere_results):
            doc_key = result.text[:100]  # Use first 100 chars as key
            if doc_key not in combined_scores:
                combined_scores[doc_key] = {
                    'result': result,
                    'dense_score': 0,
                    'sparse_score': 0,
                    'dense_rank': float('inf'),
                    'sparse_rank': float('inf')
                }
            # Store actual score (not just RRF)
            combined_scores[doc_key]['dense_score'] = result.score * alpha
            combined_scores[doc_key]['dense_rank'] = rank + 1
            combined_scores[doc_key]['original_dense_score'] = result.score

        # Process BM25 results
        for rank, result in enumerate(bm25_results):
            doc_key = result.text[:100]
            if doc_key not in combined_scores:
                combined_scores[doc_key] = {
                    'result': result,
                    'dense_score': 0,
                    'sparse_score': 0,
                    'dense_rank': float('inf'),
                    'sparse_rank': float('inf')
                }
            # Store actual score (not just RRF)
            combined_scores[doc_key]['sparse_score'] = result.score * (1 - alpha)
            combined_scores[doc_key]['sparse_rank'] = rank + 1
            combined_scores[doc_key]['original_sparse_score'] = result.score

            # Update result object if BM25 has better metadata
            if 'result' not in combined_scores[doc_key] or not combined_scores[doc_key]['result'].metadata:
                combined_scores[doc_key]['result'] = result

        # Calculate final scores using RRF
        k = 10  # RRF constant (reduced from 60 for better score differentiation)
        final_results = []

        for doc_key, scores in combined_scores.items():
            # RRF score calculation with inf handling
            dense_rank = scores['dense_rank'] if scores['dense_rank'] != float('inf') else 1000
            sparse_rank = scores['sparse_rank'] if scores['sparse_rank'] != float('inf') else 1000

            # Use actual scores if available, otherwise use RRF
            if scores['dense_score'] > 0 or scores['sparse_score'] > 0:
                # Weighted combination of actual scores
                rrf_score = scores['dense_score'] + scores['sparse_score']
            else:
                # Fallback to RRF if no actual scores
                rrf_score = (1.0 / (k + dense_rank)) * alpha + \
                           (1.0 / (k + sparse_rank)) * (1 - alpha)

            # Create final result
            result = scores['result']
            result.score = rrf_score
            result.metadata['hybrid_score'] = rrf_score
            result.metadata['dense_rank'] = scores['dense_rank']
            result.metadata['sparse_rank'] = scores['sparse_rank']
            final_results.append(result)

        # Sort by hybrid score
        final_results.sort(key=lambda x: x.score, reverse=True)

        logger.info(f"Hybrid search returned {len(final_results[:top_k])} results")
        return final_results[:top_k]

    def _convert_to_documents(self, search_results: List[SearchResult]) -> List[Document]:
        """Convert SearchResult objects to Document objects"""

        documents = []
        for idx, result in enumerate(search_results):
            # Calculate effective relevance score
            # Use actual score if available and reasonable
            relevance = result.score if result.score and result.score > 0.01 else None

            # If score is too low or missing, use rank-based scoring
            if relevance is None or relevance < 0.01:
                # Top-ranked documents get higher scores
                relevance = max(1.0 - (idx / 100.0), 0.1)

            doc = Document(
                doc_id=result.metadata.get('id', f"doc_{idx}"),
                content=result.text,
                modality=ModalityType.TEXT,
                metadata={
                    **result.metadata,
                    'relevance_score': result.score,  # Keep original score in metadata
                    'rank': idx + 1,
                    'chunk_idx': getattr(result, 'chunk_idx', None),
                    'retriever': 'corpus_manager'
                },
                relevance_score=relevance  # Set the actual relevance_score field
            )
            documents.append(doc)

        return documents

    def get_document_by_id(self, doc_id: str) -> Optional[Document]:
        """Retrieve a specific document by ID"""

        # Check cache first
        if doc_id in self.doc_cache:
            self.cache_stats["hits"] += 1
            return self.doc_cache[doc_id]

        self.cache_stats["misses"] += 1

        # Search in retrievers
        # Implementation depends on retriever capabilities

        return None

    def get_statistics(self) -> Dict[str, Any]:
        """Get corpus statistics"""

        stats = {
            "available_retrievers": list(self.retrievers.keys()),
            "cache_stats": self.cache_stats,
            "corpus_sizes": {}
        }

        # Get size info from each retriever
        for name, retriever in self.retrievers.items():
            if hasattr(retriever, 'get_stats'):
                stats["corpus_sizes"][name] = retriever.get_stats()

        return stats