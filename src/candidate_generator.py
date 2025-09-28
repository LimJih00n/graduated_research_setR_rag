"""
Candidate Generator
Generates and caches top-k candidates for queries
"""

import json
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from loguru import logger

from .corpus_manager import UnifiedCorpusManager, CorpusConfig
from .data_structures import Document


@dataclass
class CandidateSet:
    """Container for a set of candidate documents"""
    query_id: str
    query_text: str
    dataset: str
    candidates: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    timestamp: float


class CandidateGenerator:
    """
    Generates and manages candidate documents for queries
    Supports caching and batch processing
    """

    def __init__(
        self,
        corpus_manager: Optional[UnifiedCorpusManager] = None,
        cache_dir: str = "candidates"
    ):
        """
        Initialize candidate generator

        Args:
            corpus_manager: Corpus manager instance
            cache_dir: Directory for caching candidates
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

        # Initialize corpus manager if not provided
        if corpus_manager is None:
            corpus_manager = UnifiedCorpusManager()
        self.corpus_manager = corpus_manager

        # Cache statistics
        self.stats = {
            "cache_hits": 0,
            "cache_misses": 0,
            "total_queries": 0,
            "total_candidates_generated": 0
        }

        logger.info(f"Candidate Generator initialized with cache at {self.cache_dir}")

    def generate_candidates(
        self,
        query: str,
        dataset: str = "unknown",
        query_id: Optional[str] = None,
        top_k: int = 20,
        retriever: str = "cohere",
        force_regenerate: bool = False,
        metadata: Optional[Dict[str, Any]] = None
    ) -> CandidateSet:
        """
        Generate or retrieve cached candidates for a query

        Args:
            query: Query text
            dataset: Dataset name
            query_id: Unique query ID (auto-generated if None)
            top_k: Number of candidates
            retriever: Which retriever to use
            force_regenerate: Force regeneration even if cached
            metadata: Additional metadata to store

        Returns:
            CandidateSet object
        """

        self.stats["total_queries"] += 1

        # Generate query ID if not provided
        if query_id is None:
            query_id = self._generate_query_id(query, dataset)

        # Check cache first
        if not force_regenerate:
            cached = self._load_from_cache(query_id, dataset, retriever, top_k)
            if cached is not None:
                self.stats["cache_hits"] += 1
                logger.debug(f"Cache hit for query {query_id}")
                return cached

        self.stats["cache_misses"] += 1
        logger.info(f"Generating candidates for query: {query[:50]}...")

        # Generate new candidates
        start_time = time.time()

        try:
            # Search using corpus manager
            documents = self.corpus_manager.search(
                query=query,
                top_k=top_k,
                retriever=retriever,
                return_documents=True
            )

            # Convert to serializable format
            candidates = []
            for idx, doc in enumerate(documents):
                # Get score from Document object's relevance_score attribute
                # or from metadata, with rank-based fallback
                score = getattr(doc, 'relevance_score', None)
                if score is None:
                    score = doc.metadata.get('relevance_score', doc.metadata.get('score', 0.0))

                # If score is still too low, use rank-based score
                if score < 0.01:
                    rank_based_score = max(1.0 - (idx / 100.0), 0.01)
                    score = max(score, rank_based_score * 0.5)  # Use at least 50% of rank-based score

                candidate = {
                    "rank": idx + 1,
                    "doc_id": doc.doc_id,
                    "text": doc.content,
                    "score": score,
                    "metadata": doc.metadata
                }
                candidates.append(candidate)

            generation_time = time.time() - start_time

            # Create candidate set
            candidate_set = CandidateSet(
                query_id=query_id,
                query_text=query,
                dataset=dataset,
                candidates=candidates,
                metadata={
                    **(metadata or {}),
                    "top_k": top_k,
                    "retriever": retriever,
                    "generation_time": generation_time,
                    "num_candidates": len(candidates)
                },
                timestamp=time.time()
            )

            # Cache the results
            self._save_to_cache(candidate_set, retriever, top_k)

            self.stats["total_candidates_generated"] += len(candidates)

            logger.info(
                f"Generated {len(candidates)} candidates in {generation_time:.2f}s "
                f"(retriever: {retriever})"
            )

            return candidate_set

        except Exception as e:
            logger.error(f"Failed to generate candidates: {e}")
            # Return empty candidate set
            return CandidateSet(
                query_id=query_id,
                query_text=query,
                dataset=dataset,
                candidates=[],
                metadata={"error": str(e)},
                timestamp=time.time()
            )

    def batch_generate(
        self,
        queries: List[Dict[str, Any]],
        top_k: int = 20,
        retriever: str = "cohere",
        batch_size: int = 10
    ) -> List[CandidateSet]:
        """
        Generate candidates for multiple queries

        Args:
            queries: List of query dictionaries with 'text', 'id', 'dataset'
            top_k: Number of candidates per query
            retriever: Which retriever to use
            batch_size: Process queries in batches

        Returns:
            List of CandidateSet objects
        """

        all_candidates = []
        total_queries = len(queries)

        logger.info(f"Batch generating candidates for {total_queries} queries")

        for i in range(0, total_queries, batch_size):
            batch = queries[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (total_queries + batch_size - 1) // batch_size

            logger.info(f"Processing batch {batch_num}/{total_batches}")

            for query_dict in batch:
                candidates = self.generate_candidates(
                    query=query_dict.get('text', ''),
                    dataset=query_dict.get('dataset', 'unknown'),
                    query_id=query_dict.get('id'),
                    top_k=top_k,
                    retriever=retriever,
                    metadata=query_dict.get('metadata', {})
                )
                all_candidates.append(candidates)

        logger.info(f"✅ Batch generation complete: {len(all_candidates)} candidate sets")
        return all_candidates

    def _generate_query_id(self, query: str, dataset: str) -> str:
        """Generate unique ID for query"""
        content = f"{dataset}:{query}"
        return hashlib.md5(content.encode()).hexdigest()[:12]

    def _get_cache_path(
        self,
        query_id: str,
        dataset: str,
        retriever: str,
        top_k: int
    ) -> Path:
        """Get cache file path for a query"""
        filename = f"{dataset}_{retriever}_top{top_k}_{query_id}.json"
        return self.cache_dir / filename

    def _load_from_cache(
        self,
        query_id: str,
        dataset: str,
        retriever: str,
        top_k: int
    ) -> Optional[CandidateSet]:
        """Load candidates from cache"""

        cache_path = self._get_cache_path(query_id, dataset, retriever, top_k)

        if not cache_path.exists():
            return None

        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            candidate_set = CandidateSet(
                query_id=data['query_id'],
                query_text=data['query_text'],
                dataset=data['dataset'],
                candidates=data['candidates'],
                metadata=data['metadata'],
                timestamp=data['timestamp']
            )

            return candidate_set

        except Exception as e:
            logger.warning(f"Failed to load cache {cache_path}: {e}")
            return None

    def _save_to_cache(
        self,
        candidate_set: CandidateSet,
        retriever: str,
        top_k: int
    ) -> bool:
        """Save candidates to cache"""

        cache_path = self._get_cache_path(
            candidate_set.query_id,
            candidate_set.dataset,
            retriever,
            top_k
        )

        try:
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(asdict(candidate_set), f, indent=2)

            return True

        except Exception as e:
            logger.warning(f"Failed to save cache {cache_path}: {e}")
            return False

    def load_dataset_candidates(
        self,
        dataset: str,
        retriever: str = "cohere",
        top_k: int = 20
    ) -> List[CandidateSet]:
        """
        Load all cached candidates for a dataset

        Args:
            dataset: Dataset name
            retriever: Retriever used
            top_k: Number of candidates

        Returns:
            List of CandidateSet objects
        """

        pattern = f"{dataset}_{retriever}_top{top_k}_*.json"
        cache_files = list(self.cache_dir.glob(pattern))

        candidates = []
        for cache_file in cache_files:
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                candidate_set = CandidateSet(
                    query_id=data['query_id'],
                    query_text=data['query_text'],
                    dataset=data['dataset'],
                    candidates=data['candidates'],
                    metadata=data['metadata'],
                    timestamp=data['timestamp']
                )
                candidates.append(candidate_set)

            except Exception as e:
                logger.warning(f"Failed to load {cache_file}: {e}")

        logger.info(f"Loaded {len(candidates)} candidate sets for {dataset}")
        return candidates

    def export_to_jsonl(
        self,
        output_path: str,
        dataset: Optional[str] = None,
        retriever: Optional[str] = None
    ) -> int:
        """
        Export cached candidates to JSONL format

        Args:
            output_path: Output file path
            dataset: Filter by dataset (optional)
            retriever: Filter by retriever (optional)

        Returns:
            Number of exported entries
        """

        # Find matching cache files
        pattern = "*.json"
        if dataset and retriever:
            pattern = f"{dataset}_{retriever}_*.json"
        elif dataset:
            pattern = f"{dataset}_*.json"

        cache_files = list(self.cache_dir.glob(pattern))
        exported = 0

        with open(output_path, 'w', encoding='utf-8') as out_f:
            for cache_file in cache_files:
                try:
                    with open(cache_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    # Write as JSONL
                    out_f.write(json.dumps(data) + '\n')
                    exported += 1

                except Exception as e:
                    logger.warning(f"Failed to export {cache_file}: {e}")

        logger.info(f"Exported {exported} candidate sets to {output_path}")
        return exported

    def get_statistics(self) -> Dict[str, Any]:
        """Get generator statistics"""

        # Count cache files
        cache_files = list(self.cache_dir.glob("*.json"))
        datasets = set()
        retrievers = set()

        for f in cache_files:
            parts = f.stem.split('_')
            if len(parts) >= 3:
                datasets.add(parts[0])
                retrievers.add(parts[1])

        return {
            **self.stats,
            "cache_files": len(cache_files),
            "datasets": list(datasets),
            "retrievers": list(retrievers),
            "cache_directory": str(self.cache_dir)
        }