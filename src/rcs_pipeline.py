"""
RCS-RAG Pipeline
Integrates Re-ranking, Compression, and Set Selection
"""

import time
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from loguru import logger

from .data_structures import Document, IRI, SetSelectionResult
from .config import OptimizationConfig
from .sentence_reranker import SentenceLevelReranker, ScoredSentence
from .selective_compressor import SelectiveCompressor, CompressedDocument
from .fl_greedy import FacilityLocationGreedy


@dataclass
class RCSResult:
    """Result from RCS-RAG pipeline"""
    selected_documents: List[Document]
    compressed_documents: List[CompressedDocument]
    scored_sentences: List[ScoredSentence]
    metrics: Dict[str, Any]
    timing: Dict[str, float]


class RCSPipeline:
    """
    RCS-RAG: Re-rank, Compress, Select

    Three-stage pipeline:
    1. Sentence-Level Re-ranking (DSLR-inspired)
    2. Selective Compression (RECOMP-inspired)
    3. Set Selection (SetR-enhanced)
    """

    def __init__(
        self,
        config: OptimizationConfig,
        compression_mode: str = 'extractive',  # 'extractive' or 'abstractive'
        compression_ratio: float = 0.5,
        enable_stage1: bool = True,
        enable_stage2: bool = True,
        enable_stage3: bool = True
    ):
        """
        Initialize RCS-RAG pipeline

        Args:
            config: Optimization configuration
            compression_mode: 'extractive' or 'abstractive'
            compression_ratio: Ratio of content to keep (0-1)
            enable_stage1: Enable sentence re-ranking
            enable_stage2: Enable compression
            enable_stage3: Enable set selection
        """
        self.config = config
        self.compression_mode = compression_mode
        self.compression_ratio = compression_ratio

        # Stage toggles (for ablation studies)
        self.enable_stage1 = enable_stage1
        self.enable_stage2 = enable_stage2
        self.enable_stage3 = enable_stage3

        # Initialize components
        if self.enable_stage1:
            self.reranker = SentenceLevelReranker(config)
        if self.enable_stage2:
            self.compressor = SelectiveCompressor(config)
        if self.enable_stage3:
            self.selector = CompressionAwareFLGreedy(config)

        logger.info("=" * 60)
        logger.info("RCS-RAG Pipeline Initialized")
        logger.info("=" * 60)
        logger.info(f"  Stage 1 (Re-rank): {'ON' if enable_stage1 else 'OFF'}")
        logger.info(f"  Stage 2 (Compress): {'ON' if enable_stage2 else 'OFF'} ({compression_mode})")
        logger.info(f"  Stage 3 (Select): {'ON' if enable_stage3 else 'OFF'}")
        logger.info("=" * 60)

    def run(
        self,
        candidates: List[Document],
        iri: IRI,
        query: str,
        k: int = 5,
        llm_generator = None
    ) -> RCSResult:
        """
        Run full RCS-RAG pipeline

        NEW ORDER: Re-rank → Select (on original docs) → Compress (selected only)
        This ensures FL Greedy uses original embeddings for accurate selection.

        Args:
            candidates: Candidate documents from retrieval
            iri: Information requirements
            query: Original query
            k: Number of documents to select
            llm_generator: LLM for abstractive compression (optional)

        Returns:
            RCSResult with selected documents and metrics
        """
        timing = {}
        start_total = time.time()

        logger.info(f"\n{'='*60}")
        logger.info(f"RCS-RAG Pipeline: Processing {len(candidates)} candidates")
        logger.info(f"{'='*60}")

        # Stage 1: Sentence-Level Re-ranking (compute document scores)
        scored_sentences = []
        doc_scores = {}  # doc_id -> aggregated score

        if self.enable_stage1:
            logger.info("\n[STAGE 1] Sentence-Level Re-ranking")
            start = time.time()

            scored_sentences = self.reranker.rerank_sentences(
                documents=candidates,
                iri=iri,
                query=query,
                top_k_sentences=None  # Keep all for now
            )

            timing['stage1_rerank'] = time.time() - start
            logger.info(f"  [OK] Re-ranked {len(scored_sentences)} sentences in {timing['stage1_rerank']:.2f}s")
            if scored_sentences:
                logger.info(f"  Top sentence score: {scored_sentences[0].score:.3f}")

            # Aggregate sentence scores to document scores
            doc_scores = self._aggregate_doc_scores(scored_sentences)

            # Update candidate relevance scores with re-ranking scores
            for doc in candidates:
                if doc.doc_id in doc_scores:
                    # Blend original score with re-rank score
                    original_score = doc.relevance_score or 0.5
                    rerank_score = doc_scores[doc.doc_id]
                    doc.relevance_score = 0.4 * original_score + 0.6 * rerank_score

            logger.info(f"  Updated {len(doc_scores)} document scores from re-ranking")

        else:
            # Skip Stage 1
            scored_sentences = self._documents_to_sentences(candidates)
            timing['stage1_rerank'] = 0.0

        # Stage 2: Set Selection (on ORIGINAL documents with updated scores)
        if self.enable_stage3:
            logger.info("\n[STAGE 2] Set Selection (on original documents)")
            start = time.time()

            selected, stats = self.selector.solve(
                documents=candidates,  # Use ORIGINAL documents
                iri=iri,
                k=k,
                query=query
            )

            timing['stage2_select'] = time.time() - start

            logger.info(f"  [OK] Selected {len(selected)} documents in {timing['stage2_select']:.2f}s")
            logger.info(f"  Coverage: {stats.get('coverage', 0):.3f}")
            logger.info(f"  Diversity: {stats.get('diversity', 0):.3f}")

            selected_documents = list(selected)
            selected_doc_ids = {doc.doc_id for doc in selected_documents}

        else:
            # Skip Stage 2: Use top-k by relevance score
            selected_documents = sorted(candidates, key=lambda x: x.relevance_score or 0, reverse=True)[:k]
            selected_doc_ids = {doc.doc_id for doc in selected_documents}
            stats = {}
            timing['stage2_select'] = 0.0

        # Stage 3: Selective Compression (only on SELECTED documents)
        compressed_docs = []
        if self.enable_stage2:
            logger.info("\n[STAGE 3] Selective Compression (selected documents only)")
            start = time.time()

            # Filter sentences to only selected documents
            selected_sentences = [s for s in scored_sentences if s.doc_id in selected_doc_ids]

            if not selected_sentences:
                # Fallback: create sentences from selected documents
                selected_sentences = self._documents_to_sentences(selected_documents)

            if self.compression_mode == 'extractive':
                compressed_docs = self.compressor.compress_extractive(
                    scored_sentences=selected_sentences,
                    iri=iri,
                    compression_ratio=self.compression_ratio
                )
            elif self.compression_mode == 'abstractive':
                compressed_docs = self.compressor.compress_abstractive(
                    scored_sentences=selected_sentences,
                    iri=iri,
                    max_tokens=150,
                    llm_generator=llm_generator
                )
            else:
                raise ValueError(f"Unknown compression mode: {self.compression_mode}")

            timing['stage3_compress'] = time.time() - start

            if compressed_docs:
                avg_ratio = np.mean([d.compression_ratio for d in compressed_docs])
                avg_quality = np.mean([d.compression_quality for d in compressed_docs])
                logger.info(f"  [OK] Compressed {len(compressed_docs)} documents in {timing['stage3_compress']:.2f}s")
                logger.info(f"  Average compression ratio: {avg_ratio:.1%}")
                logger.info(f"  Average quality: {avg_quality:.3f}")

            # Replace selected documents with compressed versions
            compressed_doc_map = {cd.doc_id: cd for cd in compressed_docs}
            final_documents = []
            for doc in selected_documents:
                if doc.doc_id in compressed_doc_map:
                    # Use compressed version
                    cd = compressed_doc_map[doc.doc_id]
                    compressed_doc = Document(
                        doc_id=doc.doc_id,
                        content=cd.compressed_text,
                        modality=doc.modality,
                        metadata={
                            **doc.metadata,
                            'title': cd.doc_title,
                            'compression_ratio': cd.compression_ratio,
                            'compression_quality': cd.compression_quality,
                            'num_entities': cd.num_entities,
                            'token_count': cd.token_count,
                            'is_compressed': True
                        },
                        relevance_score=doc.relevance_score
                    )
                    final_documents.append(compressed_doc)
                else:
                    final_documents.append(doc)

            selected_documents = final_documents

        else:
            # Skip Stage 3: Use original documents
            timing['stage3_compress'] = 0.0

        # Total timing
        timing['total'] = time.time() - start_total

        # Compute metrics
        metrics = self._compute_metrics(
            selected_documents=selected_documents,
            compressed_documents=compressed_docs,
            scored_sentences=scored_sentences,
            stats=stats
        )

        logger.info(f"\n{'='*60}")
        logger.info(f"[DONE] RCS-RAG Pipeline Complete")
        logger.info(f"{'='*60}")
        logger.info(f"  Total time: {timing['total']:.2f}s")
        logger.info(f"  Selected documents: {len(selected_documents)}")
        logger.info(f"  Average tokens/doc: {metrics.get('avg_tokens_per_doc', 0):.0f}")
        logger.info(f"  Total tokens: {metrics.get('total_tokens', 0):.0f}")
        logger.info(f"{'='*60}\n")

        return RCSResult(
            selected_documents=selected_documents,
            compressed_documents=compressed_docs,
            scored_sentences=scored_sentences,
            metrics=metrics,
            timing=timing
        )

    def _aggregate_doc_scores(self, scored_sentences: List[ScoredSentence]) -> Dict[str, float]:
        """
        Aggregate sentence scores to document-level scores
        Uses max pooling with mean as fallback
        """
        doc_sentence_scores = {}

        for sent in scored_sentences:
            if sent.doc_id not in doc_sentence_scores:
                doc_sentence_scores[sent.doc_id] = []
            doc_sentence_scores[sent.doc_id].append(sent.score)

        doc_scores = {}
        for doc_id, scores in doc_sentence_scores.items():
            # Use weighted combination: max (important) + mean (overall quality)
            max_score = max(scores)
            mean_score = np.mean(scores)
            doc_scores[doc_id] = 0.7 * max_score + 0.3 * mean_score

        return doc_scores

    def _documents_to_sentences(self, documents: List[Document]) -> List[ScoredSentence]:
        """
        Convert documents to ScoredSentence format (for skipping Stage 1)
        """
        from .sentence_reranker import ScoredSentence

        sentences = []
        for doc in documents:
            doc_content = getattr(doc, 'content', getattr(doc, 'text', ''))
            doc_score = getattr(doc, 'relevance_score', getattr(doc, 'score', 0.5)) or 0.5
            sent = ScoredSentence(
                doc_id=doc.doc_id,
                doc_title=doc.metadata.get('title', ''),
                sentence=doc_content,
                position=0,
                score=doc_score,
                signals={}
            )
            sentences.append(sent)

        return sentences

    def _compute_metrics(
        self,
        selected_documents: List[Document],
        compressed_documents: List[CompressedDocument],
        scored_sentences: List[ScoredSentence],
        stats: Dict
    ) -> Dict[str, Any]:
        """
        Compute evaluation metrics
        """
        metrics = {}

        # Token statistics
        total_tokens = sum(
            doc.metadata.get('token_count', len(getattr(doc, 'content', getattr(doc, 'text', ''))) // 4)
            for doc in selected_documents
        )
        metrics['total_tokens'] = total_tokens
        metrics['avg_tokens_per_doc'] = total_tokens / len(selected_documents) if selected_documents else 0

        # Compression statistics
        if compressed_documents:
            avg_compression_ratio = np.mean([d.compression_ratio for d in compressed_documents])
            avg_compression_quality = np.mean([d.compression_quality for d in compressed_documents])
            metrics['avg_compression_ratio'] = avg_compression_ratio
            metrics['avg_compression_quality'] = avg_compression_quality

        # Set selection statistics
        metrics.update(stats)

        # Sentence statistics
        metrics['total_sentences'] = len(scored_sentences)
        metrics['avg_sentence_score'] = np.mean([s.score for s in scored_sentences]) if scored_sentences else 0

        return metrics


class CompressionAwareFLGreedy(FacilityLocationGreedy):
    """
    Enhanced Facility Location Greedy with compression awareness

    Key enhancement: Consider compression quality in marginal gain
    """

    def __init__(self, config: OptimizationConfig):
        super().__init__(config)

        # Compression-specific weights
        self.compression_quality_weight = 0.2
        self.information_density_weight = 0.15

        logger.info("Initialized Compression-Aware FL Greedy")

    def solve(
        self,
        documents: List[Document],
        iri: IRI,
        k: int,
        history: Optional[List[Document]] = None,
        params: Optional[Dict[str, float]] = None,
        query: Optional[str] = None
    ) -> Tuple[set, Dict[str, Any]]:
        """
        Override solve to add compression awareness
        """
        # Check if documents are compressed
        self.compressed_docs = any(
            doc.metadata.get('is_compressed', False) for doc in documents
        )

        if self.compressed_docs:
            logger.info("  Operating on compressed documents")

        # Call parent solve
        return super().solve(documents, iri, k, history, params, query)

    def _compute_marginal_gain(self, *args, **kwargs):
        """
        Override marginal gain to add compression bonuses
        """
        # Get base marginal gain from parent
        base_gain = super()._compute_marginal_gain(*args, **kwargs)

        # If not compressed, return base gain
        if not self.compressed_docs:
            return base_gain

        # Extract facility_idx from args (first argument is facility_idx: int)
        facility_idx = args[0] if args else kwargs.get('facility_idx')
        if facility_idx is None or not hasattr(self, 'facilities'):
            return base_gain

        # Get facility object from index
        facility = self.facilities[facility_idx]

        # Compression quality bonus
        compression_quality = facility.doc.metadata.get('compression_quality', 0.5)
        quality_bonus = compression_quality * self.compression_quality_weight

        # Information density bonus
        num_entities = facility.doc.metadata.get('num_entities', 0)
        token_count = facility.doc.metadata.get('token_count', 1)
        density = num_entities / max(token_count / 100, 1)  # Entities per 100 tokens
        density_bonus = min(density, 1.0) * self.information_density_weight

        # Total gain
        total_gain = base_gain + quality_bonus + density_bonus

        return total_gain
