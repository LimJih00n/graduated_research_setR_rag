"""
Stage 2: Selective Compression
RECOMP-inspired document compression
"""

import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from loguru import logger

from .data_structures import Document, IRI
from .config import OptimizationConfig
from .sentence_reranker import ScoredSentence


@dataclass
class CompressedDocument:
    """Document after compression"""
    doc_id: str
    doc_title: str  # Original document title
    original_doc: Document
    compressed_text: str
    selected_sentences: List[ScoredSentence]
    compression_ratio: float  # Percentage of original retained
    compression_quality: float  # Estimated quality [0, 1]
    num_entities: int  # Number of IRI entities in compressed doc
    token_count: int


class SelectiveCompressor:
    """
    RECOMP-inspired selective compression

    Two modes:
    1. Extractive: Select top-k sentences
    2. Abstractive: LLM-based summarization (optional)
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.encoder = getattr(config, 'encoder', None)

        # Compression parameters
        self.default_compression_ratio = 0.5  # Keep 50% of content
        self.min_sentences_per_doc = 2  # At least 2 sentences
        self.max_sentences_per_doc = 10  # At most 10 sentences

        logger.info("Initialized Selective Compressor")
        logger.info(f"  Default compression ratio: {self.default_compression_ratio}")

    def compress_extractive(
        self,
        scored_sentences: List[ScoredSentence],
        iri: IRI,
        compression_ratio: float = None
    ) -> List[CompressedDocument]:
        """
        Extractive compression: Select top-scoring sentences

        Args:
            scored_sentences: Re-ranked sentences from Stage 1
            iri: Information requirements
            compression_ratio: Ratio of content to keep (default: 0.5)

        Returns:
            List of compressed documents
        """
        if compression_ratio is None:
            compression_ratio = self._adaptive_compression_ratio(iri)

        # Group sentences by document
        doc_groups = self._group_by_document(scored_sentences)

        compressed_docs = []

        for doc_id, sentences in doc_groups.items():
            # Select top sentences
            num_sentences = self._compute_num_sentences(
                total_sentences=len(sentences),
                compression_ratio=compression_ratio
            )

            # Take top-k sentences by score
            selected = sorted(sentences, key=lambda x: x.score, reverse=True)[:num_sentences]

            # Reorder by original position for coherence
            selected = sorted(selected, key=lambda x: x.position)

            # Reconstruct text
            compressed_text = ' '.join([s.sentence for s in selected])

            # Compute compression quality
            quality = self._estimate_compression_quality(selected, iri)

            # Count entities
            num_entities = self._count_entities(compressed_text, iri)

            # Estimate tokens (rough: 4 chars per token)
            token_count = len(compressed_text) // 4

            compressed_doc = CompressedDocument(
                doc_id=doc_id,
                doc_title=sentences[0].doc_title,  # Preserve original title
                original_doc=sentences[0].doc_id,  # Reference to original
                compressed_text=compressed_text,
                selected_sentences=selected,
                compression_ratio=len(selected) / len(sentences) if sentences else 0,
                compression_quality=quality,
                num_entities=num_entities,
                token_count=token_count
            )

            compressed_docs.append(compressed_doc)

        logger.info(f"Compressed {len(compressed_docs)} documents")
        logger.info(f"  Average compression ratio: "
                   f"{np.mean([d.compression_ratio for d in compressed_docs]):.2%}")
        logger.info(f"  Average quality: "
                   f"{np.mean([d.compression_quality for d in compressed_docs]):.2f}")

        return compressed_docs

    def compress_abstractive(
        self,
        scored_sentences: List[ScoredSentence],
        iri: IRI,
        max_tokens: int = 150,
        llm_generator = None
    ) -> List[CompressedDocument]:
        """
        Abstractive compression: LLM-based summarization

        Args:
            scored_sentences: Re-ranked sentences
            iri: Information requirements
            max_tokens: Maximum tokens per summary
            llm_generator: LLM for generation (e.g., GPT-4)

        Returns:
            List of compressed documents with abstractive summaries
        """
        if llm_generator is None:
            logger.warning("No LLM provided for abstractive compression, "
                         "falling back to extractive")
            return self.compress_extractive(scored_sentences, iri)

        # Group by IRI aspects for aspect-focused summarization
        aspect_groups = self._group_by_aspect(scored_sentences, iri)

        compressed_docs = []

        for aspect, sentences in aspect_groups.items():
            # Generate summary for this aspect
            prompt = self._create_summary_prompt(
                aspect=aspect,
                sentences=sentences[:5],  # Top-5 sentences
                max_tokens=max_tokens
            )

            try:
                summary = llm_generator.generate(prompt, max_tokens=max_tokens)

                # Create compressed document
                compressed_doc = CompressedDocument(
                    doc_id=f"abstract_{aspect}",
                    doc_title=aspect,  # Use aspect as title for abstractive
                    original_doc=None,  # Multiple source docs
                    compressed_text=summary,
                    selected_sentences=sentences[:5],
                    compression_ratio=len(summary) / sum(len(s.sentence) for s in sentences),
                    compression_quality=0.85,  # Abstractive typically high quality
                    num_entities=self._count_entities(summary, iri),
                    token_count=len(summary) // 4
                )

                compressed_docs.append(compressed_doc)

            except Exception as e:
                logger.error(f"Abstractive compression failed for aspect '{aspect}': {e}")
                continue

        return compressed_docs

    def _adaptive_compression_ratio(self, iri: IRI) -> float:
        """
        Choose compression ratio based on query type and reasoning hops from GPT-5 nano
        """
        # Get query type from constraints (GPT-5 nano IRI)
        q_type = iri.constraints.get('query_type', 'unknown') if iri.constraints else 'unknown'
        reasoning_hops = iri.constraints.get('reasoning_hops', 1) if iri.constraints else 1
        compression_pref = iri.constraints.get('compression_preference', 0.5) if iri.constraints else 0.5

        # Base ratio from query type
        if q_type in ['bridge', 'compositional']:
            # Bridge/Compositional: Need more context for multi-hop reasoning
            base_ratio = 0.7  # 70%
        elif q_type == 'comparison':
            # Comparison: Need info from multiple entities
            base_ratio = 0.65  # 65%
        elif q_type == 'factoid':
            # Factoid: Can compress more
            base_ratio = 0.45  # 45%
        else:
            base_ratio = 0.55  # 55%

        # Adjust by reasoning hops
        if reasoning_hops >= 3:
            base_ratio = min(base_ratio + 0.15, 0.85)  # Keep more for complex queries
        elif reasoning_hops >= 2:
            base_ratio = min(base_ratio + 0.1, 0.8)

        # Blend with GPT-5 nano's compression preference (inverse: 0=keep all, 1=compress)
        # compression_preference high = compress more, so ratio should be lower
        final_ratio = base_ratio * (1.2 - compression_pref * 0.4)
        final_ratio = max(0.4, min(0.85, final_ratio))  # Clamp to [0.4, 0.85]

        logger.debug(f"Adaptive compression: type={q_type}, hops={reasoning_hops}, "
                    f"pref={compression_pref:.2f} -> ratio={final_ratio:.2f}")

        return final_ratio

    def _compute_num_sentences(
        self,
        total_sentences: int,
        compression_ratio: float
    ) -> int:
        """
        Compute number of sentences to select
        """
        num = int(total_sentences * compression_ratio)

        # Apply constraints
        num = max(num, self.min_sentences_per_doc)
        num = min(num, self.max_sentences_per_doc)
        num = min(num, total_sentences)

        return num

    def _estimate_compression_quality(
        self,
        selected_sentences: List[ScoredSentence],
        iri: IRI
    ) -> float:
        """
        Estimate quality of compression

        Quality = average sentence score
        """
        if not selected_sentences:
            return 0.0

        avg_score = np.mean([s.score for s in selected_sentences])

        return float(avg_score)

    def _count_entities(self, text: str, iri: IRI) -> int:
        """
        Count number of IRI entities in text
        """
        text_lower = text.lower()
        count = sum(1 for entity in iri.entities if entity.lower() in text_lower)
        return count

    def _group_by_document(
        self,
        scored_sentences: List[ScoredSentence]
    ) -> Dict[str, List[ScoredSentence]]:
        """
        Group sentences by document ID
        """
        doc_groups = {}

        for sent in scored_sentences:
            doc_id = sent.doc_id
            if doc_id not in doc_groups:
                doc_groups[doc_id] = []
            doc_groups[doc_id].append(sent)

        return doc_groups

    def _group_by_aspect(
        self,
        scored_sentences: List[ScoredSentence],
        iri: IRI
    ) -> Dict[str, List[ScoredSentence]]:
        """
        Group sentences by IRI aspect (for abstractive compression)
        """
        aspect_groups = {}

        # Simple grouping by entity matching
        for entity in iri.entities[:3]:  # Top-3 entities
            aspect_groups[entity] = []

            for sent in scored_sentences:
                if entity.lower() in sent.sentence.lower():
                    aspect_groups[entity].append(sent)

        return aspect_groups

    def _create_summary_prompt(
        self,
        aspect: str,
        sentences: List[ScoredSentence],
        max_tokens: int
    ) -> str:
        """
        Create prompt for abstractive summarization
        """
        sentence_text = '\n'.join([f"- {s.sentence}" for s in sentences])

        prompt = f"""Summarize the following sentences to answer questions about "{aspect}".

Sentences:
{sentence_text}

Provide a concise summary (max {max_tokens} tokens) that captures the key information:"""

        return prompt

    def to_documents(
        self,
        compressed_docs: List[CompressedDocument]
    ) -> List[Document]:
        """
        Convert CompressedDocuments back to Document format
        for Stage 3 (Set Selection)
        """
        from .data_structures import ModalityType

        documents = []

        for comp_doc in compressed_docs:
            doc = Document(
                doc_id=comp_doc.doc_id,
                content=comp_doc.compressed_text,
                modality=ModalityType.TEXT,
                metadata={
                    'title': comp_doc.doc_title,  # Preserve original title
                    'compression_ratio': comp_doc.compression_ratio,
                    'compression_quality': comp_doc.compression_quality,
                    'num_entities': comp_doc.num_entities,
                    'token_count': comp_doc.token_count,
                    'is_compressed': True
                },
                relevance_score=comp_doc.compression_quality  # Use quality as score
            )
            documents.append(doc)

        return documents
