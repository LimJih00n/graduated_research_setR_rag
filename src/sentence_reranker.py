"""
Stage 1: Sentence-Level Re-ranking
DSLR-inspired sentence-level document refinement
"""

import re
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from loguru import logger

from .data_structures import Document, IRI
from .config import OptimizationConfig


@dataclass
class ScoredSentence:
    """Sentence with importance score"""
    doc_id: str
    doc_title: str
    sentence: str
    position: int  # Position in original document
    score: float
    signals: Dict[str, float]  # Individual signal scores


class SentenceLevelReranker:
    """
    DSLR-inspired sentence-level re-ranking

    Key idea: Decompose documents into sentences, score each sentence
    based on multiple signals, and re-rank globally.
    """

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.encoder = getattr(config, 'encoder', None)

        # Signal weights (tunable) - optimized for GPT-5 nano IRI
        self.entity_weight = 0.35  # IRI entity matching (with importance)
        self.query_weight = 0.25   # Query relevance
        self.sf_weight = 0.30      # Supporting fact prediction (increased)
        self.position_weight = 0.10  # Position bias

        logger.info("Initialized Sentence-Level Reranker")
        logger.info(f"  Weights: Entity={self.entity_weight}, Query={self.query_weight}, "
                   f"SF={self.sf_weight}, Position={self.position_weight}")

    def rerank_sentences(
        self,
        documents: List[Document],
        iri: IRI,
        query: str,
        top_k_sentences: Optional[int] = None
    ) -> List[ScoredSentence]:
        """
        Decompose documents into sentences and re-rank globally

        Args:
            documents: List of candidate documents
            iri: Information requirements
            query: Original query
            top_k_sentences: Return top-k sentences (None = all)

        Returns:
            List of scored sentences, sorted by importance
        """
        all_sentences = []

        for doc in documents:
            # 1. Split document into sentences
            # Handle both 'text' and 'content' attributes for compatibility
            doc_text = getattr(doc, 'text', None) or getattr(doc, 'content', '')
            sentences = self._split_sentences(doc_text)

            for sent_idx, sentence in enumerate(sentences):
                # 2. Compute multi-signal score
                score, signals = self._compute_sentence_score(
                    sentence=sentence,
                    iri=iri,
                    query=query,
                    doc=doc,
                    position=sent_idx,
                    total_sentences=len(sentences)
                )

                scored_sent = ScoredSentence(
                    doc_id=getattr(doc, 'doc_id', getattr(doc, 'id', '')),
                    doc_title=doc.metadata.get('title', '') if doc.metadata else '',
                    sentence=sentence,
                    position=sent_idx,
                    score=score,
                    signals=signals
                )
                all_sentences.append(scored_sent)

        # 3. Global re-ranking
        ranked_sentences = sorted(all_sentences, key=lambda x: x.score, reverse=True)

        if top_k_sentences:
            ranked_sentences = ranked_sentences[:top_k_sentences]

        logger.info(f"Re-ranked {len(all_sentences)} sentences from {len(documents)} documents")
        logger.info(f"Returning top-{len(ranked_sentences)} sentences")

        return ranked_sentences

    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences
        Simple rule-based for now, can be improved with spaCy/NLTK
        """
        # Simple regex-based sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)

        # Filter out very short sentences (< 10 chars)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

        return sentences

    def _compute_sentence_score(
        self,
        sentence: str,
        iri: IRI,
        query: str,
        doc: Document,
        position: int,
        total_sentences: int
    ) -> Tuple[float, Dict[str, float]]:
        """
        Compute sentence importance using multiple signals

        Returns:
            (final_score, signal_dict)
        """
        signals = {}

        # Signal 1: IRI Entity Matching (40%)
        entity_score = self._compute_entity_score(sentence, iri, doc)
        signals['entity'] = entity_score

        # Signal 2: Query Relevance (30%)
        query_score = self._compute_query_relevance(sentence, query)
        signals['query'] = query_score

        # Signal 3: Supporting Fact Prediction (20%)
        sf_score = self._predict_supporting_fact(
            sentence=sentence,
            query=query,
            iri=iri,
            doc=doc
        )
        signals['sf_prediction'] = sf_score

        # Signal 4: Position Bias (10%)
        position_score = self._compute_position_score(position, total_sentences)
        signals['position'] = position_score

        # Weighted combination
        final_score = (
            self.entity_weight * entity_score +
            self.query_weight * query_score +
            self.sf_weight * sf_score +
            self.position_weight * position_score
        )

        return final_score, signals

    def _compute_entity_score(self, sentence: str, iri: IRI, doc: Document) -> float:
        """
        Score based on IRI entity matching with importance weighting
        """
        score = 0.0
        sentence_lower = sentence.lower()
        doc_title = doc.metadata.get('title', '').lower()

        # Get entity importance scores from GPT-5 nano IRI (if available)
        entity_importance = iri.constraints.get('entity_importance', []) if iri.constraints else []

        # Check entity presence in sentence with importance weighting
        for idx, entity in enumerate(iri.entities[:5]):  # Top-5 entities
            entity_lower = entity.lower()

            # Get importance weight (default 0.5 if not available)
            importance = entity_importance[idx] if idx < len(entity_importance) else 0.5

            if entity_lower in sentence_lower:
                # Weight by entity importance (more important entity = higher score)
                score += 0.4 * importance  # Entity in sentence

            if entity_lower in doc_title:
                score += 0.3 * importance  # Entity in document title (bonus)

        # Normalize to [0, 1]
        score = min(score, 1.0)

        return score

    def _compute_query_relevance(self, sentence: str, query: str) -> float:
        """
        Score based on query-sentence relevance
        Simple keyword overlap for now
        TODO: Use dense retrieval similarity if encoder available
        """
        if self.encoder is not None:
            # Use semantic similarity
            try:
                sent_emb = self.encoder.encode([sentence])[0]
                query_emb = self.encoder.encode([query])[0]
                similarity = np.dot(sent_emb, query_emb) / (
                    np.linalg.norm(sent_emb) * np.linalg.norm(query_emb)
                )
                return float(similarity)
            except Exception as e:
                logger.warning(f"Encoder failed: {e}, falling back to keyword overlap")

        # Fallback: Keyword overlap
        query_tokens = set(query.lower().split())
        sentence_tokens = set(sentence.lower().split())

        if len(query_tokens) == 0:
            return 0.0

        overlap = len(query_tokens & sentence_tokens)
        score = overlap / len(query_tokens)

        return score

    def _predict_supporting_fact(
        self,
        sentence: str,
        query: str,
        iri: IRI,
        doc: Document
    ) -> float:
        """
        Predict if sentence is a supporting fact

        Heuristics (can be replaced with learned model):
        1. Contains key entities
        2. Matches question type pattern
        3. Has answer-like structure
        """
        score = 0.0
        sentence_lower = sentence.lower()

        # 1. Entity density with importance weighting
        entity_importance = iri.constraints.get('entity_importance', []) if iri.constraints else []
        weighted_entity_score = 0.0
        for idx, entity in enumerate(iri.entities):
            if entity.lower() in sentence_lower:
                importance = entity_importance[idx] if idx < len(entity_importance) else 0.5
                weighted_entity_score += importance

        if weighted_entity_score >= 1.5:
            score += 0.5  # High entity coverage
        elif weighted_entity_score >= 0.8:
            score += 0.3
        elif weighted_entity_score > 0:
            score += 0.15

        # 2. Question type specific patterns (use constraints from GPT-5 nano)
        q_type = iri.constraints.get('query_type', 'unknown') if iri.constraints else 'unknown'

        if q_type == 'bridge':
            # Bridge: Look for connections and relationships
            bridge_keywords = ['is', 'was', 'are', 'were', 'located', 'born', 'founded',
                              'directed', 'written', 'played', 'known', 'called']
            if any(keyword in sentence_lower for keyword in bridge_keywords):
                score += 0.25

        elif q_type == 'comparison':
            # Comparison: Look for attributes that can be compared
            comparison_keywords = ['born', 'founded', 'established', 'american', 'british',
                                   'located', 'from', 'nationality', 'country', 'year']
            if any(keyword in sentence_lower for keyword in comparison_keywords):
                score += 0.25

        elif q_type == 'factoid':
            # Factoid: Look for definitive statements
            factoid_keywords = ['is', 'was', 'are', 'known as', 'called', 'named']
            if any(keyword in sentence_lower for keyword in factoid_keywords):
                score += 0.2

        elif q_type == 'compositional':
            # Compositional: Need multiple pieces of info
            score += 0.1  # All sentences potentially useful

        # 3. Document title match (high signal for HotpotQA)
        doc_title = doc.metadata.get('title', '').lower()
        if doc_title and len(doc_title) > 3:
            if doc_title in sentence_lower:
                score += 0.25
            # Bonus if title entity is in query
            if doc_title in query.lower():
                score += 0.15

        # Normalize
        score = min(score, 1.0)

        return score

    def _compute_position_score(self, position: int, total_sentences: int) -> float:
        """
        Position bias: Earlier sentences often more important
        """
        if total_sentences <= 1:
            return 1.0

        # Exponential decay: first sentence = 1.0, last = 0.5
        decay_rate = 0.1
        score = np.exp(-decay_rate * position)

        # Normalize to [0.5, 1.0] range
        score = 0.5 + 0.5 * score

        return score

    def group_by_document(
        self,
        scored_sentences: List[ScoredSentence]
    ) -> Dict[str, List[ScoredSentence]]:
        """
        Group re-ranked sentences back by document

        Returns:
            Dictionary mapping doc_id -> list of sentences
        """
        doc_groups = {}

        for sent in scored_sentences:
            doc_id = sent.doc_id
            if doc_id not in doc_groups:
                doc_groups[doc_id] = []
            doc_groups[doc_id].append(sent)

        return doc_groups
