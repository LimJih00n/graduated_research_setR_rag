#!/usr/bin/env python3
"""
MultiHop-RAG Experiment
- Tests SetR and RCS-RAG on MultiHop-RAG dataset
- News articles from TechCrunch, The Verge, etc.
- Query types: inference, comparison, temporal
"""

import os
import sys
import json
import time
import string
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field, asdict
from collections import Counter
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger

# Core imports
from src.data_structures import Document, IRI, ModalityType
from src.config import OptimizationConfig
from src.fl_greedy import FacilityLocationGreedy, FLGreedyWithEarlyStop, ICASWithFLRerank, run_icas_fl_rerank
from src.answer_generator_gpt import GPTAnswerGenerator

# Optional GPT-5 Nano IRI extractor
try:
    from src.iri_extractor_gpt5 import GPT5NanoIRIExtractor
    HAS_GPT_IRI = True
except ImportError:
    HAS_GPT_IRI = False
    logger.warning("GPT-5 Nano IRI Extractor not available")

# Optional RCS imports
try:
    from src.rcs_pipeline import RCSPipeline
    HAS_RCS = True
except ImportError:
    HAS_RCS = False
    logger.warning("RCS Pipeline not available")

# TBSC imports
try:
    from src.tbsc_selector import TBSCSelector, TBSCHybridSelector, TBSCEnhancedSelector, run_tbsc, run_tbsc_er
    HAS_TBSC = True
except ImportError:
    HAS_TBSC = False
    logger.warning("TBSC Selector not available")

# SCS imports (Submodular Coverage Selection)
try:
    from src.scs_selector import SubmodularCoverageSelector, SCSEnhancedSelector, run_scs, run_scs_enhanced
    HAS_SCS = True
except ImportError:
    HAS_SCS = False
    logger.warning("SCS Selector not available")

# RGSS imports (Recall-Guided Submodular Selection)
try:
    from src.rgss_selector import RecallGuidedSubmodularSelector, RGSSEnhanced, run_rgss, run_rgss_enhanced
    HAS_RGSS = True
except ImportError:
    HAS_RGSS = False
    logger.warning("RGSS Selector not available")

# RDS imports (Relevance-Diversity Selection)
try:
    from src.rds_selector import RelevanceDiversitySelector, RDSEnhancedSelector, run_rds, run_rds_enhanced
    HAS_RDS = True
except ImportError:
    HAS_RDS = False
    logger.warning("RDS Selector not available")

# BADS imports (Bridge-Aware Document Selection)
try:
    from src.bads_selector import BridgeAwareDocumentSelector, BADSEnhancedSelector, run_bads, run_bads_enhanced
    HAS_BADS = True
except ImportError:
    HAS_BADS = False
    logger.warning("BADS Selector not available")

# ICAS imports (IRI Coverage-based Adaptive Selection)
try:
    from src.iri_coverage_selector import IRICoverageSelector, run_icas, run_rf_icas, run_simple_icas
    HAS_ICAS = True
except ImportError:
    HAS_ICAS = False
    logger.warning("ICAS Selector not available")


@dataclass
class ExperimentResult:
    """Single experiment result"""
    method: str
    query_id: str
    question: str
    question_type: str

    # Gold standard
    gold_answer: str
    gold_sp_titles: List[str]

    # Generated
    generated_answer: str
    selected_titles: List[str]

    # Answer metrics
    em: float  # Exact Match
    f1: float  # F1 Score
    precision: float
    recall: float

    # Supporting Fact metrics
    sp_em: float  # SP Exact Match (all SF found)
    sp_recall: float
    sp_precision: float
    sp_f1: float

    # Efficiency
    num_docs_selected: int
    total_tokens: int
    time_seconds: float

    # Details
    details: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# Metrics (same as HotpotQA official)
# ============================================================

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_f1(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    """Compute F1, Precision, Recall between prediction and ground truth."""
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = 1.0 * num_same / len(prediction_tokens) if prediction_tokens else 0.0
    recall = 1.0 * num_same / len(ground_truth_tokens) if ground_truth_tokens else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return f1, precision, recall


def compute_em(prediction: str, ground_truth: str) -> float:
    """Compute Exact Match."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_sp_metrics(selected_titles: List[str], gold_sp_titles: List[str]) -> Tuple[float, float, float, float]:
    """
    Compute Supporting Fact metrics at document level.

    Returns:
        (sp_em, sp_recall, sp_precision, sp_f1)
    """
    selected_set = set(selected_titles)
    gold_set = set(gold_sp_titles)

    if not gold_set:
        return 1.0, 1.0, 1.0, 1.0

    # How many gold SFs are found
    found = selected_set & gold_set

    sp_recall = len(found) / len(gold_set)
    sp_precision = len(found) / len(selected_set) if selected_set else 0.0
    sp_f1 = (2 * sp_precision * sp_recall) / (sp_precision + sp_recall) if (sp_precision + sp_recall) > 0 else 0.0
    sp_em = float(gold_set <= selected_set)  # All gold SFs must be in selected

    return sp_em, sp_recall, sp_precision, sp_f1


# ============================================================
# Data Loading
# ============================================================

class MultiHopRAGLoader:
    """Load MultiHop-RAG data"""

    def __init__(self, data_path: str = "datasets/multihop_rag/multihop_rag_hotpot_format.json"):
        self.data_path = Path(data_path)

    def load(self, num_samples: int = 10) -> List[Dict]:
        """Load N samples"""
        logger.info(f"Loading {num_samples} samples from {self.data_path}")

        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return data[:num_samples]

    def get_documents(self, item: Dict) -> List[Document]:
        """Convert MultiHop-RAG context to Document objects"""
        documents = []

        for idx, doc_info in enumerate(item['context']):
            # MultiHop-RAG format: {title, text, source}
            title = doc_info.get('title', f'doc_{idx}')
            text = doc_info.get('text', '')
            source = doc_info.get('source', '')

            doc = Document(
                doc_id=f"doc_{idx}",
                content=text,
                modality=ModalityType.TEXT,
                metadata={
                    'title': title,
                    'source': source,
                    'idx': idx
                }
            )
            # Initial relevance score
            doc.relevance_score = 0.5
            documents.append(doc)

        return documents

    def get_gold_sp(self, item: Dict) -> List[str]:
        """
        Get gold supporting fact titles.
        MultiHop-RAG uses 'supporting_facts_titles' directly.
        """
        return item.get('supporting_facts_titles', [])


class HotpotQADistractorLoader:
    """Load HotpotQA Distractor data (10 docs: 2 gold + 8 distractors)"""

    def __init__(self, data_path: str = "datasets/hotpotqa/dev_distractor.json"):
        self.data_path = Path(data_path)

    def load(self, num_samples: int = 10) -> List[Dict]:
        """Load N samples"""
        logger.info(f"Loading {num_samples} samples from {self.data_path}")

        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        samples = []
        for item in data[:num_samples]:
            # Get supporting fact titles
            sf_titles = list(set([sf[0] for sf in item.get('supporting_facts', [])]))

            samples.append({
                'question': item['question'],
                'answer': item['answer'],
                'type': item.get('type', 'unknown'),  # comparison, bridge
                'level': item.get('level', 'unknown'),  # hard, medium, easy
                'context': item.get('context', []),
                'supporting_facts': item.get('supporting_facts', []),
                'supporting_facts_titles': sf_titles
            })

        return samples

    def get_documents(self, item: Dict) -> List[Document]:
        """Convert HotpotQA context to Document objects"""
        documents = []

        for idx, (title, sentences) in enumerate(item['context']):
            text = ' '.join(sentences)

            doc = Document(
                doc_id=f"doc_{idx}",
                content=text,
                modality=ModalityType.TEXT,
                metadata={
                    'title': title,
                    'idx': idx,
                    'num_sentences': len(sentences)
                }
            )
            doc.relevance_score = 0.5
            documents.append(doc)

        return documents

    def get_gold_sp(self, item: Dict) -> List[str]:
        """Get gold supporting fact titles"""
        return item.get('supporting_facts_titles', [])


class MuSiQueLoader:
    """Load MuSiQue data (2-4 hop reasoning)"""

    def __init__(self, data_path: str = "datasets/musique/data/musique_full_v1.0_dev.jsonl"):
        self.data_path = Path(data_path)

    def load(self, num_samples: int = 10) -> List[Dict]:
        """Load N samples (only answerable=True)"""
        logger.info(f"Loading {num_samples} answerable samples from {self.data_path}")

        samples = []
        skipped = 0
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if len(samples) >= num_samples:
                    break
                item = json.loads(line)

                # Skip unanswerable questions
                if not item.get('answerable', True):
                    skipped += 1
                    continue

                # Convert to common format
                samples.append({
                    'question': item['question'],
                    'answer': item['answer'],
                    'type': 'multi_hop',  # MuSiQue is all multi-hop
                    'context': item.get('paragraphs', []),
                    'supporting_facts_titles': [
                        p['title'] for p in item.get('paragraphs', [])
                        if p.get('is_supporting', False)
                    ]
                })

        logger.info(f"Loaded {len(samples)} answerable samples (skipped {skipped} unanswerable)")
        return samples

    def get_documents(self, item: Dict) -> List[Document]:
        """Convert MuSiQue paragraphs to Document objects"""
        documents = []

        for idx, para in enumerate(item['context']):
            title = para.get('title', f'doc_{idx}')
            text = para.get('paragraph_text', '')

            doc = Document(
                doc_id=f"doc_{idx}",
                content=text,
                modality=ModalityType.TEXT,
                metadata={
                    'title': title,
                    'idx': idx,
                    'is_supporting': para.get('is_supporting', False)
                }
            )
            doc.relevance_score = 0.5
            documents.append(doc)

        return documents

    def get_gold_sp(self, item: Dict) -> List[str]:
        """Get gold supporting fact titles"""
        return item.get('supporting_facts_titles', [])


# ============================================================
# Retrieval Simulation (BM25-like scoring)
# ============================================================

def simple_tokenize(text: str) -> List[str]:
    """Simple tokenization"""
    text = text.lower()
    for p in string.punctuation:
        text = text.replace(p, ' ')
    return [t for t in text.split() if t and len(t) > 1]


def compute_bm25_score(query_tokens: List[str], doc_tokens: List[str],
                       avg_doc_len: float = 100, k1: float = 1.5, b: float = 0.75) -> float:
    """Simple BM25 scoring"""
    doc_len = len(doc_tokens)
    score = 0.0

    doc_tf = Counter(doc_tokens)

    for token in query_tokens:
        if token in doc_tf:
            tf = doc_tf[token]
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avg_doc_len)
            score += numerator / denominator

    return score


def simulate_retrieval(query: str, documents: List[Document]) -> List[Document]:
    """
    Simulate retrieval by computing BM25-like scores.
    """
    query_tokens = simple_tokenize(query)

    # Compute scores
    avg_doc_len = sum(len(simple_tokenize(d.content)) for d in documents) / len(documents) if documents else 100

    for doc in documents:
        doc_tokens = simple_tokenize(doc.content)
        title_tokens = simple_tokenize(doc.metadata.get('title', ''))

        # BM25 on content
        content_score = compute_bm25_score(query_tokens, doc_tokens, avg_doc_len)

        # Title match bonus
        title_score = compute_bm25_score(query_tokens, title_tokens, avg_doc_len=10) * 2.0

        doc.relevance_score = content_score + title_score

    # Normalize scores to [0, 1]
    max_score = max((d.relevance_score for d in documents), default=1)
    if max_score > 0:
        for doc in documents:
            doc.relevance_score = doc.relevance_score / max_score

    return documents


# ============================================================
# Selection Methods
# ============================================================

def run_top_k(documents: List[Document], k: int) -> List[Document]:
    """Top-k by relevance score"""
    sorted_docs = sorted(documents, key=lambda d: d.relevance_score or 0, reverse=True)
    return sorted_docs[:k]


def run_fl_greedy(documents: List[Document], iri: IRI, k: int, config: OptimizationConfig, query: str = None) -> List[Document]:
    """FL Greedy (SetR)"""
    fl = FacilityLocationGreedy(config)
    selected_set, stats = fl.solve(documents=documents, iri=iri, k=k, query=query)
    return list(selected_set)


def run_fl_greedy_es(documents: List[Document], iri: IRI, k: int, config: OptimizationConfig, query: str = None) -> List[Document]:
    """FL Greedy with Early Stopping - 정확도 유지 + 토큰 절감"""
    fl_es = FLGreedyWithEarlyStop(config)
    selected_set, stats = fl_es.solve(documents=documents, iri=iri, k=k, query=query)

    # Log early stopping info
    if stats.get('early_stopped', False):
        logger.info(f"FL-ES: Early stopped ({stats.get('stop_reason', 'unknown')}), "
                   f"selected {stats.get('iterations', 0)}/{k} docs")

    return list(selected_set)


def run_top_k_rerank(documents: List[Document], iri: IRI, query: str,
                     k: int, config: OptimizationConfig) -> List[Document]:
    """Top-k with Sentence-Level Re-ranking (Stage 1 of RCS only)"""
    try:
        from src.sentence_reranker import SentenceLevelReranker

        reranker = SentenceLevelReranker(config)

        # Re-rank sentences and aggregate to document scores
        scored_sentences = reranker.rerank_sentences(
            documents=documents,
            iri=iri,
            query=query,
            top_k_sentences=None
        )

        # Aggregate sentence scores to document scores
        doc_scores = {}
        for sent in scored_sentences:
            if sent.doc_id not in doc_scores:
                doc_scores[sent.doc_id] = []
            doc_scores[sent.doc_id].append(sent.score)

        # Update document relevance scores
        import numpy as np
        for doc in documents:
            if doc.doc_id in doc_scores:
                scores = doc_scores[doc.doc_id]
                # Use max + mean combination
                rerank_score = 0.7 * max(scores) + 0.3 * np.mean(scores)
                # Blend with original score
                original_score = doc.relevance_score or 0.5
                doc.relevance_score = 0.4 * original_score + 0.6 * rerank_score

        # Return top-k by new scores
        sorted_docs = sorted(documents, key=lambda d: d.relevance_score or 0, reverse=True)
        return sorted_docs[:k]

    except Exception as e:
        logger.warning(f"Re-ranking failed: {e}, falling back to top_k")
        return run_top_k(documents, k)


def run_sler(documents: List[Document], iri: IRI, query: str,
             k: int, config: OptimizationConfig,
             target_tokens: int = 80) -> List[Document]:
    """
    SLER: Sentence-Level Extraction with Re-ranking

    Algorithm:
    1. Re-rank ALL sentences globally
    2. Select top-k documents by max sentence score
    3. Extract ONLY top sentences from each doc (aggressive compression)
    4. Return k compressed documents within token budget

    Args:
        documents: Candidate documents
        iri: Information requirements
        query: Query string
        k: Number of source documents to select
        config: Configuration
        target_tokens: Target token count (default 80, ~60% reduction from ~130)
    """
    try:
        from src.sentence_reranker import SentenceLevelReranker
        import numpy as np

        reranker = SentenceLevelReranker(config)

        # Step 1: Re-rank ALL sentences globally
        scored_sentences = reranker.rerank_sentences(
            documents=documents,
            iri=iri,
            query=query,
            top_k_sentences=None
        )

        if not scored_sentences:
            logger.warning("SLER: No sentences scored, falling back to top_k")
            return run_top_k(documents, k)

        # Build doc_id -> Document mapping
        doc_map = {doc.doc_id: doc for doc in documents}

        # Step 2: Find top-k documents by max sentence score
        doc_best_sentences = {}
        for sent in scored_sentences:
            if sent.doc_id not in doc_best_sentences:
                doc_best_sentences[sent.doc_id] = []
            doc_best_sentences[sent.doc_id].append(sent)

        # Sort docs by their max sentence score
        doc_max_scores = {
            doc_id: max(s.score for s in sents)
            for doc_id, sents in doc_best_sentences.items()
        }
        top_k_doc_ids = sorted(doc_max_scores.keys(), key=lambda x: doc_max_scores[x], reverse=True)[:k]

        # Step 3: For each top-k doc, select sentences within token budget
        tokens_per_doc = target_tokens // k  # Distribute budget evenly
        compressed_docs = []

        for doc_id in top_k_doc_ids:
            orig_doc = doc_map.get(doc_id)
            if not orig_doc:
                continue

            # Get sentences for this doc, sorted by score
            doc_sents = sorted(doc_best_sentences[doc_id], key=lambda x: x.score, reverse=True)

            # Select sentences within token budget for this doc
            selected_sents = []
            doc_tokens = 0

            for sent in doc_sents:
                sent_tokens = len(sent.sentence.split())
                if doc_tokens + sent_tokens <= tokens_per_doc or not selected_sents:
                    selected_sents.append(sent)
                    doc_tokens += sent_tokens
                    if doc_tokens >= tokens_per_doc:
                        break

            if not selected_sents:
                continue

            # Sort by position for coherence
            selected_sents = sorted(selected_sents, key=lambda x: x.position)

            # Create compressed text
            compressed_text = ' '.join([s.sentence for s in selected_sents])
            max_score = max(s.score for s in selected_sents)

            compressed_doc = Document(
                doc_id=doc_id,
                content=compressed_text,
                modality=orig_doc.modality,
                metadata={
                    **orig_doc.metadata,
                    'is_compressed': True,
                    'original_tokens': len(orig_doc.content.split()),
                    'compressed_tokens': len(compressed_text.split()),
                    'num_sentences': len(selected_sents),
                    'compression_ratio': len(compressed_text) / max(len(orig_doc.content), 1)
                },
                relevance_score=max_score
            )
            compressed_docs.append(compressed_doc)

        # Sort by relevance score
        compressed_docs = sorted(compressed_docs, key=lambda d: d.relevance_score or 0, reverse=True)

        total_tokens = sum(len(d.content.split()) for d in compressed_docs)
        logger.debug(f"SLER: {len(compressed_docs)} docs, {total_tokens} tokens (target={target_tokens})")

        return compressed_docs

    except Exception as e:
        logger.warning(f"SLER failed: {e}, falling back to top_k_rerank")
        import traceback
        traceback.print_exc()
        return run_top_k_rerank(documents, iri, query, k, config)


def run_tbsc_method(documents: List[Document], iri: IRI, query: str,
                    token_budget: int, config: OptimizationConfig,
                    mode: str = "sentence") -> List[Document]:
    """
    TBSC: Token-Budget Submodular Coverage

    Key innovations:
    1. Token budget constraint instead of fixed k
    2. Gain-per-token ratio for cost-effective selection
    3. SMI-based objective (query relevance + coverage)
    4. Sentence-level granularity option

    Args:
        documents: Candidate documents
        iri: Information requirements
        query: Query string
        token_budget: Maximum tokens (e.g., 100)
        config: Configuration
        mode: "sentence", "document", or "hybrid"

    Returns:
        List of selected (possibly compressed) documents
    """
    if not HAS_TBSC:
        logger.warning("TBSC not available, falling back to top_k")
        k = max(3, token_budget // 40)  # Estimate k from budget
        return run_top_k(documents, k)

    try:
        # Use TBSC selector
        selected_docs = run_tbsc(
            documents=documents,
            iri=iri,
            token_budget=token_budget,
            config=config,
            query=query,
            mode=mode
        )

        if not selected_docs:
            logger.warning("TBSC returned empty, falling back to top_k")
            k = max(3, token_budget // 40)
            return run_top_k(documents, k)

        total_tokens = sum(len(d.content.split()) for d in selected_docs)
        logger.debug(f"TBSC ({mode}): {len(selected_docs)} docs, {total_tokens} tokens (budget={token_budget})")

        return selected_docs

    except Exception as e:
        logger.warning(f"TBSC failed: {e}, falling back to top_k")
        import traceback
        traceback.print_exc()
        k = max(3, token_budget // 40)
        return run_top_k(documents, k)


def run_tbsc_er_method(documents: List[Document], iri: IRI, query: str,
                       token_budget: int, config: OptimizationConfig,
                       mode: str = "sentence") -> List[Document]:
    """
    TBSC-ER: Token-Budget Submodular Coverage with Entity-Relevance Hybrid

    Improvements over vanilla TBSC:
    1. Relevance pre-filtering (avoid irrelevant diverse docs)
    2. Hybrid scoring (coverage + relevance + entity overlap)
    3. Query-type constraints (comparison queries)
    4. Entity anchoring

    Args:
        documents: Candidate documents
        iri: Information requirements
        query: Query string
        token_budget: Maximum tokens
        config: Configuration
        mode: "sentence" or "document"

    Returns:
        List of selected (possibly compressed) documents
    """
    if not HAS_TBSC:
        logger.warning("TBSC-ER not available, falling back to top_k")
        k = max(3, token_budget // 40)
        return run_top_k(documents, k)

    try:
        selected_docs = run_tbsc_er(
            documents=documents,
            iri=iri,
            token_budget=token_budget,
            config=config,
            query=query,
            mode=mode
        )

        if not selected_docs:
            logger.warning("TBSC-ER returned empty, falling back to top_k")
            k = max(3, token_budget // 40)
            return run_top_k(documents, k)

        total_tokens = sum(len(d.content.split()) for d in selected_docs)
        logger.debug(f"TBSC-ER ({mode}): {len(selected_docs)} docs, {total_tokens} tokens (budget={token_budget})")

        return selected_docs

    except Exception as e:
        logger.warning(f"TBSC-ER failed: {e}, falling back to top_k")
        import traceback
        traceback.print_exc()
        k = max(3, token_budget // 40)
        return run_top_k(documents, k)


def run_scs_method(documents: List[Document], iri: IRI, query: str,
                   token_budget: int, config: OptimizationConfig,
                   enhanced: bool = False) -> List[Document]:
    """
    SCS: Submodular Coverage Selection

    Key innovations:
    1. Submodular function combining relevance, coverage, diversity
    2. Greedy selection with marginal gain guarantees
    3. Cost-effective selection (gain per token)
    4. Query-type aware optimization (enhanced mode)

    Args:
        documents: Candidate documents
        iri: Information requirements
        query: Query string
        token_budget: Maximum tokens
        config: Configuration
        enhanced: Use enhanced version with query-type awareness

    Returns:
        List of selected documents
    """
    if not HAS_SCS:
        logger.warning("SCS not available, falling back to top_k")
        k = max(3, token_budget // 40)
        return run_top_k(documents, k)

    try:
        if enhanced:
            selected_docs = run_scs_enhanced(
                documents=documents,
                iri=iri,
                token_budget=token_budget,
                config=config,
                query=query
            )
        else:
            selected_docs = run_scs(
                documents=documents,
                iri=iri,
                token_budget=token_budget,
                config=config,
                query=query
            )

        if not selected_docs:
            logger.warning("SCS returned empty, falling back to top_k")
            k = max(3, token_budget // 40)
            return run_top_k(documents, k)

        total_tokens = sum(len(d.content.split()) for d in selected_docs)
        mode = "enhanced" if enhanced else "basic"
        logger.debug(f"SCS ({mode}): {len(selected_docs)} docs, {total_tokens} tokens (budget={token_budget})")

        return selected_docs

    except Exception as e:
        logger.warning(f"SCS failed: {e}, falling back to top_k")
        import traceback
        traceback.print_exc()
        k = max(3, token_budget // 40)
        return run_top_k(documents, k)


def run_rgss_method(documents: List[Document], iri: IRI, query: str,
                    token_budget: int, config: OptimizationConfig,
                    enhanced: bool = False) -> List[Document]:
    """
    RGSS: Recall-Guided Submodular Selection

    Key innovations:
    1. Two-phase selection: Coverage guarantee + Submodular refinement
    2. Bridge entity detection for multi-hop questions
    3. Entity coverage guarantee for high SP recall
    4. Query-type aware optimization (enhanced mode)

    Args:
        documents: Candidate documents
        iri: Information requirements
        query: Query string
        token_budget: Maximum tokens
        config: Configuration
        enhanced: Use enhanced version with query-type awareness

    Returns:
        List of selected documents
    """
    if not HAS_RGSS:
        logger.warning("RGSS not available, falling back to top_k")
        k = max(3, token_budget // 40)
        return run_top_k(documents, k)

    try:
        if enhanced:
            selected_docs = run_rgss_enhanced(
                documents=documents,
                iri=iri,
                token_budget=token_budget,
                config=config,
                query=query
            )
        else:
            selected_docs = run_rgss(
                documents=documents,
                iri=iri,
                token_budget=token_budget,
                config=config,
                query=query
            )

        if not selected_docs:
            logger.warning("RGSS returned empty, falling back to top_k")
            k = max(3, token_budget // 40)
            return run_top_k(documents, k)

        total_tokens = sum(len(d.content.split()) for d in selected_docs)
        mode = "enhanced" if enhanced else "basic"
        logger.debug(f"RGSS ({mode}): {len(selected_docs)} docs, {total_tokens} tokens (budget={token_budget})")

        return selected_docs

    except Exception as e:
        logger.warning(f"RGSS failed: {e}, falling back to top_k")
        import traceback
        traceback.print_exc()
        k = max(3, token_budget // 40)
        return run_top_k(documents, k)


def run_rds_method(documents: List[Document], iri: IRI, query: str,
                   k: int, config: OptimizationConfig,
                   enhanced: bool = False) -> List[Document]:
    """
    RDS: Relevance-Diversity Selection

    Key innovations:
    1. Balances relevance and diversity instead of entity coverage
    2. Greedy selection with diversity bonus for dissimilar documents
    3. Query-type aware weight adjustment (enhanced mode)

    Args:
        documents: Candidate documents
        iri: Information requirements
        query: Query string
        k: Number of documents to select
        config: Configuration
        enhanced: Use enhanced version

    Returns:
        List of selected documents
    """
    if not HAS_RDS:
        logger.warning("RDS not available, falling back to top_k")
        return run_top_k(documents, k)

    try:
        if enhanced:
            selected_docs = run_rds_enhanced(
                documents=documents,
                iri=iri,
                k=k,
                config=config,
                query=query
            )
        else:
            selected_docs = run_rds(
                documents=documents,
                iri=iri,
                k=k,
                config=config,
                query=query
            )

        if not selected_docs:
            logger.warning("RDS returned empty, falling back to top_k")
            return run_top_k(documents, k)

        mode = "enhanced" if enhanced else "basic"
        logger.debug(f"RDS ({mode}): {len(selected_docs)} docs selected")

        return selected_docs

    except Exception as e:
        logger.warning(f"RDS failed: {e}, falling back to top_k")
        import traceback
        traceback.print_exc()
        return run_top_k(documents, k)


def run_bads_method(documents: List[Document], iri: IRI, query: str,
                    k: int, config: OptimizationConfig,
                    enhanced: bool = False) -> List[Document]:
    """
    BADS: Bridge-Aware Document Selection

    Key innovations:
    1. Exploits bridge entities that connect Gold Supporting Facts
    2. Multi-hop reasoning chain detection
    3. Entity-Document graph analysis for connectivity scoring
    4. Query-type aware optimization (enhanced mode)

    Core Insight: Gold SFs in multi-hop QA are connected via bridge entities.
    Documents that form reasoning chains are more likely to be Gold SFs.

    Args:
        documents: Candidate documents
        iri: Information requirements
        query: Query string
        k: Number of documents to select
        config: Configuration
        enhanced: Use enhanced version with query-type awareness

    Returns:
        List of selected documents forming reasoning chains
    """
    if not HAS_BADS:
        logger.warning("BADS not available, falling back to top_k")
        return run_top_k(documents, k)

    try:
        if enhanced:
            selected_docs = run_bads_enhanced(
                documents=documents,
                iri=iri,
                k=k,
                config=config,
                query=query
            )
        else:
            selected_docs = run_bads(
                documents=documents,
                iri=iri,
                k=k,
                config=config,
                query=query
            )

        if not selected_docs:
            logger.warning("BADS returned empty, falling back to top_k")
            return run_top_k(documents, k)

        mode = "enhanced" if enhanced else "basic"
        logger.debug(f"BADS ({mode}): {len(selected_docs)} docs selected")

        return selected_docs

    except Exception as e:
        logger.warning(f"BADS failed: {e}, falling back to top_k")
        import traceback
        traceback.print_exc()
        return run_top_k(documents, k)


def run_rcs_pipeline(documents: List[Document], iri: IRI, query: str,
                     k: int, config: OptimizationConfig) -> List[Document]:
    """RCS-RAG Pipeline"""
    if not HAS_RCS:
        logger.warning("RCS not available, falling back to FL Greedy")
        return run_fl_greedy(documents, iri, k, config, query)

    try:
        pipeline = RCSPipeline(
            config=config,
            compression_mode='extractive',
            compression_ratio=0.5,
            enable_stage1=True,
            enable_stage2=True,
            enable_stage3=True
        )

        result = pipeline.run(
            candidates=documents,
            iri=iri,
            query=query,
            k=k
        )

        return result.selected_documents
    except Exception as e:
        logger.error(f"RCS failed: {e}, falling back to FL Greedy")
        return run_fl_greedy(documents, iri, k, config, query)


# ============================================================
# Main Experiment
# ============================================================

def run_experiment(
    num_samples: int = 10,
    k: int = 5,
    methods: List[str] = None,
    use_answer_generation: bool = True,
    api_model: str = "gpt-4o-mini",
    use_encoder: bool = False,
    use_gpt_iri: bool = False,
    data_path: str = "datasets/multihop_rag/multihop_rag_hotpot_format.json"
) -> List[ExperimentResult]:
    """
    Run comparison experiment on MultiHop-RAG.

    Args:
        num_samples: Number of samples
        k: Number of documents to select
        methods: Methods to test ['top_k', 'fl_greedy', 'rcs']
        use_answer_generation: Whether to generate answers via API
        api_model: Model for answer generation
        use_encoder: Whether to use sentence-transformers encoder
        use_gpt_iri: Whether to use GPT-5 Nano for IRI extraction
        data_path: Path to dataset
    """
    if methods is None:
        methods = ['top_k', 'fl_greedy']

    # Initialize - select loader based on data path
    if 'musique' in data_path.lower():
        loader = MuSiQueLoader(data_path)
        dataset_name = "MuSiQue (2-4 hop)"
    elif 'multihop_rag' in data_path.lower():
        loader = MultiHopRAGLoader(data_path)
        dataset_name = "MultiHop-RAG (News articles)"
    elif 'hotpot' in data_path.lower() or 'distractor' in data_path.lower():
        loader = HotpotQADistractorLoader(data_path)
        dataset_name = "HotpotQA Distractor (10 docs)"
    else:
        loader = MultiHopRAGLoader(data_path)
        dataset_name = "Unknown dataset"

    config = OptimizationConfig()

    # Optional: Add encoder
    if use_encoder:
        try:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer('all-MiniLM-L6-v2')
            config.encoder = encoder
            logger.info("Encoder loaded: all-MiniLM-L6-v2")
        except Exception as e:
            logger.warning(f"Failed to load encoder: {e}")
    else:
        logger.info("Running without encoder (using keyword matching)")

    # IRI Extraction setup
    iri_extractor = None
    if use_gpt_iri and HAS_GPT_IRI:
        try:
            iri_extractor = GPT5NanoIRIExtractor(model="gpt-5-nano")
            logger.info("Using GPT-5 Nano IRI Extractor")
        except Exception as e:
            logger.warning(f"Failed to initialize GPT IRI: {e}")

    # Answer Generator
    answer_generator = None
    if use_answer_generation:
        try:
            answer_generator = GPTAnswerGenerator(model=api_model)
            logger.info(f"Answer generator initialized: {api_model}")
        except Exception as e:
            logger.warning(f"Answer generator failed: {e}")

    # Load data
    samples = loader.load(num_samples)

    results = []

    logger.info("=" * 70)
    logger.info(f"EXPERIMENT: Set Selection vs Baselines")
    logger.info(f"  Dataset: {dataset_name}")
    logger.info(f"  Samples: {num_samples}, k={k}")
    logger.info(f"  Methods: {methods}")
    logger.info(f"  Answer Generation: {use_answer_generation}")
    logger.info("=" * 70)

    for idx, item in enumerate(samples):
        question = item['question']
        gold_answer = item['answer']
        q_type = item.get('type', 'unknown')
        q_id = f"mhrag_{idx}"

        logger.info(f"\n[{idx+1}/{num_samples}] Q: {question[:60]}...")
        logger.info(f"  Answer: {gold_answer[:50]}..., Type: {q_type}")

        # Get documents and gold SPs
        documents = loader.get_documents(item)
        gold_sp_titles = loader.get_gold_sp(item)

        logger.info(f"  Documents: {len(documents)}, Gold SF: {len(gold_sp_titles)} titles")

        # Simulate retrieval
        documents = simulate_retrieval(question, documents)

        # Add embeddings if encoder available
        encoder = getattr(config, 'encoder', None)
        if encoder is not None:
            for doc in documents:
                try:
                    doc.embedding = encoder.encode(doc.content, normalize_embeddings=True, show_progress_bar=False)
                except Exception as e:
                    logger.warning(f"Failed to encode doc {doc.doc_id}: {e}")

        # Extract IRI
        if iri_extractor:
            try:
                iri = iri_extractor.extract(question)
                logger.debug(f"  GPT IRI: {iri.entities[:3]}... type={iri.constraints.get('query_type', 'unknown')}")
            except Exception as e:
                logger.warning(f"IRI extraction failed: {e}")
                iri = _simple_iri(question, q_type)
        else:
            iri = _simple_iri(question, q_type)

        # Test each method
        for method in methods:
            start_time = time.time()

            if method == 'top_k':
                selected = run_top_k(documents, k)
            elif method == 'top_k_rerank':
                selected = run_top_k_rerank(documents, iri, question, k, config)
            elif method == 'sler':
                # SLER with target tokens based on k
                # k=3: 80 tokens, k=5: 100 tokens, k=7: 120 tokens
                target_tokens = 60 + k * 10
                selected = run_sler(documents, iri, question, k, config, target_tokens=target_tokens)
            elif method == 'fl_greedy':
                selected = run_fl_greedy(documents, iri, k, config, query=question)
            elif method == 'fl_greedy_es':
                # FL Greedy with Early Stopping - 정확도 유지 + 토큰 절감
                selected = run_fl_greedy_es(documents, iri, k, config, query=question)
            elif method == 'icas_fl_rerank':
                # ICAS + FL Rerank: ICAS로 선택 + FL로 재정렬
                selected = run_icas_fl_rerank(documents, iri, k, config, query=question)
            elif method == 'rcs':
                selected = run_rcs_pipeline(documents, iri, question, k, config)
            elif method == 'tbsc':
                # TBSC sentence-level (default)
                # Token budget based on k: k=3 → 90, k=5 → 110, k=7 → 130
                token_budget = 60 + k * 10
                selected = run_tbsc_method(documents, iri, question, token_budget, config, mode="sentence")
            elif method == 'tbsc_doc':
                # TBSC document-level
                token_budget = 60 + k * 10
                selected = run_tbsc_method(documents, iri, question, token_budget, config, mode="document")
            elif method == 'tbsc_hybrid':
                # TBSC hybrid (doc filter + sentence selection)
                token_budget = 60 + k * 10
                selected = run_tbsc_method(documents, iri, question, token_budget, config, mode="hybrid")
            elif method == 'tbsc_er':
                # TBSC-ER: Enhanced with Entity-Relevance Hybrid
                # Improvements: relevance filtering, hybrid scoring, query-type constraints
                token_budget = 60 + k * 10
                selected = run_tbsc_er_method(documents, iri, question, token_budget, config, mode="sentence")
            elif method == 'scs':
                # SCS: Submodular Coverage Selection
                # Combines relevance, coverage, diversity with marginal gain optimization
                token_budget = 60 + k * 10
                selected = run_scs_method(documents, iri, question, token_budget, config, enhanced=False)
            elif method == 'scs_enhanced':
                # SCS-Enhanced: Query-type aware submodular selection
                # Adjusts weights based on query type (comparison, temporal, etc.)
                token_budget = 60 + k * 10
                selected = run_scs_method(documents, iri, question, token_budget, config, enhanced=True)
            elif method == 'rgss':
                # RGSS: Recall-Guided Submodular Selection
                # Two-phase: coverage guarantee + submodular refinement
                # Optimizes for high SP recall with entity coverage
                token_budget = 100 + k * 15  # More generous budget for recall
                selected = run_rgss_method(documents, iri, question, token_budget, config, enhanced=False)
            elif method == 'rgss_enhanced':
                # RGSS-Enhanced: Query-type aware with bridge entity detection
                # Best for multi-hop questions requiring high SP recall
                token_budget = 100 + k * 15  # More generous budget for recall
                selected = run_rgss_method(documents, iri, question, token_budget, config, enhanced=True)
            elif method == 'rds':
                # RDS: Relevance-Diversity Selection
                # Balances relevance and diversity instead of entity coverage
                selected = run_rds_method(documents, iri, question, k, config, enhanced=False)
            elif method == 'rds_enhanced':
                # RDS-Enhanced: Query-type aware with complementarity scoring
                selected = run_rds_method(documents, iri, question, k, config, enhanced=True)
            elif method == 'bads':
                # BADS: Bridge-Aware Document Selection
                # Exploits bridge entities connecting Gold SFs
                # Multi-hop reasoning chain detection via entity-document graph
                selected = run_bads_method(documents, iri, question, k, config, enhanced=False)
            elif method == 'bads_enhanced':
                # BADS-Enhanced: Query-type aware bridge detection
                # Best for multi-hop questions where docs form reasoning chains
                selected = run_bads_method(documents, iri, question, k, config, enhanced=True)
            elif method == 'icas':
                # ICAS: IRI Coverage-based Adaptive Selection
                # Key: Select only necessary docs based on IRI coverage
                if HAS_ICAS:
                    selected = run_icas(documents, iri, k, config, question)
                else:
                    logger.warning("ICAS not available, falling back to top_k")
                    selected = run_top_k(documents, k)
            elif method == 'rf_icas':
                # RF-ICAS: Relevance-First ICAS
                # Key: Relevance로 정렬 후 coverage 기반 adaptive selection
                if HAS_ICAS:
                    selected = run_rf_icas(documents, iri, k, config, question)
                else:
                    logger.warning("RF-ICAS not available, falling back to top_k")
                    selected = run_top_k(documents, k)
            elif method == 'simple_icas':
                # Simple ICAS: 데이터셋 특화 튜닝 없음, 일반화 우선
                if HAS_ICAS:
                    selected = run_simple_icas(documents, iri, k, config, question)
                else:
                    logger.warning("Simple-ICAS not available, falling back to top_k")
                    selected = run_top_k(documents, k)
            elif method == 'adaptive':
                # Adaptive: 쿼리 특성에 따라 최적 알고리즘 자동 선택
                try:
                    from src.adaptive_selector import run_adaptive_selection
                    selected, adaptive_stats = run_adaptive_selection(
                        documents, iri, question, k, config,
                        dataset_hint=data_path
                    )
                    logger.info(f"Adaptive selected: {adaptive_stats.get('algorithm', 'unknown')}")
                except ImportError:
                    logger.warning("Adaptive selector not available, falling back to top_k_rerank")
                    selected = run_top_k_rerank(documents, iri, question, k, config)
            else:
                logger.warning(f"Unknown method: {method}")
                continue

            selection_time = time.time() - start_time

            # Get selected titles
            selected_titles = [d.metadata.get('title', '') for d in selected]

            # Compute SP metrics
            sp_em, sp_recall, sp_precision, sp_f1 = compute_sp_metrics(selected_titles, gold_sp_titles)

            # Generate answer
            generated_answer = ""
            if answer_generator and selected:
                try:
                    answer_result = answer_generator.generate_answer(
                        question=question,
                        documents=selected,
                        question_type=q_type
                    )
                    generated_answer = answer_result.answer
                except Exception as e:
                    logger.warning(f"Answer generation failed: {e}")
                    generated_answer = _fallback_answer(question, selected)
            else:
                generated_answer = _fallback_answer(question, selected)

            # Compute answer metrics
            em = compute_em(generated_answer, gold_answer)
            f1, precision, recall = compute_f1(generated_answer, gold_answer)

            # Token count
            total_tokens = sum(len(d.content) // 4 for d in selected)

            elapsed = time.time() - start_time

            result = ExperimentResult(
                method=method,
                query_id=q_id,
                question=question,
                question_type=q_type,
                gold_answer=gold_answer,
                gold_sp_titles=gold_sp_titles,
                generated_answer=generated_answer,
                selected_titles=selected_titles,
                em=em,
                f1=f1,
                precision=precision,
                recall=recall,
                sp_em=sp_em,
                sp_recall=sp_recall,
                sp_precision=sp_precision,
                sp_f1=sp_f1,
                num_docs_selected=len(selected),
                total_tokens=total_tokens,
                time_seconds=elapsed
            )
            results.append(result)

            logger.info(f"  [{method}] EM={em:.0%} F1={f1:.2%} SP_Recall={sp_recall:.0%} "
                       f"Tokens={total_tokens}")

    return results


def _simple_iri(question: str, q_type: str) -> IRI:
    """Simple IRI extraction without LLM"""
    words = question.split()
    stopwords = {'what', 'who', 'which', 'where', 'when', 'how', 'is', 'are',
                'was', 'were', 'the', 'a', 'an', 'of', 'and', 'or', 'in', 'to',
                'for', 'on', 'with', 'at', 'by', 'from', 'same', 'both', 'did',
                'individual', 'person', 'according'}

    # Extract capitalized words (potential entities)
    entities = []
    for word in words:
        clean = re.sub(r'[^\w]', '', word)
        if clean and clean[0].isupper() and clean.lower() not in stopwords:
            entities.append(clean)

    if not entities:
        entities = [w for w in words if w.lower() not in stopwords and len(w) > 3][:5]

    # Map MultiHop-RAG query types
    ops = ['extract']
    if 'comparison' in q_type:
        ops = ['compare']
    elif 'temporal' in q_type:
        ops = ['temporal', 'extract']

    return IRI(
        entities=entities[:5],
        attributes=['fact'],
        operations=ops,
        required_modalities=['text'],
        constraints={'query_type': q_type}
    )


def _fallback_answer(question: str, documents: List[Document]) -> str:
    """Fallback answer extraction without API"""
    if not documents:
        return ""

    question_words = set(simple_tokenize(question))

    best_sent = ""
    best_score = 0

    for doc in documents:
        sentences = doc.content.split('.')
        for sent in sentences:
            sent_words = set(simple_tokenize(sent))
            score = len(question_words & sent_words)
            if score > best_score:
                best_score = score
                best_sent = sent.strip()

    return best_sent[:200] if best_sent else documents[0].content[:100]


# ============================================================
# Analysis
# ============================================================

def analyze_results(results: List[ExperimentResult]) -> Dict[str, Dict[str, float]]:
    """Analyze results by method"""
    from collections import defaultdict
    import numpy as np

    method_results = defaultdict(list)
    for r in results:
        method_results[r.method].append(r)

    summary = {}

    for method, res_list in method_results.items():
        summary[method] = {
            'avg_em': np.mean([r.em for r in res_list]),
            'avg_f1': np.mean([r.f1 for r in res_list]),
            'avg_sp_recall': np.mean([r.sp_recall for r in res_list]),
            'avg_sp_f1': np.mean([r.sp_f1 for r in res_list]),
            'avg_tokens': np.mean([r.total_tokens for r in res_list]),
            'avg_time': np.mean([r.time_seconds for r in res_list]),
            'num_samples': len(res_list)
        }

    return summary


def analyze_by_type(results: List[ExperimentResult]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Analyze results by question type"""
    from collections import defaultdict
    import numpy as np

    type_method_results = defaultdict(lambda: defaultdict(list))

    for r in results:
        type_method_results[r.question_type][r.method].append(r)

    summary = {}
    for q_type, method_dict in type_method_results.items():
        summary[q_type] = {}
        for method, res_list in method_dict.items():
            summary[q_type][method] = {
                'avg_em': np.mean([r.em for r in res_list]),
                'avg_f1': np.mean([r.f1 for r in res_list]),
                'avg_sp_recall': np.mean([r.sp_recall for r in res_list]),
                'count': len(res_list)
            }

    return summary


def print_summary(summary: Dict[str, Dict[str, float]]):
    """Print formatted summary"""

    print("\n" + "=" * 80)
    print("MULTIHOP-RAG EXPERIMENT RESULTS")
    print("=" * 80)

    # Header
    print(f"\n{'Method':<12} {'EM':<8} {'F1':<8} {'SP_Recall':<10} {'SP_F1':<8} {'Tokens':<8} {'Time':<8}")
    print("-" * 70)

    for method, stats in summary.items():
        print(f"{method:<12} "
              f"{stats['avg_em']:.1%}    "
              f"{stats['avg_f1']:.1%}    "
              f"{stats['avg_sp_recall']:.1%}      "
              f"{stats['avg_sp_f1']:.1%}    "
              f"{stats['avg_tokens']:.0f}     "
              f"{stats['avg_time']:.3f}s")

    # Comparison
    print("\n" + "-" * 70)
    if 'top_k' in summary:
        baseline = summary['top_k']
        print("vs Top-k baseline:")
        for method in summary:
            if method != 'top_k':
                em_diff = summary[method]['avg_em'] - baseline['avg_em']
                f1_diff = summary[method]['avg_f1'] - baseline['avg_f1']
                sp_diff = summary[method]['avg_sp_recall'] - baseline['avg_sp_recall']
                token_pct = (summary[method]['avg_tokens'] - baseline['avg_tokens']) / baseline['avg_tokens'] * 100 if baseline['avg_tokens'] > 0 else 0

                print(f"  {method}: EM {em_diff:+.1%}, F1 {f1_diff:+.1%}, "
                      f"SP_Recall {sp_diff:+.1%}, Tokens {token_pct:+.1f}%")


def print_by_type_summary(type_summary: Dict):
    """Print summary by question type"""
    print("\n" + "=" * 80)
    print("RESULTS BY QUESTION TYPE")
    print("=" * 80)

    for q_type, methods in type_summary.items():
        print(f"\n{q_type}:")
        for method, stats in methods.items():
            print(f"  {method}: EM={stats['avg_em']:.1%}, F1={stats['avg_f1']:.1%}, "
                  f"SP_Recall={stats['avg_sp_recall']:.1%} (n={stats['count']})")


def main():
    parser = argparse.ArgumentParser(description='MultiHop-RAG Experiment')
    parser.add_argument('--samples', type=int, default=10, help='Number of samples')
    parser.add_argument('--k', type=int, default=5, help='Documents to select')
    parser.add_argument('--methods', nargs='+', default=['top_k', 'fl_greedy'],
                       help='Methods: top_k, top_k_rerank, fl_greedy, sler, rcs, tbsc, tbsc_doc, tbsc_hybrid')
    parser.add_argument('--no-answer', action='store_true', help='Skip answer generation')
    parser.add_argument('--model', type=str, default='gpt-4o-mini', help='API model')
    parser.add_argument('--use-encoder', action='store_true', help='Use sentence-transformers encoder')
    parser.add_argument('--use-gpt-iri', action='store_true', help='Use GPT-5 Nano for IRI extraction')
    parser.add_argument('--data', type=str, default='datasets/multihop_rag/multihop_rag_hotpot_format.json')
    parser.add_argument('--output', type=str, default='results/multihop_rag_results.json')

    args = parser.parse_args()

    # Run experiment
    results = run_experiment(
        num_samples=args.samples,
        k=args.k,
        methods=args.methods,
        use_answer_generation=not args.no_answer,
        api_model=args.model,
        use_encoder=args.use_encoder,
        use_gpt_iri=args.use_gpt_iri,
        data_path=args.data
    )

    # Analyze
    summary = analyze_results(results)
    print_summary(summary)

    type_summary = analyze_by_type(results)
    print_by_type_summary(type_summary)

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        'config': {
            'dataset': 'MultiHop-RAG',
            'num_samples': args.samples,
            'k': args.k,
            'methods': args.methods,
            'model': args.model
        },
        'summary': summary,
        'by_type': type_summary,
        'results': [asdict(r) for r in results]
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
