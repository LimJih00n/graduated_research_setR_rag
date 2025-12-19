#!/usr/bin/env python3
"""
ASQA 완전체 실험 스크립트
IRI 추출 + UnifiedOptimizer + GPT 답변 생성 통합
Based on experiment_setr_comparison.py structure
"""

import os
import json
import time
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict, field
from tqdm import tqdm
import argparse

# Load environment
try:
    from dotenv import load_dotenv
    load_dotenv()
except:
    pass

# Logging
try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)

# Core imports
from src.data_structures import Document, IRI, ModalityType
from src.iri_query_builder import IRIQueryBuilder
from src.config import RetrieverConfig, OptimizationConfig, IRIConfig
from src.unified_optimizer import UnifiedOptimizer
from src.iri_extractor_2025 import IRI2025Extractor
from src.answer_generator_gpt import GPTAnswerGenerator

# For search
from sentence_transformers import SentenceTransformer
import faiss
from rank_bm25 import BM25Okapi
import torch
from collections import defaultdict


@dataclass
class ASQAExperimentResult:
    """ASQA 실험 결과 - 완전체"""
    method: str  # "top-k" or "setr"
    query_id: str
    query_text: str

    # IRI 정보
    iri_entities: List[str]
    iri_operations: List[str]
    iri_attributes: List[str]

    # 검색 결과
    k: int
    num_docs_selected: int
    selected_doc_ids: List[str]

    # Multi-aspect 평가
    aspect_coverage: float
    information_diversity: float
    redundancy: float

    # Answer Quality (with GPT)
    gold_answer: str
    generated_answer: str
    answer_f1: float
    answer_em: float
    answer_rouge_l: float

    # Retrieval Quality
    avg_relevance: float
    retrieval_precision: float
    retrieval_recall: float

    # Efficiency
    total_tokens: int
    processing_time_ms: float

    # Detailed metrics
    detailed_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class CompleteASQAExperiment:
    """완전체 ASQA SETR 실험"""

    def __init__(self):
        """초기화 - experiment_setr_comparison.py 구조 따름"""
        logger.info("=" * 80)
        logger.info("COMPLETE ASQA SETR EXPERIMENT")
        logger.info("With IRI Extraction + UnifiedOptimizer + GPT Generation")
        logger.info("=" * 80)

        # 1. 설정 로드
        self.retriever_config = RetrieverConfig()
        self.optimizer_config = OptimizationConfig()

        # 2. IRI Extractor 초기화
        try:
            iri_config = IRIConfig()
            self.iri_extractor = IRI2025Extractor(iri_config)
            self.use_real_iri = True
            logger.info("IRI2025Extractor loaded successfully")
        except Exception as e:
            logger.warning(f"IRI2025Extractor failed: {e}")
            self.iri_extractor = None
            self.use_real_iri = False
            self.iri_builder = IRIQueryBuilder()  # Fallback

        # 3. UnifiedOptimizer 초기화
        try:
            self.optimizer = UnifiedOptimizer(self.optimizer_config)
            logger.info("UnifiedOptimizer loaded successfully")
        except Exception as e:
            logger.warning(f"UnifiedOptimizer failed: {e}")
            self.optimizer = None

        # 4. GPT Answer Generator 초기화
        try:
            self.answer_generator = GPTAnswerGenerator(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                use_together=True
            )
            logger.info("✅ Llama-3.1-8B-Instruct-Turbo answer generator initialized (Together AI)")
        except Exception as e:
            logger.warning(f"GPT Answer Generator failed: {e}")
            logger.warning("Will use extractive answer fallback")
            self.answer_generator = None

        # 5. 검색 시스템 초기화
        self._init_search_system()

        # 6. ASQA 데이터 로드
        self._load_asqa_data()

        # Results
        self.results = []

        # Config
        self.config = {
            'k_values': [3, 5, 10],
            'max_candidates': 100,
            'num_samples': 50,
            'alpha': 0.5  # hybrid search weight
        }

    def _init_search_system(self):
        """검색 시스템 초기화"""
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Device: {self.device}")

        # Embedding model
        self.embed_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.embed_model.to(self.device)

        # Load indices
        index_dir = Path("indices/setr_optimal")

        # FAISS
        faiss_path = index_dir / "wikipedia_faiss.index"
        if faiss_path.exists():
            self.faiss_index = faiss.read_index(str(faiss_path))
            logger.info(f"FAISS index loaded: {self.faiss_index.ntotal} vectors")
        else:
            logger.error("FAISS index not found")
            self.faiss_index = None

        # BM25
        bm25_path = index_dir / "bm25_index.pkl"
        if bm25_path.exists():
            with open(bm25_path, 'rb') as f:
                self.bm25 = pickle.load(f)
            logger.info("BM25 index loaded successfully")
        else:
            logger.error("BM25 index not found")
            self.bm25 = None

    def _load_asqa_data(self):
        """ASQA 데이터 로드"""
        data_dir = Path("datasets/setr_optimal")

        # Wikipedia passages
        wiki_path = data_dir / "wikipedia" / "passages.pkl"
        if wiki_path.exists():
            with open(wiki_path, 'rb') as f:
                self.wikipedia = pickle.load(f)
            logger.info(f"Loaded {len(self.wikipedia)} Wikipedia passages")
        else:
            self.wikipedia = []

        # ASQA queries
        self.asqa_data = {}
        asqa_dir = data_dir / "asqa"

        for split in ['train', 'dev']:
            split_file = asqa_dir / f"{split}.json"
            if split_file.exists():
                with open(split_file, 'r', encoding='utf-8') as f:
                    self.asqa_data[split] = json.load(f)
                logger.info(f"Loaded {len(self.asqa_data[split])} {split} ASQA queries")

    def extract_iri(self, query_text: str, query_data: Dict) -> IRI:
        """IRI 추출 - 실제 extractor 우선, fallback 지원"""
        if self.use_real_iri and self.iri_extractor:
            try:
                # History/context 있으면 전달
                history = query_data.get('context', [])
                extracted_iri = self.iri_extractor.extract_iri(query_text, history=history)

                if extracted_iri:
                    logger.debug(f"IRI extracted: {extracted_iri.entities[:3]}")
                    return extracted_iri
            except Exception as e:
                logger.debug(f"IRI extraction failed: {e}")

        # Fallback: 휴리스틱 기반
        return self._generate_iri_heuristic(query_text, query_data)

    def _generate_iri_heuristic(self, query_text: str, query_data: Dict) -> IRI:
        """휴리스틱 기반 IRI 생성 (fallback)"""
        entities = []
        attributes = []
        operations = []

        # ASQA는 ambiguous/multi-aspect 질문
        query_lower = query_text.lower()

        # Entity extraction
        if "who" in query_lower:
            entities.append("person")
        if "what" in query_lower:
            entities.append("concept")
        if "when" in query_lower:
            entities.append("time")
            attributes.append("temporal")
        if "where" in query_lower:
            entities.append("location")
            attributes.append("spatial")
        if "why" in query_lower:
            attributes.append("reasoning")
        if "how" in query_lower:
            attributes.append("process")

        # ASQA specific - multi-aspect
        if 'qa_pairs' in query_data:
            for qa in query_data['qa_pairs']:
                q = qa.get('question', '').lower()
                if 'episode' in q:
                    entities.append('episode')
                if 'season' in q:
                    entities.append('season')

        # Operations
        operations = ["retrieve", "aggregate", "explain"]

        # Default values
        if not entities:
            entities = ["general_topic"]
        if not attributes:
            attributes = ["multi_aspect"]

        return IRI(
            entities=entities,
            attributes=attributes,
            operations=operations,
            required_modalities=["text"]
        )

    def hybrid_search(self, query: str, k: int = 100) -> List[Document]:
        """Hybrid search (Dense + Sparse)"""
        # Dense search (FAISS)
        query_emb = self.embed_model.encode([query], convert_to_numpy=True).astype('float32')
        faiss.normalize_L2(query_emb)

        dense_scores, dense_indices = self.faiss_index.search(query_emb, k * 2)

        # Sparse search (BM25)
        query_tokens = query.lower().split()
        sparse_scores = self.bm25.get_scores(query_tokens)
        sparse_indices = np.argsort(sparse_scores)[-k*2:][::-1]

        # Combine scores
        score_dict = defaultdict(float)

        # Add dense scores
        for idx, score in zip(dense_indices[0], dense_scores[0]):
            score_dict[idx] += score * self.config['alpha']

        # Add normalized sparse scores
        max_sparse = max(sparse_scores) if max(sparse_scores) > 0 else 1.0
        for idx in sparse_indices:
            score_dict[idx] += (sparse_scores[idx] / max_sparse) * (1 - self.config['alpha'])

        # Sort and create Documents
        sorted_results = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)[:k]

        documents = []
        for idx, score in sorted_results:
            if idx < len(self.wikipedia):
                passage = self.wikipedia[idx]
                doc = Document(
                    doc_id=str(idx),
                    content=passage.get('text', ''),
                    modality=ModalityType.TEXT,
                    metadata={
                        'title': passage.get('title', ''),
                        'passage_idx': idx
                    },
                    relevance_score=score
                )
                documents.append(doc)

        return documents

    def top_k_selection(self, documents: List[Document], k: int) -> List[Document]:
        """Traditional Top-k selection"""
        return sorted(documents, key=lambda x: x.relevance_score, reverse=True)[:k]

    def setr_selection(self, documents: List[Document], iri: IRI, k: int) -> List[Document]:
        """SETR Set Selection using UnifiedOptimizer"""
        if self.optimizer:
            try:
                result = self.optimizer.optimize(
                    candidates=documents,
                    iri=iri,
                    k=k,
                    method='fl_greedy'
                )

                if hasattr(result, 'selected_documents') and result.selected_documents:
                    logger.debug(f"FL Greedy selected {len(result.selected_documents)} documents")
                    return result.selected_documents
            except Exception as e:
                import traceback
                logger.warning(f"Optimizer failed: {e}")
                logger.debug(f"Full traceback: {traceback.format_exc()}")

        # Fallback to simple greedy
        logger.info("Using fallback simple SETR selection")
        return self._simple_setr_selection(documents, iri, k)

    def _simple_setr_selection(self, documents: List[Document], iri: IRI, k: int) -> List[Document]:
        """Simple greedy set selection (fallback)"""
        selected = []
        remaining = documents.copy()

        while len(selected) < k and remaining:
            best_doc = None
            best_score = -float('inf')

            for doc in remaining:
                # Coverage score
                coverage = doc.relevance_score

                # Diversity bonus
                diversity = 1.0
                for sel_doc in selected:
                    # Text overlap penalty
                    doc_words = set(doc.content.lower().split()[:50])
                    sel_words = set(sel_doc.content.lower().split()[:50])

                    if doc_words and sel_words:
                        overlap = len(doc_words & sel_words) / len(doc_words | sel_words)
                        diversity *= (1 - overlap * 0.5)

                # IRI alignment bonus
                iri_bonus = 0
                content_lower = doc.content.lower()
                for entity in iri.entities:
                    if entity.lower() in content_lower:
                        iri_bonus += 0.1

                # Combined score
                total_score = coverage * 0.5 + diversity * 0.3 + iri_bonus * 0.2

                if total_score > best_score:
                    best_score = total_score
                    best_doc = doc

            if best_doc:
                selected.append(best_doc)
                remaining.remove(best_doc)

        return selected

    def generate_answer(self, query: str, documents: List[Document], gold_answer: str = "") -> str:
        """Generate answer using GPT"""
        if not documents:
            logger.warning("No documents provided for answer generation")
            return "No relevant information found."

        if self.answer_generator:
            try:
                # Prepare documents for GPT
                doc_texts = []
                for i, doc in enumerate(documents):  # Use all provided documents
                    text = doc.content[:800]  # Increased from 500 to 800 for better context
                    doc_texts.append(f"Document {i+1}: {text}")

                context = "\n\n".join(doc_texts)

                # Generate
                result = self.answer_generator.generate_answer(
                    question=query,
                    documents=documents  # Use all provided documents
                )

                if hasattr(result, 'answer'):
                    answer = result.answer
                    logger.debug(f"GPT generated answer (length={len(answer)}): {answer[:100]}")
                    return answer
                else:
                    answer = str(result)
                    logger.debug(f"GPT returned result (length={len(answer)}): {answer[:100]}")
                    return answer

            except Exception as e:
                logger.warning(f"GPT generation failed: {e}")
                logger.info("Falling back to extractive answer")

        # Fallback: extractive answer
        answer = self._extractive_answer(query, documents)
        logger.debug(f"Extractive answer (length={len(answer)}): {answer[:100]}")
        return answer

    def _extractive_answer(self, query: str, documents: List[Document]) -> str:
        """Simple extractive answer (fallback)"""
        relevant_sentences = []
        query_words = set(query.lower().split())

        for doc in documents[:3]:
            sentences = doc.content.split('.')
            for sent in sentences:
                sent_words = set(sent.lower().split())
                if len(query_words & sent_words) >= 2:
                    relevant_sentences.append(sent.strip())
                    if len(relevant_sentences) >= 3:
                        break

        if relevant_sentences:
            return '. '.join(relevant_sentences[:3]) + '.'
        else:
            return documents[0].content.split('.')[0] + '.'

    def evaluate_answer(self, generated: str, gold: str) -> Dict[str, float]:
        """Evaluate answer quality"""
        from difflib import SequenceMatcher

        # Normalize
        gen_norm = generated.lower().strip()
        gold_norm = gold.lower().strip()

        logger.debug(f"Evaluating answer:")
        logger.debug(f"  Generated: {gen_norm[:100]}")
        logger.debug(f"  Gold: {gold_norm[:100]}")

        # F1 score (word level)
        gen_words = set(gen_norm.split())
        gold_words = set(gold_norm.split())

        if not gen_words or not gold_words:
            logger.debug(f"  Empty words: gen={len(gen_words)}, gold={len(gold_words)}")
            f1 = 0.0
        else:
            overlap = len(gen_words & gold_words)
            precision = overlap / len(gen_words)
            recall = overlap / len(gold_words)
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            logger.debug(f"  F1: {f1:.3f} (P={precision:.3f}, R={recall:.3f}, overlap={overlap})")

        # Exact match
        em = 1.0 if gen_norm == gold_norm else 0.0

        # ROUGE-L (simplified)
        matcher = SequenceMatcher(None, gen_norm.split(), gold_norm.split())
        lcs_length = sum(block.size for block in matcher.get_matching_blocks())

        if lcs_length > 0:
            precision = lcs_length / len(gen_norm.split())
            recall = lcs_length / len(gold_norm.split())
            rouge_l = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        else:
            rouge_l = 0.0

        logger.debug(f"  ROUGE-L: {rouge_l:.3f}, EM: {em:.3f}")

        return {
            'f1': f1,
            'em': em,
            'rouge_l': rouge_l
        }

    def calculate_metrics(self, documents: List[Document], query_data: Dict) -> Dict[str, float]:
        """Calculate various metrics"""
        # Aspect coverage - improved matching
        aspect_coverage = 0.0
        if 'qa_pairs' in query_data:
            all_text = ' '.join([doc.content.lower() for doc in documents])
            covered = 0
            total_aspects = 0

            for qa in query_data['qa_pairs']:
                total_aspects += 1
                # Check if any part of the question's answer is covered
                question_keywords = qa.get('question', '').lower().split()

                # Check short answers
                if 'short_answers' in qa:
                    for ans in qa['short_answers']:
                        # More flexible matching - check if key parts are present
                        ans_lower = ans.lower()
                        # Split answer into words for partial matching
                        ans_words = ans_lower.split()
                        # If at least 50% of answer words are in text, consider it covered
                        if ans_words:
                            matched_words = sum(1 for word in ans_words if word in all_text)
                            if matched_words >= len(ans_words) * 0.5:
                                covered += 1
                                break
                        elif ans_lower in all_text:
                            covered += 1
                            break
                else:
                    # If no short answers, check if question topic is discussed
                    key_terms = [w for w in question_keywords if len(w) > 4]  # Skip short words
                    if key_terms:
                        if any(term in all_text for term in key_terms):
                            covered += 0.5  # Partial credit for topic coverage

            aspect_coverage = covered / total_aspects if total_aspects > 0 else 0.0

        # Diversity
        if len(documents) <= 1:
            diversity = 0.0
        else:
            texts = [doc.content[:512] for doc in documents]
            embeddings = self.embed_model.encode(texts, convert_to_numpy=True)

            similarities = []
            for i in range(len(embeddings)):
                for j in range(i+1, len(embeddings)):
                    sim = np.dot(embeddings[i], embeddings[j]) / (
                        np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])
                    )
                    similarities.append(sim)

            diversity = 1 - np.mean(similarities) if similarities else 0

        # Redundancy
        all_sentences = []
        for doc in documents:
            sentences = doc.content.split('.')
            all_sentences.extend([s.strip() for s in sentences if s.strip()])

        unique_sentences = set(all_sentences)
        redundancy = 1 - (len(unique_sentences) / len(all_sentences)) if all_sentences else 0

        # Relevance
        avg_relevance = np.mean([doc.relevance_score for doc in documents]) if documents else 0

        # Precision/Recall (simplified)
        threshold = 0.5
        relevant_docs = [doc for doc in documents if doc.relevance_score > threshold]
        precision = len(relevant_docs) / len(documents) if documents else 0
        recall = min(len(relevant_docs) / 20, 1.0)  # Assume 20 relevant docs exist

        return {
            'aspect_coverage': aspect_coverage,
            'diversity': diversity,
            'redundancy': redundancy,
            'avg_relevance': avg_relevance,
            'precision': precision,
            'recall': recall
        }

    def run_single_comparison(self, query_data: Dict, k: int) -> Tuple[ASQAExperimentResult, ASQAExperimentResult]:
        """Run single query comparison"""
        query_text = query_data.get('ambiguous_question', '')
        query_id = query_data.get('sample_id', 'unknown')
        gold_answer = query_data.get('long_answer', '')

        # 1. IRI Extraction
        iri = self.extract_iri(query_text, query_data)

        # 2. Document Retrieval
        start_time = time.time()
        candidates = self.hybrid_search(query_text, self.config['max_candidates'])
        search_time = time.time() - start_time

        # 3. Top-k Selection
        topk_docs = self.top_k_selection(candidates, k)
        topk_answer = self.generate_answer(query_text, topk_docs, gold_answer)
        topk_metrics = self.calculate_metrics(topk_docs, query_data)
        topk_answer_metrics = self.evaluate_answer(topk_answer, gold_answer)

        topk_result = ASQAExperimentResult(
            method="top-k",
            query_id=query_id,
            query_text=query_text[:100],
            iri_entities=iri.entities,
            iri_operations=iri.operations,
            iri_attributes=iri.attributes,
            k=k,
            num_docs_selected=len(topk_docs),
            selected_doc_ids=[doc.doc_id for doc in topk_docs],
            aspect_coverage=topk_metrics['aspect_coverage'],
            information_diversity=topk_metrics['diversity'],
            redundancy=topk_metrics['redundancy'],
            gold_answer=gold_answer[:200],
            generated_answer=topk_answer[:200],
            answer_f1=topk_answer_metrics['f1'],
            answer_em=topk_answer_metrics['em'],
            answer_rouge_l=topk_answer_metrics['rouge_l'],
            avg_relevance=topk_metrics['avg_relevance'],
            retrieval_precision=topk_metrics['precision'],
            retrieval_recall=topk_metrics['recall'],
            total_tokens=sum(len(doc.content.split()) for doc in topk_docs),
            processing_time_ms=search_time * 1000
        )

        # 4. SETR Selection
        setr_docs = self.setr_selection(candidates, iri, k)
        setr_answer = self.generate_answer(query_text, setr_docs, gold_answer)
        setr_metrics = self.calculate_metrics(setr_docs, query_data)
        setr_answer_metrics = self.evaluate_answer(setr_answer, gold_answer)

        setr_result = ASQAExperimentResult(
            method="setr",
            query_id=query_id,
            query_text=query_text[:100],
            iri_entities=iri.entities,
            iri_operations=iri.operations,
            iri_attributes=iri.attributes,
            k=k,
            num_docs_selected=len(setr_docs),
            selected_doc_ids=[doc.doc_id for doc in setr_docs],
            aspect_coverage=setr_metrics['aspect_coverage'],
            information_diversity=setr_metrics['diversity'],
            redundancy=setr_metrics['redundancy'],
            gold_answer=gold_answer[:200],
            generated_answer=setr_answer[:200],
            answer_f1=setr_answer_metrics['f1'],
            answer_em=setr_answer_metrics['em'],
            answer_rouge_l=setr_answer_metrics['rouge_l'],
            avg_relevance=setr_metrics['avg_relevance'],
            retrieval_precision=setr_metrics['precision'],
            retrieval_recall=setr_metrics['recall'],
            total_tokens=sum(len(doc.content.split()) for doc in setr_docs),
            processing_time_ms=(search_time + 0.1) * 1000
        )

        return topk_result, setr_result

    def run_experiment(self, num_samples: int = None, k_values: List[int] = None):
        """Run full experiment"""
        if num_samples:
            self.config['num_samples'] = num_samples
        if k_values:
            self.config['k_values'] = k_values

        logger.info(f"Starting experiment: {self.config['num_samples']} samples, k={self.config['k_values']}")

        # Get test queries
        test_queries = self.asqa_data.get('train', [])[:self.config['num_samples']]

        for k in self.config['k_values']:
            logger.info(f"\nTesting with k={k}")

            for query_data in tqdm(test_queries, desc=f"k={k}"):
                try:
                    topk_result, setr_result = self.run_single_comparison(query_data, k)
                    self.results.extend([topk_result, setr_result])
                except Exception as e:
                    logger.error(f"Query failed: {e}")
                    continue

        self.print_summary()
        self.save_results()

    def print_summary(self):
        """Print experiment summary"""
        print("\n" + "=" * 80)
        print("EXPERIMENT SUMMARY")
        print("=" * 80)

        topk_results = [r for r in self.results if r.method == "top-k"]
        setr_results = [r for r in self.results if r.method == "setr"]

        # Overall metrics
        metrics = {
            'Aspect Coverage': ('aspect_coverage', False),
            'Diversity': ('information_diversity', False),
            'Redundancy': ('redundancy', True),  # Lower is better
            'Answer F1': ('answer_f1', False),
            'Answer ROUGE-L': ('answer_rouge_l', False),
            'Avg Relevance': ('avg_relevance', False),
            'Total Tokens': ('total_tokens', True)  # Lower is better
        }

        print(f"\n{'Metric':<20} {'Top-k':>15} {'SETR':>15} {'Improvement':>15}")
        print("-" * 65)

        for name, (attr, lower_better) in metrics.items():
            topk_val = np.mean([getattr(r, attr) for r in topk_results])
            setr_val = np.mean([getattr(r, attr) for r in setr_results])

            if lower_better:
                improvement = (topk_val - setr_val) / topk_val * 100 if topk_val > 0 else 0
            else:
                improvement = (setr_val - topk_val) / topk_val * 100 if topk_val > 0 else 0

            print(f"{name:<20} {topk_val:>15.3f} {setr_val:>15.3f} {improvement:>14.1f}%")

        print("\n" + "=" * 80)

    def save_results(self):
        """Save experiment results"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        # Create results directory
        Path("results").mkdir(exist_ok=True)

        # Save raw results
        results_file = f"results/asqa_complete_{timestamp}.pkl"
        with open(results_file, 'wb') as f:
            pickle.dump(self.results, f)

        # Save JSON summary
        summary = {
            'timestamp': timestamp,
            'config': self.config,
            'num_queries': len(set(r.query_id for r in self.results)),
            'metrics': {
                'top-k': {
                    'answer_f1': float(np.mean([r.answer_f1 for r in self.results if r.method == "top-k"])),
                    'aspect_coverage': float(np.mean([r.aspect_coverage for r in self.results if r.method == "top-k"])),
                    'diversity': float(np.mean([r.information_diversity for r in self.results if r.method == "top-k"]))
                },
                'setr': {
                    'answer_f1': float(np.mean([r.answer_f1 for r in self.results if r.method == "setr"])),
                    'aspect_coverage': float(np.mean([r.aspect_coverage for r in self.results if r.method == "setr"])),
                    'diversity': float(np.mean([r.information_diversity for r in self.results if r.method == "setr"]))
                }
            }
        }

        summary_file = f"results/asqa_complete_summary_{timestamp}.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Results saved: {results_file}")
        logger.info(f"Summary saved: {summary_file}")


def main():
    parser = argparse.ArgumentParser(description='Complete ASQA SETR Experiment')
    parser.add_argument('--num-samples', type=int, default=10,
                       help='Number of queries to test')
    parser.add_argument('--k-values', type=int, nargs='+', default=[3, 5, 10],
                       help='K values for document selection')

    args = parser.parse_args()

    experiment = CompleteASQAExperiment()
    experiment.run_experiment(
        num_samples=args.num_samples,
        k_values=args.k_values
    )


if __name__ == "__main__":
    main()