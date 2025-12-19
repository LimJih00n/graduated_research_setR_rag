#!/usr/bin/env python3
"""
HotpotQA 실제 검색 실험 스크립트
66,581개 문서에서 실제 검색하여 Set Selection 효과 검증
Based on experiment_musique_real_search.py structure
"""

import os
import sys
import json
import time
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict, field
from tqdm import tqdm
import argparse
from collections import defaultdict

# Add src_package to path
sys.path.insert(0, str(Path(__file__).parent / "src_package"))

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
import nltk
from nltk.tokenize import word_tokenize
import string


@dataclass
class HotpotQASearchResult:
    """HotpotQA 실제 검색 실험 결과"""
    method: str  # "pure-top-k", "top-k" (IRI-enhanced), or "set-selection"
    query_id: str
    query_text: str
    answer: str
    question_type: str  # "bridge", "comparison"

    # IRI 정보
    iri_entities: List[str]
    iri_operations: List[str]
    iri_attributes: List[str]

    # 검색 결과
    k: int  # Target k (실험 파라미터)
    initial_retrieval_k: int  # 초기 검색에서 가져온 문서 수 (candidates)
    final_k: int  # 최종 선택된 문서 수 (실제 선택)
    num_docs_selected: int
    selected_doc_ids: List[str]
    selected_doc_titles: List[str]

    # Gold standard
    gold_doc_ids: List[str]  # 정답 문서 ID
    gold_doc_titles: List[str]  # 정답 문서 제목

    # Supporting Fact 평가 (HotpotQA 공식)
    sp_em: float  # Supporting Fact Exact Match
    sp_recall: float  # Supporting Fact Recall
    sp_prec: float  # Supporting Fact Precision
    sp_f1: float  # Supporting Fact F1

    # 검색 품질
    aspect_coverage: float
    information_diversity: float
    redundancy: float
    avg_relevance_score: float

    # Answer Quality (HotpotQA 공식)
    gold_answer: str
    generated_answer: str
    em: float  # Answer Exact Match
    f1: float  # Answer F1
    prec: float  # Answer Precision
    recall: float  # Answer Recall

    # Joint Metrics (HotpotQA 공식)
    joint_em: float  # em * sp_em
    joint_f1: float  # Joint F1
    joint_prec: float  # prec * sp_prec
    joint_recall: float  # recall * sp_recall

    # Efficiency
    total_tokens: int
    search_time_ms: float
    optimization_time_ms: float
    total_time_ms: float

    # Detailed metrics
    detailed_metrics: Dict[str, Any] = field(default_factory=dict)

    # NEW: Diagnostic info for analysis
    selection_diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class HotpotQARealSearchExperiment:
    """HotpotQA 실제 검색 실험"""

    def __init__(self, use_gpu: bool = True, mode: str = 'fixed', rl_model_path: str = None):
        """
        초기화

        Args:
            use_gpu: GPU 사용 여부
            mode: 'fixed' (고정 파라미터) or 'rl' (학습된 정책)
            rl_model_path: RL 모델 경로 (mode='rl'일 때 필요)
        """
        logger.info("=" * 80)
        logger.info("   HotpotQA Real Search Experiment")
        logger.info("   66,581 문서에서 실제 검색")
        logger.info(f"   Mode: {mode.upper()}")
        if mode == 'rl':
            logger.info(f"   RL Model: {rl_model_path}")
        logger.info("=" * 80)

        self.mode = mode
        self.rl_model_path = rl_model_path

        # 디렉토리 설정 (Google Drive 기준)
        # ✅ FL_Greedy_Experiment 경로 사용 (00_bge_large_experiment.ipynb와 동일)
        base_dir = Path("/content/drive/MyDrive/FL_Greedy_Experiment")
        self.indices_dir = base_dir / "indices" / "hotpotqa"
        self.datasets_dir = base_dir / "data" / "hotpotqa"
        self.results_dir = base_dir / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # 체크포인트 디렉토리
        self.checkpoint_dir = self.results_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # GPU 설정
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        logger.info(f"🖥️ Device: {self.device}")

        # Config
        self.config = {
            'k_values': [5, 10],  # Top-k values to test
            'max_candidates': 100,
            'alpha': 0.5,  # Hybrid search weight
            'num_samples': 50  # Default number of samples
        }

        # 모델 초기화
        self._initialize_models()

        # 인덱스 로드
        self._load_indices()

        # 데이터셋 로드
        self._load_dataset()

    def _initialize_models(self):
        """모델 초기화"""
        logger.info("🤖 모델 초기화 중...")

        # IRI Extractor
        iri_config = IRIConfig()
        iri_config.use_llm = True  # LLM 활성화 for multi-hop question decomposition
        self.iri_extractor = IRI2025Extractor(iri_config)
        logger.info("✅ IRI Extractor with LLM enabled (for multi-hop decomposition)")

        # Sentence encoder (BGE-Large for paper-level performance)
        self.encoder = SentenceTransformer('BAAI/bge-large-en-v1.5')
        self.encoder.to(self.device)
        logger.info("✅ Using BGE-large-en-v1.5 encoder (matches paper setup)")

        # Optimizer
        opt_config = OptimizationConfig()
        # Multi-hop에 맞게 가중치 조정
        opt_config.objective_weights = {
            'coverage': 0.4,   # IRI coverage 중요
            'redundancy': 0.2,  # 중복 최소화
            'history': 0.1,
            'modality': 0.05,   # Text only
            'cost': 0.25       # Token 효율성
        }
        opt_config.final_select_k = 5  # 기본값
        opt_config.encoder = self.encoder  # RL mode를 위해 encoder 추가
        self.optimizer = UnifiedOptimizer(
            opt_config,
            mode=self.mode,
            rl_model_path=self.rl_model_path
        )

        # Answer generator (선택적)
        self.use_answer_generation = True  # 답변 생성 활성화
        if self.use_answer_generation:
            self.answer_generator = GPTAnswerGenerator(
                model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                use_together=True
            )
            logger.info("✅ Llama-3.1-8B-Instruct-Turbo answer generator initialized (Together AI)")

        logger.info("✅ 모델 초기화 완료")

    def _load_indices(self):
        """검색 인덱스 로드"""
        logger.info("📚 인덱스 로드 중...")

        # BM25 인덱스
        bm25_path = self.indices_dir / "bm25_index.pkl"
        if not bm25_path.exists():
            raise FileNotFoundError(f"BM25 인덱스 없음: {bm25_path}")

        with open(bm25_path, 'rb') as f:
            bm25_data = pickle.load(f)
            self.bm25 = bm25_data['bm25']
            self.tokenized_docs = bm25_data['tokenized_docs']
            self.doc_ids = bm25_data['doc_ids']
            self.doc_id_to_idx = bm25_data['doc_id_to_idx']

        logger.info(f"✅ BM25 인덱스 로드: {len(self.tokenized_docs):,} 문서")

        # FAISS 인덱스 (BGE-Large)
        faiss_path = self.indices_dir / "faiss_index_bge.bin"
        if not faiss_path.exists():
            raise FileNotFoundError(
                f"FAISS 인덱스 없음: {faiss_path}\n"
                f"먼저 실행하세요: python scripts/build_bge_embeddings.py"
            )

        self.faiss_index = faiss.read_index(str(faiss_path))

        # IVF 인덱스인 경우 nprobe 설정
        if hasattr(self.faiss_index, 'nprobe'):
            self.faiss_index.nprobe = 10  # 검색 정확도 향상

        logger.info(f"✅ FAISS 인덱스 로드 (BGE): {self.faiss_index.ntotal:,} 벡터")

        # 메타데이터 (BGE)
        metadata_path = self.indices_dir / "corpus_bge.pkl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"메타데이터 없음: {metadata_path}")

        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.documents = metadata['documents']
            self.question_gold_docs = metadata['question_gold_docs']

        logger.info(f"✅ 메타데이터 로드: {len(self.documents):,} 문서")
        logger.info(f"   - 질문-문서 매핑: {len(self.question_gold_docs):,} 질문")

    def _load_dataset(self):
        """HotpotQA 데이터셋 로드"""
        logger.info("📊 데이터셋 로드 중...")

        # Dev set 로드 (JSON 형식)
        dev_path = self.datasets_dir / "dev_distractor.json"
        if not dev_path.exists():
            logger.warning(f"⚠️ Dev set 없음: {dev_path}")
            self.queries = []
            return

        with open(dev_path, 'r', encoding='utf-8') as f:
            self.queries = json.load(f)

        logger.info(f"✅ Dev set 로드: {len(self.queries):,} questions")

    def simple_tokenize(self, text):
        """간단한 토큰화"""
        text = text.lower()
        for p in string.punctuation:
            text = text.replace(p, ' ')
        tokens = text.split()
        return [t for t in tokens if t]

    def search_hybrid(self, query: str, k: int = 100) -> List[Document]:
        """하이브리드 검색 (BM25 + Dense)"""

        # 1. BM25 검색
        try:
            query_tokens = word_tokenize(query.lower())
            query_tokens = [t for t in query_tokens if t not in string.punctuation]
        except:
            query_tokens = self.simple_tokenize(query)

        bm25_scores = self.bm25.get_scores(query_tokens)

        # Top-k from BM25
        bm25_top_indices = np.argsort(bm25_scores)[-k:][::-1]

        # 2. Dense 검색 (FAISS)
        query_embedding = self.encoder.encode([query], normalize_embeddings=True)
        dense_scores, dense_indices = self.faiss_index.search(
            query_embedding.astype('float32'),
            k=k
        )

        # 3. Score fusion (Reciprocal Rank Fusion)
        combined_scores = defaultdict(float)

        # BM25 scores
        for rank, idx in enumerate(bm25_top_indices):
            combined_scores[idx] += 1.0 / (rank + 60)  # k=60 is common

        # Dense scores
        for rank, idx in enumerate(dense_indices[0]):
            combined_scores[idx] += 1.0 / (rank + 60)

        # 4. Top-k 선택
        sorted_indices = sorted(
            combined_scores.keys(),
            key=lambda x: combined_scores[x],
            reverse=True
        )[:k]

        # 5. Document 객체 생성
        results = []
        for idx in sorted_indices:
            doc_id = self.doc_ids[idx]
            doc_data = self.documents[doc_id]  # This is already a Document object

            # Generate content embedding for accurate similarity computation
            # Combine title and content for better semantic representation
            title = doc_data.metadata.get('title', '')
            content = doc_data.content
            # Use title + beginning of content (encoder will truncate to max tokens automatically)
            combined_text = f"{title}: {content}"

            content_embedding = self.encoder.encode(
                [combined_text],
                normalize_embeddings=True,
                show_progress_bar=False
            )[0]

            doc = Document(
                doc_id=doc_id,
                content=doc_data.content,
                modality=ModalityType.TEXT,
                metadata={
                    'title': doc_data.metadata.get('title', ''),
                    'source': doc_data.metadata.get('source', 'hotpotqa')
                },
                relevance_score=float(combined_scores[idx])
            )
            doc.embedding = content_embedding  # Set embedding for FL-Greedy
            results.append(doc)

        return results

    def multi_stage_retrieval(self, query_data: Dict, k: int = 100) -> List[Document]:
        """
        Multi-Stage Retrieval: 검색을 여러 단계로 수행하여 recall 향상

        Stage 1: Extracted entities 검색 (from IRI)
        Stage 2: Full question 검색
        Stage 3: Deduplicate and merge

        Args:
            query_data: 질문 데이터 (question 포함)
            k: 최종 반환할 문서 수

        Returns:
            Combined and deduplicated documents
        """
        query_text = query_data['question']
        doc_id_to_doc = {}  # Deduplication을 위한 맵

        logger.debug(f"Multi-stage retrieval for: {query_text[:50]}...")

        # Stage 1: IRI entities 검색
        logger.debug(f"  Stage 1: IRI entities")
        iri = self.extract_iri(query_text, query_data)

        # 주요 엔티티들로 검색 (상위 3개로 축소, 메모리/속도 절약)
        for entity in iri.entities[:3]:
            if len(entity) > 2:  # 짧은 엔티티는 제외
                try:
                    docs = self.search_hybrid(entity, k=15)  # 엔티티당 15개 (메모리 절약)
                    logger.debug(f"    Entity '{entity}': {len(docs)} docs")
                    for doc in docs:
                        if doc.doc_id not in doc_id_to_doc:
                            doc_id_to_doc[doc.doc_id] = doc
                except Exception as e:
                    logger.warning(f"Entity search failed for '{entity}': {e}")

        # Stage 2: Full question 검색
        logger.debug(f"  Stage 2: Full question")
        try:
            main_docs = self.search_hybrid(query_text, k=k)  # k개 (원래 방식)
            logger.debug(f"    Main query: {len(main_docs)} docs")
            for doc in main_docs:
                if doc.doc_id not in doc_id_to_doc:
                    doc_id_to_doc[doc.doc_id] = doc
        except Exception as e:
            logger.warning(f"Main search failed: {e}")

        # Stage 3: Combine and sort by relevance
        all_unique_docs = list(doc_id_to_doc.values())

        # Relevance score로 정렬 (높은 순)
        all_unique_docs.sort(key=lambda d: d.relevance_score, reverse=True)

        logger.info(f"  Multi-stage retrieval: {len(all_unique_docs)} unique docs (from multiple searches)")

        # Top-k 반환
        return all_unique_docs[:k]

    def extract_iri(self, query: str, question_data: Dict = None) -> IRI:
        """IRI 추출 with multi-hop awareness (HotpotQA version - no decomposition)"""
        try:
            # Extract IRI from query - pass question_data for type awareness
            iri = self.iri_extractor.extract_iri(query, question_data=question_data)

            # Add HotpotQA-specific question type info
            question_type = question_data.get('type', '') if question_data else ''

            if "comparison" in str(question_type).lower():
                if "comparison" not in iri.operations:
                    iri.operations.append("comparison")

            if "bridge" in str(question_type).lower():
                if "multi_hop" not in iri.attributes:
                    iri.attributes.append("multi_hop")

            # Store question_data in constraints for FL-Greedy to use
            if question_data:
                iri.constraints['question_data'] = question_data

            return iri

        except Exception as e:
            logger.warning(f"IRI 추출 실패, fallback 사용: {e}")
            # Fallback IRI - simple entity extraction
            entities = query.split()[:5]

            return IRI(
                entities=entities[:10],
                attributes=["multi_hop", "reasoning"],
                operations=["search", "combine"],
                required_modalities=["text"]
            )

    def normalize_answer(self, s: str) -> str:
        """답변 정규화 (SQuAD/HotpotQA/MuSiQue 표준)"""
        import re
        import string

        # 소문자 변환
        s = s.lower()

        # 관사 제거
        s = re.sub(r'\b(a|an|the)\b', ' ', s)

        # 구두점 제거
        s = ''.join(ch if ch not in string.punctuation else ' ' for ch in s)

        # 공백 정리
        s = ' '.join(s.split())

        return s

    def calculate_answer_metrics(self, prediction: str, gold: str) -> Dict[str, float]:
        """
        HotpotQA 공식 답변 메트릭 계산 (토큰 레벨)
        Returns: {'em', 'f1', 'prec', 'recall'}
        """
        pred_tokens = self.normalize_answer(prediction).split()
        gold_tokens = self.normalize_answer(gold).split()

        # EM (Exact Match)
        em = float(self.normalize_answer(prediction) == self.normalize_answer(gold))

        if not pred_tokens or not gold_tokens:
            return {'em': em, 'f1': 0.0, 'prec': 0.0, 'recall': 0.0}

        # 공통 토큰
        common = set(pred_tokens) & set(gold_tokens)

        if not common:
            return {'em': em, 'f1': 0.0, 'prec': 0.0, 'recall': 0.0}

        # Precision & Recall
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(gold_tokens)

        # F1
        f1 = 2 * precision * recall / (precision + recall)

        return {
            'em': em,
            'f1': f1,
            'prec': precision,
            'recall': recall
        }

    def calculate_answer_em_soft(self, prediction: str, gold: str) -> float:
        """
        Soft Exact Match: Gold이 prediction에 포함되어 있으면 1.0
        GPT가 문장 형식으로 답할 때를 대비한 부분 매칭
        """
        if not prediction or not gold:
            return 0.0

        pred_norm = self.normalize_answer(prediction)
        gold_norm = self.normalize_answer(gold)

        # Exact match (strict)
        if pred_norm == gold_norm:
            return 1.0

        # Gold이 prediction에 포함 (GPT가 "X attended Ovidius University" 같은 문장으로 답한 경우)
        if gold_norm in pred_norm:
            return 1.0

        # Prediction이 gold에 포함 (답이 더 짧은 경우)
        if pred_norm in gold_norm:
            return 1.0

        return 0.0

    def calculate_supporting_fact_metrics(self,
                                         selected_docs: List[Document],
                                         gold_doc_ids: List[str]) -> Dict[str, float]:
        """
        HotpotQA 공식 Supporting Fact 메트릭 계산
        Returns: {'sp_em', 'sp_f1', 'sp_prec', 'sp_recall'}
        """

        if not gold_doc_ids:
            return {
                'sp_em': 0.0,
                'sp_recall': 0.0,
                'sp_prec': 0.0,
                'sp_f1': 0.0,
                'num_correct': 0,
                'num_gold': 0,
                'num_selected': 0
            }

        # 선택된 문서 ID
        selected_ids = {doc.doc_id for doc in selected_docs}

        # Gold 문서 ID (set으로 변환)
        gold_ids = set(gold_doc_ids)

        # 교집합
        correct = selected_ids & gold_ids

        # False positives and negatives for EM
        false_positives = len(selected_ids - gold_ids)
        false_negatives = len(gold_ids - selected_ids)

        # SP EM: 완벽하게 일치해야 1.0 (HotpotQA 공식)
        sp_em = 1.0 if (false_positives + false_negatives == 0) else 0.0

        # Recall, Precision, F1
        sp_recall = len(correct) / len(gold_ids) if gold_ids else 0.0
        sp_prec = len(correct) / len(selected_ids) if selected_ids else 0.0
        sp_f1 = 2 * sp_prec * sp_recall / (sp_prec + sp_recall) if (sp_prec + sp_recall) > 0 else 0.0

        return {
            'sp_em': sp_em,
            'sp_recall': sp_recall,
            'sp_prec': sp_prec,
            'sp_f1': sp_f1,
            'num_correct': len(correct),
            'num_gold': len(gold_ids),
            'num_selected': len(selected_ids)
        }

    def run_single_comparison(self,
                            query_data: Dict,
                            k: int,
                            initial_k: int = 100,
                            use_pure_topk: bool = False,
                            method: str = 'fl_iri_based') -> Tuple[HotpotQASearchResult, HotpotQASearchResult, Optional[HotpotQASearchResult]]:
        """단일 쿼리 비교 (Top-k vs Set Selection, optionally Pure Top-k)

        Args:
            query_data: 질문 데이터 (HotpotQA 형식)
            k: 문서 선택 개수
            initial_k: 초기 검색할 문서 수
            use_pure_topk: True면 Pure Top-k도 포함 (3-way comparison)
            method: Set selection method (fl_improved, fl_recall_optimized, etc.)

        Returns:
            (topk_result, setr_result, pure_topk_result or None):
                - topk_result: IRI-enhanced Top-k
                - setr_result: Set Selection (SETR)
                - pure_topk_result: Pure Top-k (use_pure_topk=True일 때만)
        """

        query_id = query_data['_id']  # HotpotQA uses '_id'
        query_text = query_data['question']
        gold_answer = query_data.get('answer', '')
        question_type = query_data.get('type', 'unknown')  # HotpotQA uses 'type'

        logger.debug(f"Processing: {query_id}")

        # 1. IRI 추출 (한 번만) - with query_data for question type info
        iri = self.extract_iri(query_text, query_data)

        # 2a. Pure Top-k용 검색 (IRI 없이)
        pure_topk_result = None
        if use_pure_topk:
            pure_search_start = time.time()
            candidates_pure = self.search_hybrid(query_text, k=initial_k)  # NO IRI
            pure_search_time = (time.time() - pure_search_start) * 1000

            logger.debug(f"Pure retrieval: {len(candidates_pure)} candidates (no IRI)")

            # Pure Top-k: Selection
            pure_topk_start = time.time()
            pure_topk_docs = candidates_pure[:k]
            pure_topk_time = (time.time() - pure_topk_start) * 1000

            # Pure Top-k: Supporting fact metrics
            pure_topk_sf_metrics = self.calculate_supporting_fact_metrics(pure_topk_docs, self.question_gold_docs.get(query_id, []))

            # Pure Top-k: Answer generation
            pure_topk_answer = ""
            if self.use_answer_generation and pure_topk_docs:
                result = self.answer_generator.generate_answer(
                    question=query_text,
                    documents=pure_topk_docs[:k],  # Use actual k value
                    question_type=question_type
                )
                pure_topk_answer = result.answer if hasattr(result, 'answer') else str(result)

            # Pure Top-k: Diversity metrics
            if pure_topk_docs:
                unique_titles_pure = len(set(doc.metadata.get('title', '') for doc in pure_topk_docs))
                diversity_pure = unique_titles_pure / len(pure_topk_docs)
            else:
                unique_titles_pure = 0
                diversity_pure = 0

        # 2b. IRI-enhanced 검색 (Multi-Stage Retrieval)
        # 항상 100개 문서를 검색한 후, k개를 선택
        search_start = time.time()
        # Multi-stage retrieval for better recall (WITH IRI)
        candidates = self.multi_stage_retrieval(query_data, k=initial_k)
        search_time = (time.time() - search_start) * 1000

        logger.info(f"Retrieved {len(candidates)} candidates from {len(self.documents):,} documents (initial_k={initial_k})")

        # 3. Gold documents 확인 (HotpotQA: supporting_facts titles)
        gold_doc_ids = self.question_gold_docs.get(query_id, [])
        gold_doc_titles = []
        for doc_id in gold_doc_ids:
            if doc_id in self.documents:
                gold_doc_titles.append(self.documents[doc_id].metadata.get('title', doc_id))
            else:
                gold_doc_titles.append(doc_id)  # Use doc_id as title if not found

        # ========== Top-k Selection ==========
        topk_start = time.time()
        topk_docs = candidates[:k]
        topk_time = (time.time() - topk_start) * 1000

        # Top-k: Supporting fact metrics
        topk_sf_metrics = self.calculate_supporting_fact_metrics(topk_docs, gold_doc_ids)

        # Top-k: 답변 생성 (question_type 전달)
        topk_answer = ""
        if self.use_answer_generation and topk_docs:
            result = self.answer_generator.generate_answer(
                question=query_text,
                documents=topk_docs[:k],  # Use actual k value
                question_type=question_type  # 질문 타입 전달
            )
            topk_answer = result.answer if hasattr(result, 'answer') else str(result)

            # DEBUG: Log answer for first 10 queries
            if hasattr(self, '_answer_log_count'):
                self._answer_log_count += 1
            else:
                self._answer_log_count = 1

            if self._answer_log_count <= 10:
                logger.info(f"\n{'='*60}")
                logger.info(f"[ANSWER LOG #{self._answer_log_count}] Top-k")
                logger.info(f"Question: {query_text}")
                logger.info(f"Generated: {topk_answer}")
                logger.info(f"Gold: {gold_answer}")
                logger.info(f"Normalized Generated: {self.normalize_answer(topk_answer)}")
                logger.info(f"Normalized Gold: {self.normalize_answer(gold_answer)}")
                logger.info(f"EM (Strict): {float(self.normalize_answer(topk_answer) == self.normalize_answer(gold_answer))}")
                logger.info(f"EM (Soft): {self.calculate_answer_em_soft(topk_answer, gold_answer)}")
                logger.info(f"{'='*60}\n")

        # Top-k: Diversity metrics
        if topk_docs:
            unique_titles_topk = len(set(doc.metadata.get('title', '') for doc in topk_docs))
            diversity_topk = unique_titles_topk / len(topk_docs)
        else:
            unique_titles_topk = 0
            diversity_topk = 0

        # Top-k: Calculate coverage (for comparison with SETR)
        topk_coverage = 0.0
        if hasattr(self.optimizer, 'objective_fn') and topk_docs:
            try:
                topk_scores = self.optimizer.objective_fn.compute(set(topk_docs), iri, None, verbose=False)
                topk_coverage = topk_scores.get('coverage', 0.0)
            except:
                topk_coverage = 0.0

        # Top-k: Answer metrics (HotpotQA 공식)
        topk_ans_metrics = self.calculate_answer_metrics(topk_answer, gold_answer) if topk_answer else {
            'em': 0.0, 'f1': 0.0, 'prec': 0.0, 'recall': 0.0
        }

        # Top-k: Joint metrics (HotpotQA 공식)
        topk_joint_em = topk_ans_metrics['em'] * topk_sf_metrics['sp_em']
        topk_joint_prec = topk_ans_metrics['prec'] * topk_sf_metrics['sp_prec']
        topk_joint_recall = topk_ans_metrics['recall'] * topk_sf_metrics['sp_recall']
        topk_joint_f1 = (2 * topk_joint_prec * topk_joint_recall) / (topk_joint_prec + topk_joint_recall) if (topk_joint_prec + topk_joint_recall) > 0 else 0.0

        topk_result = HotpotQASearchResult(
            method="top-k",
            query_id=query_id,
            query_text=query_text,
            answer=topk_answer if topk_answer else gold_answer,
            question_type=question_type,
            iri_entities=iri.entities,
            iri_operations=iri.operations,
            iri_attributes=iri.attributes,
            k=k,
            initial_retrieval_k=initial_k,
            final_k=len(topk_docs),
            num_docs_selected=len(topk_docs),
            selected_doc_ids=[doc.doc_id for doc in topk_docs],
            selected_doc_titles=[doc.metadata.get('title', '') for doc in topk_docs],
            gold_doc_ids=gold_doc_ids,
            gold_doc_titles=gold_doc_titles,
            sp_em=topk_sf_metrics['sp_em'],
            sp_recall=topk_sf_metrics['sp_recall'],
            sp_prec=topk_sf_metrics['sp_prec'],
            sp_f1=topk_sf_metrics['sp_f1'],
            aspect_coverage=topk_coverage,
            information_diversity=diversity_topk,
            redundancy=1.0 - diversity_topk,
            avg_relevance_score=np.mean([doc.relevance_score for doc in topk_docs]) if topk_docs else 0,
            gold_answer=gold_answer,
            generated_answer=topk_answer,
            em=topk_ans_metrics['em'],
            f1=topk_ans_metrics['f1'],
            prec=topk_ans_metrics['prec'],
            recall=topk_ans_metrics['recall'],
            joint_em=topk_joint_em,
            joint_f1=topk_joint_f1,
            joint_prec=topk_joint_prec,
            joint_recall=topk_joint_recall,
            total_tokens=sum(len(doc.content.split()) for doc in topk_docs),
            search_time_ms=search_time,
            optimization_time_ms=topk_time,
            total_time_ms=search_time + topk_time,
            detailed_metrics={
                'num_candidates': len(candidates),
                'sf_metrics': topk_sf_metrics,
                'aspect_coverage': topk_coverage,
                'answer_em_soft': self.calculate_answer_em_soft(topk_answer, gold_answer) if topk_answer else 0
            }
        )

        # ========== Set Selection ==========
        setr_start = time.time()
        opt_result = self.optimizer.optimize(
            candidates=candidates,
            iri=iri,
            k=k,
            method=method,  # Use method from parameter (default: fl_recall_optimized)
            query=query_text  # RL mode를 위해 query 전달
        )
        setr_docs = opt_result.selected_documents
        setr_time = (time.time() - setr_start) * 1000

        # NEW: Extract diagnostic information
        setr_diagnostics = opt_result.metadata.get('diagnostics', {}) if hasattr(opt_result, 'metadata') and opt_result.metadata else {}

        # SETR: Supporting fact metrics
        setr_sf_metrics = self.calculate_supporting_fact_metrics(setr_docs, gold_doc_ids)

        # SETR: 답변 생성 (question_type 전달)
        setr_answer = ""
        if self.use_answer_generation and setr_docs:
            result = self.answer_generator.generate_answer(
                question=query_text,
                documents=setr_docs,  # Use ALL selected documents (optimizer already chose optimal number)
                question_type=question_type  # 질문 타입 전달
            )
            setr_answer = result.answer if hasattr(result, 'answer') else str(result)

            # DEBUG: Log answer for first 10 queries
            if self._answer_log_count <= 10:
                logger.info(f"\n{'='*60}")
                logger.info(f"[ANSWER LOG #{self._answer_log_count}] SETR")
                logger.info(f"Question: {query_text}")
                logger.info(f"Generated: {setr_answer}")
                logger.info(f"Gold: {gold_answer}")
                logger.info(f"Normalized Generated: {self.normalize_answer(setr_answer)}")
                logger.info(f"Normalized Gold: {self.normalize_answer(gold_answer)}")
                logger.info(f"EM (Strict): {float(self.normalize_answer(setr_answer) == self.normalize_answer(gold_answer))}")
                logger.info(f"EM (Soft): {self.calculate_answer_em_soft(setr_answer, gold_answer)}")
                logger.info(f"{'='*60}\n")

        # SETR: Diversity metrics
        if setr_docs:
            unique_titles_setr = len(set(doc.metadata.get('title', '') for doc in setr_docs))
            diversity_setr = unique_titles_setr / len(setr_docs)
        else:
            unique_titles_setr = 0
            diversity_setr = 0

        # SETR: Extract coverage from optimizer result
        setr_coverage = opt_result.component_scores.get('coverage', 0.0)

        # SETR: Answer metrics (HotpotQA 공식)
        setr_ans_metrics = self.calculate_answer_metrics(setr_answer, gold_answer) if setr_answer else {
            'em': 0.0, 'f1': 0.0, 'prec': 0.0, 'recall': 0.0
        }

        # SETR: Joint metrics (HotpotQA 공식)
        setr_joint_em = setr_ans_metrics['em'] * setr_sf_metrics['sp_em']
        setr_joint_prec = setr_ans_metrics['prec'] * setr_sf_metrics['sp_prec']
        setr_joint_recall = setr_ans_metrics['recall'] * setr_sf_metrics['sp_recall']
        setr_joint_f1 = (2 * setr_joint_prec * setr_joint_recall) / (setr_joint_prec + setr_joint_recall) if (setr_joint_prec + setr_joint_recall) > 0 else 0.0

        setr_result = HotpotQASearchResult(
            method="set-selection",
            query_id=query_id,
            query_text=query_text,
            answer=setr_answer if setr_answer else gold_answer,
            question_type=question_type,
            iri_entities=iri.entities,
            iri_operations=iri.operations,
            iri_attributes=iri.attributes,
            k=k,
            initial_retrieval_k=initial_k,
            final_k=len(setr_docs),
            num_docs_selected=len(setr_docs),
            selected_doc_ids=[doc.doc_id for doc in setr_docs],
            selected_doc_titles=[doc.metadata.get('title', '') for doc in setr_docs],
            gold_doc_ids=gold_doc_ids,
            gold_doc_titles=gold_doc_titles,
            sp_em=setr_sf_metrics['sp_em'],
            sp_recall=setr_sf_metrics['sp_recall'],
            sp_prec=setr_sf_metrics['sp_prec'],
            sp_f1=setr_sf_metrics['sp_f1'],
            aspect_coverage=setr_coverage,
            information_diversity=diversity_setr,
            redundancy=1.0 - diversity_setr,
            avg_relevance_score=np.mean([doc.relevance_score for doc in setr_docs]) if setr_docs else 0,
            gold_answer=gold_answer,
            generated_answer=setr_answer,
            em=setr_ans_metrics['em'],
            f1=setr_ans_metrics['f1'],
            prec=setr_ans_metrics['prec'],
            recall=setr_ans_metrics['recall'],
            joint_em=setr_joint_em,
            joint_f1=setr_joint_f1,
            joint_prec=setr_joint_prec,
            joint_recall=setr_joint_recall,
            total_tokens=sum(len(doc.content.split()) for doc in setr_docs),
            search_time_ms=search_time,
            optimization_time_ms=setr_time,
            total_time_ms=search_time + setr_time,
            detailed_metrics={
                'num_candidates': len(candidates),
                'sf_metrics': setr_sf_metrics,
                'aspect_coverage': setr_coverage,
                'answer_em_soft': self.calculate_answer_em_soft(setr_answer, gold_answer) if setr_answer else 0
            },
            selection_diagnostics=setr_diagnostics  # NEW: Diagnostic info
        )

        # ========== Pure Top-k Result (optional) ==========
        if use_pure_topk:
            pure_topk_result = HotpotQASearchResult(
                method="pure-top-k",
                query_id=query_id,
                query_text=query_text,
                answer=pure_topk_answer if pure_topk_answer else gold_answer,
                question_type=question_type,
                iri_entities=[],  # No IRI for pure Top-k
                iri_operations=[],
                iri_attributes=[],
                k=k,
                initial_retrieval_k=initial_k,
                final_k=len(pure_topk_docs),
                num_docs_selected=len(pure_topk_docs),
                selected_doc_ids=[doc.doc_id for doc in pure_topk_docs],
                selected_doc_titles=[doc.metadata.get('title', '') for doc in pure_topk_docs],
                gold_doc_ids=gold_doc_ids,
                gold_doc_titles=gold_doc_titles,
                supporting_fact_recall=pure_topk_sf_metrics['recall'],
                supporting_fact_precision=pure_topk_sf_metrics['precision'],
                supporting_fact_f1=pure_topk_sf_metrics['f1'],
                aspect_coverage=0.0,
                information_diversity=diversity_pure,
                redundancy=1.0 - diversity_pure,
                avg_relevance_score=np.mean([doc.relevance_score for doc in pure_topk_docs]) if pure_topk_docs else 0,
                gold_answer=gold_answer,
                generated_answer=pure_topk_answer,
                answer_exact_match=float(self.normalize_answer(pure_topk_answer) == self.normalize_answer(gold_answer)) if pure_topk_answer else 0,
                answer_exact_match_soft=self.calculate_answer_em_soft(pure_topk_answer, gold_answer) if pure_topk_answer else 0,
                answer_f1_score=self.calculate_answer_f1(pure_topk_answer, gold_answer) if pure_topk_answer else 0.0,
                total_tokens=sum(len(doc.content.split()) for doc in pure_topk_docs),
                search_time_ms=pure_search_time,
                optimization_time_ms=pure_topk_time,
                total_time_ms=pure_search_time + pure_topk_time,
                detailed_metrics={'num_candidates': len(candidates_pure), 'sf_metrics': pure_topk_sf_metrics}
            )

        return topk_result, setr_result, pure_topk_result

    def run_full_experiment(self,
                           num_samples: int = 100,
                           initial_k: int = 100,
                           k_values: List[int] = None,
                           use_pure_topk: bool = False,
                           checkpoint_interval: int = 100,
                           method: str = 'fl_iri_based'):
        """전체 실험 실행 (experiment_asqa_complete.py 구조 + 체크포인트 지원)

        Args:
            num_samples: 실험할 샘플 수
            initial_k: 초기 검색할 문서 수
            k_values: 테스트할 k 값들 (None이면 self.config['k_values'] 사용)
            use_pure_topk: True면 Pure Top-k baseline도 포함 (3-way comparison)
            checkpoint_interval: 체크포인트 저장 간격 (N개마다 저장)
            method: Set selection method (fl_improved, fl_recall_optimized, etc.)
        """

        if k_values is None:
            k_values = self.config['k_values']

        logger.info(f"\n🚀 실험 시작")
        logger.info(f"   - 샘플 수: {num_samples}")
        logger.info(f"   - 초기 검색: Top-{initial_k}")
        logger.info(f"   - K values: {k_values}")
        logger.info(f"   - Set Selection 방법: {method}")
        logger.info(f"   - 코퍼스 크기: {len(self.documents):,} 문서")
        logger.info(f"   - 체크포인트 간격: {checkpoint_interval}개마다 저장")
        if use_pure_topk:
            logger.info(f"   - Comparison: Pure Top-k vs IRI-enhanced Top-k vs Set Selection (3-way)")
        else:
            logger.info(f"   - Comparison: IRI-enhanced Top-k vs Set Selection (2-way)")

        # Sample queries
        if num_samples < len(self.queries):
            sample_queries = self.queries[:num_samples]
        else:
            sample_queries = self.queries

        logger.info(f"   - 실제 실험 질문: {len(sample_queries)}")

        # 체크포인트 이름 생성 (실험 설정 기반)
        checkpoint_name = f"checkpoint_n{num_samples}_k{'-'.join(map(str, k_values))}"

        # 기존 체크포인트 로드 시도
        all_results = self.load_checkpoint(checkpoint_name)

        if all_results:
            processed_ids = self.get_processed_query_ids(all_results)
            logger.info(f"✅ 기존 진행 상황 복구: {len(processed_ids)} (질문, k) 조합 이미 처리됨")
            logger.info(f"   - 총 처리 완료: {len(all_results)} 결과")
            logger.info(f"   - 남은 작업: {len(sample_queries) * len(k_values) - len(processed_ids)} (질문, k) 조합")
        else:
            processed_ids = set()
            logger.info(f"🆕 새로운 실험 시작")

        # K별로 실험 (experiment_asqa_complete.py 방식)
        total_processed = 0
        for k in k_values:
            logger.info(f"\n📊 Testing with k={k}")

            for idx, query_data in enumerate(tqdm(sample_queries, desc=f"k={k}")):
                query_id = query_data['_id']

                # 이미 처리된 (query_id, k) 조합은 스킵 (재시작 시에만)
                query_k_pair = (query_id, k)
                if query_k_pair in processed_ids:
                    continue

                try:
                    # 단일 쿼리로 Top-k와 SETR 모두 실행 (+ Pure Top-k optional)
                    topk_result, setr_result, pure_topk_result = self.run_single_comparison(
                        query_data=query_data,
                        k=k,
                        initial_k=initial_k,
                        use_pure_topk=use_pure_topk,
                        method=method
                    )

                    if use_pure_topk and pure_topk_result:
                        all_results.extend([pure_topk_result, topk_result, setr_result])
                    else:
                        all_results.extend([topk_result, setr_result])

                    processed_ids.add(query_k_pair)
                    total_processed += 1

                    # 체크포인트 저장 (checkpoint_interval마다)
                    if total_processed % checkpoint_interval == 0:
                        self.save_checkpoint(all_results, checkpoint_name)
                        logger.info(f"📍 진행률: {total_processed}/{len(sample_queries) * len(k_values)} (체크포인트 저장됨)")

                except Exception as e:
                    logger.error(f"Error processing {query_data['_id']}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

        # 최종 체크포인트 저장 (마지막 배치)
        if total_processed % checkpoint_interval != 0:
            self.save_checkpoint(all_results, checkpoint_name)

        # 최종 결과 저장
        self.save_results(all_results, suffix="_complete")

        # 결과 분석
        self.analyze_results(all_results)

        logger.info(f"\n✅ 실험 완료! 총 처리: {total_processed} 질문")

        return all_results

    def save_results(self, results: List[HotpotQASearchResult], suffix: str = ""):
        """결과 저장"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"hotpotqa_real_search{suffix}_{timestamp}.json"
        filepath = self.results_dir / filename

        results_dict = [r.to_dict() for r in results]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"💾 결과 저장: {filepath}")

    def save_checkpoint(self, results: List[HotpotQASearchResult], checkpoint_name: str):
        """체크포인트 저장 (중간 결과)"""
        checkpoint_path = self.checkpoint_dir / f"{checkpoint_name}.json"

        # 1. Summary 저장 (메트릭만, 기존 형식 유지)
        k_grouped = defaultdict(lambda: {'topk': [], 'setr': []})
        for r in results:
            if r.method == 'top-k':
                k_grouped[r.k]['topk'].append(r)
            elif r.method == 'set-selection':
                k_grouped[r.k]['setr'].append(r)

        summary = {}
        for k in sorted(k_grouped.keys()):
            topk_results = k_grouped[k]['topk']
            setr_results = k_grouped[k]['setr']

            if topk_results or setr_results:
                summary[k] = {
                    'k': k,
                    'samples_processed': max(len(topk_results), len(setr_results)),
                    'timestamp': time.strftime("%Y-%m-%dT%H:%M:%S"),
                    'topk': self._calculate_metrics(topk_results) if topk_results else {},
                    'setr': self._calculate_metrics(setr_results) if setr_results else {}
                }

        # K가 하나만 있으면 그대로 저장 (기존 형식 호환)
        if len(summary) == 1:
            k = list(summary.keys())[0]
            summary_to_save = summary[k]
        else:
            summary_to_save = summary

        with open(checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump(summary_to_save, f, ensure_ascii=False)

        logger.info(f"💾 체크포인트 저장 (summary): {checkpoint_path}")

        # 2. Detailed results 저장 (답변 포함, 별도 파일)
        detailed_path = self.checkpoint_dir / f"{checkpoint_name}_detailed.json"
        results_dict = [r.to_dict() for r in results]

        with open(detailed_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, ensure_ascii=False)

        logger.info(f"💾 상세 결과 저장 (w/ answers): {detailed_path} ({len(results)} results)")

        # 3. NEW: Diagnostic analysis 저장 (SETR 선택 분석용)
        diagnostic_path = self.checkpoint_dir / f"{checkpoint_name}_diagnostics.json"
        self._save_diagnostic_analysis(results, diagnostic_path)

        return checkpoint_path

    def _save_diagnostic_analysis(self, results: List[HotpotQASearchResult], output_path: Path):
        """
        Diagnostic 정보를 분석 가능한 형태로 저장

        각 쿼리마다:
        - TopK 순위와 SF label
        - SETR 선택과 gain
        - 놓친 SF 분석
        """
        diagnostic_data = []

        # Group by query_id
        query_grouped = defaultdict(lambda: {'topk': None, 'setr': None})
        for r in results:
            if r.method == 'top-k':
                query_grouped[r.query_id]['topk'] = r
            elif r.method == 'set-selection':
                query_grouped[r.query_id]['setr'] = r

        for query_id, pair in query_grouped.items():
            topk_result = pair['topk']
            setr_result = pair['setr']

            if not topk_result or not setr_result:
                continue  # Need both for comparison

            # Build diagnostic entry
            diag_entry = {
                'query_id': query_id,
                'question': topk_result.query_text,
                'k': topk_result.k,

                # TopK information
                'topk': {
                    'doc_ids': topk_result.selected_doc_ids,
                    'doc_titles': topk_result.selected_doc_titles,
                    'relevance_scores': [topk_result.avg_relevance_score] * len(topk_result.selected_doc_ids),  # Placeholder
                    'sf_labels': self._get_sf_labels(topk_result.selected_doc_ids, topk_result.gold_doc_ids),
                    'sp_recall': topk_result.sp_recall,
                    'answer_em': topk_result.em
                },

                # SETR information
                'setr': {
                    'doc_ids': setr_result.selected_doc_ids,
                    'doc_titles': setr_result.selected_doc_titles,
                    'sf_labels': self._get_sf_labels(setr_result.selected_doc_ids, setr_result.gold_doc_ids),
                    'sp_recall': setr_result.sp_recall,
                    'answer_em': setr_result.em,
                    'selection_diagnostics': setr_result.selection_diagnostics
                },

                # Gold information
                'gold': {
                    'doc_ids': topk_result.gold_doc_ids,
                    'doc_titles': topk_result.gold_doc_titles,
                    'answer': topk_result.gold_answer
                },

                # Analysis
                'analysis': {
                    'recall_gap': topk_result.sp_recall - setr_result.sp_recall,
                    'em_gap': topk_result.em - setr_result.em,
                    'docs_saved': len(topk_result.selected_doc_ids) - len(setr_result.selected_doc_ids),
                    'missed_sf_by_setr': self._find_missed_sf(
                        setr_result.selected_doc_ids,
                        topk_result.selected_doc_ids,
                        topk_result.gold_doc_ids
                    )
                }
            }

            diagnostic_data.append(diag_entry)

        # Save
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(diagnostic_data, f, indent=2, ensure_ascii=False)

        logger.info(f"🔍 Diagnostic 분석 저장: {output_path} ({len(diagnostic_data)} queries)")

    def _get_sf_labels(self, selected_doc_ids: List[str], gold_doc_ids: List[str]) -> List[int]:
        """
        각 선택된 문서가 SF인지 label 반환

        Args:
            selected_doc_ids: 선택된 문서 ID 리스트
            gold_doc_ids: 정답 문서 ID 리스트

        Returns:
            [1, 0, 1, ...] (1=SF, 0=Not SF)
        """
        gold_set = set(gold_doc_ids)
        return [1 if doc_id in gold_set else 0 for doc_id in selected_doc_ids]

    def _find_missed_sf(
        self,
        setr_selected: List[str],
        topk_selected: List[str],
        gold_doc_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """
        SETR이 놓친 SF 문서 찾기

        Returns:
            List of {doc_id, topk_rank}
        """
        setr_set = set(setr_selected)
        gold_set = set(gold_doc_ids)

        missed = []
        for i, doc_id in enumerate(topk_selected):
            if doc_id in gold_set and doc_id not in setr_set:
                missed.append({
                    'doc_id': doc_id,
                    'topk_rank': i + 1  # 1-indexed
                })

        return missed

    def load_checkpoint(self, checkpoint_name: str) -> List[HotpotQASearchResult]:
        """체크포인트 로드"""
        checkpoint_path = self.checkpoint_dir / f"{checkpoint_name}.json"

        if not checkpoint_path.exists():
            logger.info(f"체크포인트 없음: {checkpoint_path}")
            return []

        try:
            with open(checkpoint_path, 'r', encoding='utf-8') as f:
                results_dict = json.load(f)

            # Dict를 HotpotQASearchResult 객체로 변환
            results = []
            for r_dict in results_dict:
                # detailed_metrics가 없으면 빈 dict로 초기화
                if 'detailed_metrics' not in r_dict:
                    r_dict['detailed_metrics'] = {}
                results.append(HotpotQASearchResult(**r_dict))

            logger.info(f"✅ 체크포인트 로드: {checkpoint_path} ({len(results)} results)")
            return results

        except Exception as e:
            logger.error(f"체크포인트 로드 실패: {e}")
            return []

    def get_processed_query_ids(self, results: List[HotpotQASearchResult]) -> set:
        """이미 처리된 (query_id, k) 조합 추출"""
        return {(r.query_id, r.k) for r in results}

    def analyze_checkpoint_file(self, checkpoint_path: str):
        """체크포인트 파일 분석 (중간 결과 확인용)

        Args:
            checkpoint_path: 체크포인트 파일 경로 (상대/절대 경로)
        """
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            # 상대 경로라면 checkpoint_dir 기준으로 시도
            checkpoint_path = self.checkpoint_dir / checkpoint_path.name

        if not checkpoint_path.exists():
            logger.error(f"❌ 파일을 찾을 수 없습니다: {checkpoint_path}")
            return

        logger.info(f"📊 체크포인트 분석: {checkpoint_path}")
        logger.info(f"   파일 크기: {checkpoint_path.stat().st_size / 1024**2:.1f} MB")

        # 체크포인트 로드
        try:
            with open(checkpoint_path, 'r', encoding='utf-8') as f:
                results_dict = json.load(f)

            # Dict를 HotpotQASearchResult 객체로 변환
            results = []
            for r_dict in results_dict:
                if 'detailed_metrics' not in r_dict:
                    r_dict['detailed_metrics'] = {}
                results.append(HotpotQASearchResult(**r_dict))

            logger.info(f"   총 결과: {len(results)} 개")

            # 분석 실행
            self.analyze_results(results)

        except Exception as e:
            logger.error(f"❌ 체크포인트 로드 실패: {e}")
            import traceback
            traceback.print_exc()

    def list_checkpoints(self):
        """사용 가능한 체크포인트 목록 출력"""
        logger.info(f"\n📁 체크포인트 디렉토리: {self.checkpoint_dir}")

        if not self.checkpoint_dir.exists():
            logger.info("   (체크포인트 없음)")
            return []

        checkpoint_files = sorted(self.checkpoint_dir.glob("checkpoint_*.json"))

        if not checkpoint_files:
            logger.info("   (체크포인트 없음)")
            return []

        logger.info(f"\n📋 사용 가능한 체크포인트: {len(checkpoint_files)}개\n")

        for idx, cp_file in enumerate(checkpoint_files, 1):
            size_mb = cp_file.stat().st_size / 1024**2
            modified_time = time.strftime("%Y-%m-%d %H:%M:%S",
                                         time.localtime(cp_file.stat().st_mtime))

            # 결과 개수 확인 (빠르게)
            try:
                with open(cp_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    num_results = len(data)
            except:
                num_results = "?"

            logger.info(f"   [{idx}] {cp_file.name}")
            logger.info(f"       크기: {size_mb:.1f} MB | 결과: {num_results}개 | 수정: {modified_time}")

        return checkpoint_files

    def analyze_results(self, results: List[HotpotQASearchResult]):
        """결과 분석 및 출력"""

        logger.info("\n" + "="*80)
        logger.info("📊 실험 결과 분석")
        logger.info("="*80)

        if not results:
            logger.warning("결과가 없습니다")
            return

        # K별로 그룹화 (target_k 기준)
        k_values = sorted(set(r.k for r in results))

        # Pure Top-k가 있는지 확인
        has_pure_topk = any(r.method == "pure-top-k" for r in results)

        # 전체 결과 테이블
        print(f"\n📈 성능 비교 ({len(self.documents):,} 문서에서 검색):")
        print("="*80)

        for k in k_values:
            # K별 결과 필터링 (동일한 target_k로 실행된 것들끼리 비교)
            pure_topk_results = [r for r in results if r.method == "pure-top-k" and r.k == k]
            top_k_results = [r for r in results if r.method == "top-k" and r.k == k]
            setr_results = [r for r in results if r.method == "set-selection" and r.k == k]

            if not top_k_results or not setr_results:
                continue

            print(f"\n🔸 K = {k}")
            print("-" * 80)

            # 메트릭 계산
            metrics = {
                "top-k": self._calculate_metrics(top_k_results),
                "set-selection": self._calculate_metrics(setr_results)
            }

            if has_pure_topk and pure_topk_results:
                metrics["pure-top-k"] = self._calculate_metrics(pure_topk_results)
                # 3-way comparison
                print(f"{'Metric':<30} {'Pure Top-k':>15} {'IRI Top-k':>15} {'Set Selection':>15} {'SETR vs IRI':>15}")
                print("-" * 105)
            else:
                # 2-way comparison (original)
                print(f"{'Metric':<35} {'Top-k':>15} {'Set Selection':>15} {'Improvement':>15}")
                print("-" * 80)

            metric_names = [
                ("평균 문서 수", "avg_docs", "reduction"),
                ("평균 토큰 수", "avg_tokens", "reduction"),
                ("SP EM", "sp_em", "increase"),
                ("SP Recall", "sp_recall", "increase"),
                ("SP Precision", "sp_prec", "increase"),
                ("SP F1", "sp_f1", "increase"),
                ("Answer EM", "em", "increase"),
                ("Answer F1", "f1", "increase"),
                ("Joint EM", "joint_em", "increase"),
                ("Joint F1", "joint_f1", "increase"),
                ("평균 검색 시간 (ms)", "search_time", "same"),
                ("평균 최적화 시간 (ms)", "opt_time", "same"),
                ("평균 총 시간 (ms)", "total_time", "same")
            ]

            for display_name, key, improvement_type in metric_names:
                top_k_val = metrics["top-k"].get(key, 0)
                setr_val = metrics["set-selection"].get(key, 0)

                if has_pure_topk and pure_topk_results:
                    # 3-way comparison
                    pure_val = metrics["pure-top-k"].get(key, 0)
                    # SETR vs IRI-enhanced Top-k improvement
                    if improvement_type == "reduction" and top_k_val > 0:
                        improvement = (top_k_val - setr_val) / top_k_val * 100
                        sign = "-" if improvement > 0 else "+"
                        print(f"{display_name:<30} {pure_val:>15.2f} {top_k_val:>15.2f} {setr_val:>15.2f} {sign}{abs(improvement):>13.1f}%")
                    elif improvement_type == "increase" and top_k_val > 0:
                        improvement = (setr_val - top_k_val) / top_k_val * 100
                        sign = "+" if improvement > 0 else "-"
                        print(f"{display_name:<30} {pure_val:>15.3f} {top_k_val:>15.3f} {setr_val:>15.3f} {sign}{abs(improvement):>13.1f}%")
                    else:
                        print(f"{display_name:<30} {pure_val:>15.2f} {top_k_val:>15.2f} {setr_val:>15.2f}")
                else:
                    # 2-way comparison (original)
                    if improvement_type == "reduction" and top_k_val > 0:
                        improvement = (top_k_val - setr_val) / top_k_val * 100
                        sign = "-" if improvement > 0 else "+"
                        print(f"{display_name:<35} {top_k_val:>15.2f} {setr_val:>15.2f} {sign}{abs(improvement):>13.1f}%")
                    elif improvement_type == "increase" and top_k_val > 0:
                        improvement = (setr_val - top_k_val) / top_k_val * 100
                        sign = "+" if improvement > 0 else "-"
                        print(f"{display_name:<35} {top_k_val:>15.3f} {setr_val:>15.3f} {sign}{abs(improvement):>13.1f}%")
                    else:
                        print(f"{display_name:<35} {top_k_val:>15.2f} {setr_val:>15.2f}")

            # Question type별 분석 (HotpotQA: bridge, comparison)
            print("\n   📊 Question Type별 Supporting Fact Recall:")
            print("   " + "-" * 76)

            question_types = ["bridge", "comparison"]

            for q_type in question_types:
                type_results_topk = [r for r in top_k_results if q_type in r.question_type.lower()]
                type_results_setr = [r for r in setr_results if q_type in r.question_type.lower()]

                if type_results_topk and type_results_setr:
                    topk_recall = np.mean([r.sp_recall for r in type_results_topk])
                    setr_recall = np.mean([r.sp_recall for r in type_results_setr])
                    topk_docs = np.mean([r.num_docs_selected for r in type_results_topk])
                    setr_docs = np.mean([r.num_docs_selected for r in type_results_setr])

                    improvement = (setr_recall - topk_recall) / topk_recall * 100 if topk_recall > 0 else 0
                    doc_reduction = (topk_docs - setr_docs) / topk_docs * 100 if topk_docs > 0 else 0

                    print(f"   {q_type:20} Recall: {topk_recall:.3f} → {setr_recall:.3f} (+{improvement:.1f}%) | "
                          f"Docs: {topk_docs:.1f} → {setr_docs:.1f} (-{doc_reduction:.1f}%)")

            # K별 핵심 통계
            print(f"\n   🎯 K={k} 핵심 성과:")
            print("   " + "-" * 76)

            # 문서 감소율
            doc_reduction = (metrics["top-k"]["avg_docs"] - metrics["set-selection"]["avg_docs"]) / metrics["top-k"]["avg_docs"] * 100 if metrics["top-k"]["avg_docs"] > 0 else 0

            # Recall 변화
            if metrics["top-k"]["sp_recall"] > 0:
                recall_change = (metrics["set-selection"]["sp_recall"] - metrics["top-k"]["sp_recall"]) / metrics["top-k"]["sp_recall"] * 100
                recall_symbol = "+" if recall_change >= 0 else ""
            else:
                recall_change = 0
                recall_symbol = ""

            # Precision 변화
            if metrics["top-k"]["sp_prec"] > 0:
                precision_change = (metrics["set-selection"]["sp_prec"] - metrics["top-k"]["sp_prec"]) / metrics["top-k"]["sp_prec"] * 100
                precision_symbol = "+" if precision_change >= 0 else ""
            else:
                precision_change = 0
                precision_symbol = ""

            # 효율성
            token_reduction = (metrics["top-k"]["avg_tokens"] - metrics["set-selection"]["avg_tokens"]) / metrics["top-k"]["avg_tokens"] * 100 if metrics["top-k"]["avg_tokens"] > 0 else 0

            print(f"   ✅ 문서 수: {metrics['top-k']['avg_docs']:.1f} → {metrics['set-selection']['avg_docs']:.1f} ({doc_reduction:+.1f}%)")
            print(f"   ✅ SP Recall: {metrics['top-k']['sp_recall']:.3f} → {metrics['set-selection']['sp_recall']:.3f} ({recall_symbol}{recall_change:.1f}%)")
            print(f"   ✅ SP Precision: {metrics['top-k']['sp_prec']:.3f} → {metrics['set-selection']['sp_prec']:.3f} ({precision_symbol}{precision_change:.1f}%)")
            print(f"   ✅ 토큰 사용량: {metrics['top-k']['avg_tokens']:.0f} → {metrics['set-selection']['avg_tokens']:.0f} ({token_reduction:+.1f}%)")

        print("\n" + "="*80)
        print(f"🎉 실험 완료! 코퍼스 크기: {len(self.documents):,} 문서에서 실제 검색")
        print("="*80)

    def _calculate_metrics(self, results: List[HotpotQASearchResult]) -> Dict:
        """메트릭 계산"""
        if not results:
            return {}

        return {
            "avg_docs": np.mean([r.num_docs_selected for r in results]),
            "avg_tokens": np.mean([r.total_tokens for r in results]),
            "sp_em": np.mean([r.sp_em for r in results]),
            "sp_recall": np.mean([r.sp_recall for r in results]),
            "sp_prec": np.mean([r.sp_prec for r in results]),
            "sp_f1": np.mean([r.sp_f1 for r in results]),
            "em": np.mean([r.em for r in results]),
            "f1": np.mean([r.f1 for r in results]),
            "joint_em": np.mean([r.joint_em for r in results]),
            "joint_f1": np.mean([r.joint_f1 for r in results]),
            "search_time": np.mean([r.search_time_ms for r in results]),
            "opt_time": np.mean([r.optimization_time_ms for r in results]),
            "total_time": np.mean([r.total_time_ms for r in results])
        }


def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(
        description="HotpotQA 실제 검색 실험 (66,581 문서)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--num_samples", type=int, default=50,
                       help="실험할 샘플 수")
    parser.add_argument("--initial_k", type=int, default=100,
                       help="초기 검색 문서 수 (candidates)")
    parser.add_argument("--k_values", type=int, nargs='+', default=None,
                       help="테스트할 k 값들 (예: --k_values 5 10 15)")
    parser.add_argument("--no_gpu", action="store_true",
                       help="GPU 사용 안 함")
    parser.add_argument("--quick", action="store_true",
                       help="빠른 테스트 (10 samples)")
    parser.add_argument("--mode", type=str, choices=['fixed', 'rl'], default='fixed',
                       help="Optimization mode: 'fixed' (default) or 'rl' (learned policy)")
    parser.add_argument("--rl_model", type=str, default='models/rl_policy_best.pt',
                       help="Path to RL model (required if mode=rl)")
    parser.add_argument("--method", type=str,
                       choices=['fl_improved', 'fl_recall_optimized', 'fl_iri_based', 'fl_rigorous', 'fl_greedy'],
                       default='fl_iri_based',
                       help="Set selection method (default: fl_iri_based - IRI-based set selection, 논문 SetR 모사)")
    parser.add_argument("--pure_topk", action="store_true",
                       help="Include Pure Top-k baseline (no IRI, 3-way comparison)")
    parser.add_argument("--checkpoint_interval", type=int, default=100,
                       help="Save checkpoint every N samples (default: 100)")
    parser.add_argument("--analyze_checkpoint", type=str, default=None,
                       help="Analyze a checkpoint file (provide checkpoint filename or path)")
    parser.add_argument("--list_checkpoints", action="store_true",
                       help="List all available checkpoint files")

    args = parser.parse_args()

    # Quick mode
    if args.quick:
        args.num_samples = 10
        logger.info("🚀 Quick mode: 10 samples")

    # 실험 객체 생성 (분석 모드에서도 필요)
    experiment = HotpotQARealSearchExperiment(
        use_gpu=not args.no_gpu,
        mode=args.mode,
        rl_model_path=args.rl_model if args.mode == 'rl' else None
    )

    # 체크포인트 목록 출력
    if args.list_checkpoints:
        experiment.list_checkpoints()
        return

    # 체크포인트 분석
    if args.analyze_checkpoint:
        experiment.analyze_checkpoint_file(args.analyze_checkpoint)
        return

    # RL mode validation (실험 모드일 때만)
    if args.mode == 'rl':
        from pathlib import Path
        if not Path(args.rl_model).exists():
            logger.error(f"RL model not found: {args.rl_model}")
            logger.info("Please train a model first or use --mode fixed")
            return

    # 실험 실행
    results = experiment.run_full_experiment(
        num_samples=args.num_samples,
        initial_k=args.initial_k,
        k_values=args.k_values,
        use_pure_topk=args.pure_topk,
        checkpoint_interval=args.checkpoint_interval,
        method=args.method
    )

    logger.info(f"\n🎉 HotpotQA 실제 검색 실험 완료!")
    logger.info(f"   - 총 {len(results)} 실험 결과")
    pure_count = len([r for r in results if r.method == 'pure-top-k'])
    if pure_count > 0:
        logger.info(f"   - Pure Top-k: {pure_count}")
    logger.info(f"   - IRI-enhanced Top-k: {len([r for r in results if r.method == 'top-k'])}")
    logger.info(f"   - Set Selection: {len([r for r in results if r.method == 'set-selection'])}")
    logger.info(f"   - 결과 저장 위치: {experiment.results_dir}")

    # Quick summary
    setr_results = [r for r in results if r.method == 'set-selection']
    if setr_results:
        avg_docs_selected = sum(r.num_docs_selected for r in setr_results) / len(setr_results)
        avg_sf_recall = sum(r.supporting_fact_recall for r in setr_results) / len(setr_results)
        logger.info(f"\n📊 Set Selection 요약:")
        logger.info(f"   - 평균 선택 문서 수: {avg_docs_selected:.1f}")
        logger.info(f"   - 평균 Supporting Fact Recall: {avg_sf_recall:.3f}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n⚠️ 실험 중단됨")
    except Exception as e:
        logger.error(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()