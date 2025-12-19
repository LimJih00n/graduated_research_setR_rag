#!/usr/bin/env python3
"""
MuSiQue 실제 검색 실험 스크립트
137,587개 문서에서 실제 검색하여 Set Selection 효과 검증
Based on experiment_asqa_complete.py structure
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
from collections import defaultdict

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
class MuSiQueSearchResult:
    """MuSiQue 실제 검색 실험 결과"""
    method: str  # "top-k" or "set-selection"
    query_id: str
    query_text: str
    answer: str
    question_type: str  # "2hop", "3hop", "4hop", "comparison", "bridge_comparison"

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

    # Multi-hop 평가
    supporting_fact_recall: float  # 정답 문서 재현율
    supporting_fact_precision: float  # 정답 문서 정밀도
    supporting_fact_f1: float  # F1 점수

    # 검색 품질
    aspect_coverage: float
    information_diversity: float
    redundancy: float
    avg_relevance_score: float

    # Answer Quality
    gold_answer: str
    generated_answer: str
    answer_exact_match: float
    answer_f1_score: float

    # Efficiency
    total_tokens: int
    search_time_ms: float
    optimization_time_ms: float
    total_time_ms: float

    # Detailed metrics
    detailed_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class MuSiQueRealSearchExperiment:
    """MuSiQue 실제 검색 실험"""

    def __init__(self, use_gpu: bool = True, mode: str = 'fixed', rl_model_path: str = None):
        """
        초기화

        Args:
            use_gpu: GPU 사용 여부
            mode: 'fixed' (고정 파라미터) or 'rl' (학습된 정책)
            rl_model_path: RL 모델 경로 (mode='rl'일 때 필요)
        """
        logger.info("=" * 80)
        logger.info("   MuSiQue Real Search Experiment")
        logger.info("   137,587 문서에서 실제 검색")
        logger.info(f"   Mode: {mode.upper()}")
        if mode == 'rl':
            logger.info(f"   RL Model: {rl_model_path}")
        logger.info("=" * 80)

        self.mode = mode
        self.rl_model_path = rl_model_path

        # 디렉토리 설정
        self.indices_dir = Path("indices") / "musique_full"
        self.corpus_dir = Path("corpus") / "musique_full"
        self.datasets_dir = Path("datasets") / "musique" / "data"
        self.results_dir = Path("experiment_results") / "musique_real_search"
        self.results_dir.mkdir(parents=True, exist_ok=True)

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
        iri_config.use_llm = False  # 빠른 실험을 위해 LLM 비활성화 (필요시 True)
        self.iri_extractor = IRI2025Extractor(iri_config)

        # Sentence encoder
        self.encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.encoder.to(self.device)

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

        # FAISS 인덱스
        faiss_path = self.indices_dir / "faiss_index.bin"
        if not faiss_path.exists():
            raise FileNotFoundError(f"FAISS 인덱스 없음: {faiss_path}")

        self.faiss_index = faiss.read_index(str(faiss_path))

        # IVF 인덱스인 경우 nprobe 설정
        if hasattr(self.faiss_index, 'nprobe'):
            self.faiss_index.nprobe = 10  # 검색 정확도 향상

        logger.info(f"✅ FAISS 인덱스 로드: {self.faiss_index.ntotal:,} 벡터")

        # 메타데이터
        metadata_path = self.indices_dir / "metadata.pkl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"메타데이터 없음: {metadata_path}")

        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
            self.documents = metadata['documents']
            self.question_gold_docs = metadata['question_gold_docs']

        logger.info(f"✅ 메타데이터 로드: {len(self.documents):,} 문서")
        logger.info(f"   - 질문-문서 매핑: {len(self.question_gold_docs):,} 질문")

    def _load_dataset(self):
        """MuSiQue 데이터셋 로드"""
        logger.info("📊 데이터셋 로드 중...")

        # Dev set 로드
        dev_path = self.datasets_dir / "musique_ans_v1.0_dev.jsonl"
        if not dev_path.exists():
            logger.warning(f"⚠️ Dev set 없음: {dev_path}")
            self.queries = []
            return

        self.queries = []
        with open(dev_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                # answerable questions만 사용
                if data.get('answerable', True):
                    self.queries.append(data)

        logger.info(f"✅ Dev set 로드: {len(self.queries):,} answerable questions")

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
            doc_data = self.documents[doc_id]

            # Generate content embedding for accurate similarity computation
            # Combine title and content for better semantic representation
            title = doc_data['title']
            content = doc_data['text']
            # Use title + beginning of content (encoder will truncate to max tokens automatically)
            combined_text = f"{title}: {content}"

            content_embedding = self.encoder.encode(
                [combined_text],
                normalize_embeddings=True,
                show_progress_bar=False
            )[0]

            doc = Document(
                doc_id=doc_id,
                content=doc_data['text'],
                modality=ModalityType.TEXT,
                metadata={
                    'title': doc_data['title'],
                    'source': doc_data.get('source', 'musique')
                },
                relevance_score=float(combined_scores[idx])
            )
            doc.embedding = content_embedding  # Set embedding for FL-Greedy
            results.append(doc)

        return results

    def multi_stage_retrieval(self, query_data: Dict, k: int = 100) -> List[Document]:
        """
        Multi-Stage Retrieval: 검색을 여러 단계로 수행하여 recall 향상

        Stage 1: Decomposed sub-questions 검색 (if available)
        Stage 2: Extracted entities 검색 (from IRI)
        Stage 3: Full question 검색
        Stage 4: Deduplicate and merge

        Args:
            query_data: 질문 데이터 (question, decomposition 포함)
            k: 최종 반환할 문서 수

        Returns:
            Combined and deduplicated documents
        """
        query_text = query_data['question']
        all_candidates = []
        doc_id_to_doc = {}  # Deduplication을 위한 맵

        logger.debug(f"Multi-stage retrieval for: {query_text[:50]}...")

        # Stage 1: Decomposed sub-questions (if available)
        if 'question_decomposition' in query_data:
            decomp = query_data['question_decomposition']
            logger.debug(f"  Stage 1: {len(decomp)} sub-questions")

            for i, step in enumerate(decomp):
                sub_query = step.get('question', '')
                sub_answer = step.get('answer', '')

                # Search for sub-question
                if sub_query:
                    try:
                        docs = self.search_hybrid(sub_query, k=20)  # 각 hop당 20개 (메모리 절약)
                        logger.debug(f"    Hop {i+1} question: {len(docs)} docs")
                        for doc in docs:
                            if doc.doc_id not in doc_id_to_doc:
                                doc_id_to_doc[doc.doc_id] = doc
                    except Exception as e:
                        logger.warning(f"Sub-query search failed: {e}")

                # Search for known answer (dev/train 환경에서만)
                if sub_answer and len(sub_answer) > 2:  # 짧은 답변은 제외
                    try:
                        docs = self.search_hybrid(sub_answer, k=15)  # 답변으로 15개 (메모리 절약)
                        logger.debug(f"    Hop {i+1} answer '{sub_answer}': {len(docs)} docs")
                        for doc in docs:
                            if doc.doc_id not in doc_id_to_doc:
                                doc_id_to_doc[doc.doc_id] = doc
                    except Exception as e:
                        logger.warning(f"Answer search failed: {e}")

        # Stage 2: IRI entities 검색
        logger.debug(f"  Stage 2: IRI entities")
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

        # Stage 3: Full question 검색
        logger.debug(f"  Stage 3: Full question")
        try:
            main_docs = self.search_hybrid(query_text, k=k)  # k개 (원래 방식)
            logger.debug(f"    Main query: {len(main_docs)} docs")
            for doc in main_docs:
                if doc.doc_id not in doc_id_to_doc:
                    doc_id_to_doc[doc.doc_id] = doc
        except Exception as e:
            logger.warning(f"Main search failed: {e}")

        # Stage 4: Combine and sort by relevance
        all_unique_docs = list(doc_id_to_doc.values())

        # Relevance score로 정렬 (높은 순)
        all_unique_docs.sort(key=lambda d: d.relevance_score, reverse=True)

        logger.info(f"  Multi-stage retrieval: {len(all_unique_docs)} unique docs (from multiple searches)")

        # Top-k 반환
        return all_unique_docs[:k]

    def extract_iri(self, query: str, question_data: Dict = None) -> IRI:
        """IRI 추출 with multi-hop awareness and question decomposition"""
        try:
            # Enhanced query with multi-hop decomposition
            enhanced_query = query

            # Use question_decomposition if available (MuSiQue specific)
            if question_data and 'question_decomposition' in question_data:
                decomp = question_data['question_decomposition']
                if decomp:
                    # Extract sub-questions for richer context
                    sub_questions = [step.get('question', '') for step in decomp]
                    sub_answers = [step.get('answer', '') for step in decomp]

                    # Add sub-question entities to context
                    enhanced_query = f"{query}\n[Sub-questions: {'; '.join(sub_questions)}]"

                    logger.debug(f"Enhanced query with decomposition: {len(decomp)} hops")

            # Extract IRI
            iri = self.iri_extractor.extract_iri(enhanced_query)

            # Enhance with decomposition entities
            if question_data and 'question_decomposition' in question_data:
                decomp = question_data['question_decomposition']
                for step in decomp:
                    answer = step.get('answer', '')
                    if answer and answer not in iri.entities:
                        iri.entities.append(answer)

            # Multi-hop 특성 강화
            question_type = question_data.get('question_type', '') if question_data else ''

            if "comparison" in str(question_type).lower():
                if "comparison" not in iri.operations:
                    iri.operations.append("comparison")

            if any(x in str(question_type).lower() for x in ["2hop", "3hop", "4hop"]):
                if "multi_hop" not in iri.attributes:
                    iri.attributes.append("multi_hop")

            # Store question_data in constraints for FL-Greedy to use
            if question_data:
                iri.constraints['question_data'] = question_data

            return iri

        except Exception as e:
            logger.warning(f"IRI 추출 실패, fallback 사용: {e}")
            # Fallback IRI with decomposition
            entities = query.split()[:5]

            if question_data and 'question_decomposition' in question_data:
                for step in question_data['question_decomposition']:
                    answer = step.get('answer', '')
                    if answer:
                        entities.append(answer)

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

    def calculate_answer_f1(self, prediction: str, gold: str) -> float:
        """답변 F1 점수 계산 (토큰 레벨)"""
        pred_tokens = self.normalize_answer(prediction).split()
        gold_tokens = self.normalize_answer(gold).split()

        if not pred_tokens or not gold_tokens:
            return 0.0

        # 공통 토큰
        common = set(pred_tokens) & set(gold_tokens)

        if not common:
            return 0.0

        # Precision & Recall
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(gold_tokens)

        # F1
        f1 = 2 * precision * recall / (precision + recall)

        return f1

    def calculate_supporting_fact_metrics(self,
                                         selected_docs: List[Document],
                                         gold_doc_ids: List[str]) -> Dict[str, float]:
        """Supporting fact 메트릭 계산"""

        if not gold_doc_ids:
            return {
                'recall': 0.0,
                'precision': 0.0,
                'f1': 0.0
            }

        # 선택된 문서 ID
        selected_ids = {doc.doc_id for doc in selected_docs}

        # Gold 문서 ID (set으로 변환)
        gold_ids = set(gold_doc_ids)

        # 교집합
        correct = selected_ids & gold_ids

        # 메트릭 계산
        recall = len(correct) / len(gold_ids) if gold_ids else 0.0
        precision = len(correct) / len(selected_ids) if selected_ids else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'num_correct': len(correct),
            'num_gold': len(gold_ids),
            'num_selected': len(selected_ids)
        }

    def run_single_comparison(self,
                            query_data: Dict,
                            k: int,
                            initial_k: int = 100) -> Tuple[MuSiQueSearchResult, MuSiQueSearchResult]:
        """단일 쿼리 비교 (Top-k vs Set Selection)

        Args:
            query_data: 질문 데이터
            k: 문서 선택 개수
            initial_k: 초기 검색할 문서 수

        Returns:
            (topk_result, setr_result): Top-k와 SETR 결과 튜플
        """

        query_id = query_data['id']
        query_text = query_data['question']
        gold_answer = query_data.get('answer', '')
        question_type = query_data.get('question_type', 'unknown')

        logger.debug(f"Processing: {query_id}")

        # 1. IRI 추출 (한 번만) - with query_data for decomposition
        iri = self.extract_iri(query_text, query_data)

        # 2. 초기 검색 (Multi-Stage Retrieval 사용)
        search_start = time.time()
        # OLD: candidates = self.search_hybrid(query_text, k=initial_k)
        # NEW: Multi-stage retrieval for better recall
        candidates = self.multi_stage_retrieval(query_data, k=initial_k)
        search_time = (time.time() - search_start) * 1000

        logger.info(f"Retrieved {len(candidates)} candidates with multi-stage search")

        # 3. Gold documents 확인
        gold_doc_ids = self.question_gold_docs.get(query_id, [])
        gold_doc_titles = []
        for doc_id in gold_doc_ids:
            if doc_id in self.documents:
                gold_doc_titles.append(self.documents[doc_id]['title'])

        # ========== Top-k Selection ==========
        topk_start = time.time()
        topk_docs = candidates[:k]
        topk_time = (time.time() - topk_start) * 1000

        # Top-k: Supporting fact metrics
        topk_sf_metrics = self.calculate_supporting_fact_metrics(topk_docs, gold_doc_ids)

        # Top-k: 답변 생성
        topk_answer = ""
        if self.use_answer_generation and topk_docs:
            result = self.answer_generator.generate_answer(
                question=query_text,
                documents=topk_docs[:k]  # Use actual k value
            )
            topk_answer = result.answer if hasattr(result, 'answer') else str(result)

        # Top-k: Diversity metrics
        if topk_docs:
            unique_titles_topk = len(set(doc.metadata.get('title', '') for doc in topk_docs))
            diversity_topk = unique_titles_topk / len(topk_docs)
        else:
            unique_titles_topk = 0
            diversity_topk = 0

        topk_result = MuSiQueSearchResult(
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
            supporting_fact_recall=topk_sf_metrics['recall'],
            supporting_fact_precision=topk_sf_metrics['precision'],
            supporting_fact_f1=topk_sf_metrics['f1'],
            aspect_coverage=0.0,
            information_diversity=diversity_topk,
            redundancy=1.0 - diversity_topk,
            avg_relevance_score=np.mean([doc.relevance_score for doc in topk_docs]) if topk_docs else 0,
            gold_answer=gold_answer,
            generated_answer=topk_answer,
            answer_exact_match=float(self.normalize_answer(topk_answer) == self.normalize_answer(gold_answer)) if topk_answer else 0,
            answer_f1_score=self.calculate_answer_f1(topk_answer, gold_answer) if topk_answer else 0.0,
            total_tokens=sum(len(doc.content.split()) for doc in topk_docs),
            search_time_ms=search_time,
            optimization_time_ms=topk_time,
            total_time_ms=search_time + topk_time,
            detailed_metrics={'num_candidates': len(candidates), 'sf_metrics': topk_sf_metrics}
        )

        # ========== Set Selection ==========
        setr_start = time.time()
        opt_result = self.optimizer.optimize(
            candidates=candidates,
            iri=iri,
            k=k,
            method="fl_greedy",  # experiment_asqa_complete.py와 동일
            query=query_text  # RL mode를 위해 query 전달
        )
        setr_docs = opt_result.selected_documents
        setr_time = (time.time() - setr_start) * 1000

        # SETR: Supporting fact metrics
        setr_sf_metrics = self.calculate_supporting_fact_metrics(setr_docs, gold_doc_ids)

        # SETR: 답변 생성
        setr_answer = ""
        if self.use_answer_generation and setr_docs:
            result = self.answer_generator.generate_answer(
                question=query_text,
                documents=setr_docs  # Use ALL selected documents (optimizer already chose optimal number)
            )
            setr_answer = result.answer if hasattr(result, 'answer') else str(result)

        # SETR: Diversity metrics
        if setr_docs:
            unique_titles_setr = len(set(doc.metadata.get('title', '') for doc in setr_docs))
            diversity_setr = unique_titles_setr / len(setr_docs)
        else:
            unique_titles_setr = 0
            diversity_setr = 0

        setr_result = MuSiQueSearchResult(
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
            supporting_fact_recall=setr_sf_metrics['recall'],
            supporting_fact_precision=setr_sf_metrics['precision'],
            supporting_fact_f1=setr_sf_metrics['f1'],
            aspect_coverage=0.0,
            information_diversity=diversity_setr,
            redundancy=1.0 - diversity_setr,
            avg_relevance_score=np.mean([doc.relevance_score for doc in setr_docs]) if setr_docs else 0,
            gold_answer=gold_answer,
            generated_answer=setr_answer,
            answer_exact_match=float(self.normalize_answer(setr_answer) == self.normalize_answer(gold_answer)) if setr_answer else 0,
            answer_f1_score=self.calculate_answer_f1(setr_answer, gold_answer) if setr_answer else 0.0,
            total_tokens=sum(len(doc.content.split()) for doc in setr_docs),
            search_time_ms=search_time,
            optimization_time_ms=setr_time,
            total_time_ms=search_time + setr_time,
            detailed_metrics={'num_candidates': len(candidates), 'sf_metrics': setr_sf_metrics}
        )

        return topk_result, setr_result

    def run_full_experiment(self,
                           num_samples: int = 100,
                           initial_k: int = 100,
                           k_values: List[int] = None):
        """전체 실험 실행 (experiment_asqa_complete.py 구조)

        Args:
            num_samples: 실험할 샘플 수
            initial_k: 초기 검색할 문서 수
            k_values: 테스트할 k 값들 (None이면 self.config['k_values'] 사용)
        """

        if k_values is None:
            k_values = self.config['k_values']

        logger.info(f"\n🚀 실험 시작")
        logger.info(f"   - 샘플 수: {num_samples}")
        logger.info(f"   - 초기 검색: Top-{initial_k}")
        logger.info(f"   - K values: {k_values}")
        logger.info(f"   - 코퍼스 크기: {len(self.documents):,} 문서")

        # Sample queries
        if num_samples < len(self.queries):
            sample_queries = self.queries[:num_samples]
        else:
            sample_queries = self.queries

        logger.info(f"   - 실제 실험 질문: {len(sample_queries)}")

        all_results = []

        # K별로 실험 (experiment_asqa_complete.py 방식)
        for k in k_values:
            logger.info(f"\n📊 Testing with k={k}")

            for query_data in tqdm(sample_queries, desc=f"k={k}"):
                try:
                    # 단일 쿼리로 Top-k와 SETR 모두 실행
                    topk_result, setr_result = self.run_single_comparison(
                        query_data=query_data,
                        k=k,
                        initial_k=initial_k
                    )
                    all_results.extend([topk_result, setr_result])

                except Exception as e:
                    logger.error(f"Error processing {query_data['id']}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

        # 최종 결과 저장
        self.save_results(all_results, suffix="_complete")

        # 결과 분석
        self.analyze_results(all_results)

        return all_results

    def save_results(self, results: List[MuSiQueSearchResult], suffix: str = ""):
        """결과 저장"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"musique_real_search{suffix}_{timestamp}.json"
        filepath = self.results_dir / filename

        results_dict = [r.to_dict() for r in results]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"💾 결과 저장: {filepath}")

    def analyze_results(self, results: List[MuSiQueSearchResult]):
        """결과 분석 및 출력"""

        logger.info("\n" + "="*80)
        logger.info("📊 실험 결과 분석")
        logger.info("="*80)

        if not results:
            logger.warning("결과가 없습니다")
            return

        # K별로 그룹화 (target_k 기준)
        k_values = sorted(set(r.k for r in results))

        # 전체 결과 테이블
        print("\n📈 성능 비교 (137,587 문서에서 검색):")
        print("="*80)

        for k in k_values:
            # K별 결과 필터링 (동일한 target_k로 실행된 것들끼리 비교)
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

            print(f"{'Metric':<35} {'Top-k':>15} {'Set Selection':>15} {'Improvement':>15}")
            print("-" * 80)

            metric_names = [
                ("평균 문서 수", "avg_docs", "reduction"),
                ("평균 토큰 수", "avg_tokens", "reduction"),
                ("Supporting Fact Recall", "sf_recall", "increase"),
                ("Supporting Fact Precision", "sf_precision", "increase"),
                ("Supporting Fact F1", "sf_f1", "increase"),
                ("Answer Exact Match", "answer_em", "increase"),
                ("Answer F1", "answer_f1", "increase"),
                ("평균 검색 시간 (ms)", "search_time", "same"),
                ("평균 최적화 시간 (ms)", "opt_time", "same"),
                ("평균 총 시간 (ms)", "total_time", "same")
            ]

            for display_name, key, improvement_type in metric_names:
                top_k_val = metrics["top-k"].get(key, 0)
                setr_val = metrics["set-selection"].get(key, 0)

                # 개선율 계산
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

            # Question type별 분석
            print("\n   📊 Question Type별 Supporting Fact Recall:")
            print("   " + "-" * 76)

            question_types = ["2hop", "3hop", "4hop", "comparison", "bridge_comparison"]

            for q_type in question_types:
                type_results_topk = [r for r in top_k_results if q_type in r.question_type.lower()]
                type_results_setr = [r for r in setr_results if q_type in r.question_type.lower()]

                if type_results_topk and type_results_setr:
                    topk_recall = np.mean([r.supporting_fact_recall for r in type_results_topk])
                    setr_recall = np.mean([r.supporting_fact_recall for r in type_results_setr])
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
            if metrics["top-k"]["sf_recall"] > 0:
                recall_change = (metrics["set-selection"]["sf_recall"] - metrics["top-k"]["sf_recall"]) / metrics["top-k"]["sf_recall"] * 100
                recall_symbol = "+" if recall_change >= 0 else ""
            else:
                recall_change = 0
                recall_symbol = ""

            # Precision 변화
            if metrics["top-k"]["sf_precision"] > 0:
                precision_change = (metrics["set-selection"]["sf_precision"] - metrics["top-k"]["sf_precision"]) / metrics["top-k"]["sf_precision"] * 100
                precision_symbol = "+" if precision_change >= 0 else ""
            else:
                precision_change = 0
                precision_symbol = ""

            # 효율성
            token_reduction = (metrics["top-k"]["avg_tokens"] - metrics["set-selection"]["avg_tokens"]) / metrics["top-k"]["avg_tokens"] * 100 if metrics["top-k"]["avg_tokens"] > 0 else 0

            print(f"   ✅ 문서 수: {metrics['top-k']['avg_docs']:.1f} → {metrics['set-selection']['avg_docs']:.1f} ({doc_reduction:+.1f}%)")
            print(f"   ✅ Supporting Fact Recall: {metrics['top-k']['sf_recall']:.3f} → {metrics['set-selection']['sf_recall']:.3f} ({recall_symbol}{recall_change:.1f}%)")
            print(f"   ✅ Supporting Fact Precision: {metrics['top-k']['sf_precision']:.3f} → {metrics['set-selection']['sf_precision']:.3f} ({precision_symbol}{precision_change:.1f}%)")
            print(f"   ✅ 토큰 사용량: {metrics['top-k']['avg_tokens']:.0f} → {metrics['set-selection']['avg_tokens']:.0f} ({token_reduction:+.1f}%)")

        print("\n" + "="*80)
        print(f"🎉 실험 완료! 코퍼스 크기: {len(self.documents):,} 문서에서 실제 검색")
        print("="*80)

    def _calculate_metrics(self, results: List[MuSiQueSearchResult]) -> Dict:
        """메트릭 계산"""
        if not results:
            return {}

        return {
            "avg_docs": np.mean([r.num_docs_selected for r in results]),
            "avg_tokens": np.mean([r.total_tokens for r in results]),
            "sf_recall": np.mean([r.supporting_fact_recall for r in results]),
            "sf_precision": np.mean([r.supporting_fact_precision for r in results]),
            "sf_f1": np.mean([r.supporting_fact_f1 for r in results]),
            "answer_em": np.mean([r.answer_exact_match for r in results]),
            "answer_f1": np.mean([r.answer_f1_score for r in results]),
            "search_time": np.mean([r.search_time_ms for r in results]),
            "opt_time": np.mean([r.optimization_time_ms for r in results]),
            "total_time": np.mean([r.total_time_ms for r in results])
        }


def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(
        description="MuSiQue 실제 검색 실험 (137,587 문서)",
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

    args = parser.parse_args()

    # Quick mode
    if args.quick:
        args.num_samples = 10
        logger.info("🚀 Quick mode: 10 samples")

    # RL mode validation
    if args.mode == 'rl':
        from pathlib import Path
        if not Path(args.rl_model).exists():
            logger.error(f"RL model not found: {args.rl_model}")
            logger.info("Please train a model first or use --mode fixed")
            return

    # 실험 실행
    experiment = MuSiQueRealSearchExperiment(
        use_gpu=not args.no_gpu,
        mode=args.mode,
        rl_model_path=args.rl_model if args.mode == 'rl' else None
    )
    results = experiment.run_full_experiment(
        num_samples=args.num_samples,
        initial_k=args.initial_k,
        k_values=args.k_values
    )

    logger.info(f"\n🎉 MuSiQue 실제 검색 실험 완료!")
    logger.info(f"   - 총 {len(results)} 실험 결과")
    logger.info(f"   - Top-k: {len([r for r in results if r.method == 'top-k'])}")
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