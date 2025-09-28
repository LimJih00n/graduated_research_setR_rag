#!/usr/bin/env python3
"""
SETR 논문 재현 실험: 청크 임베딩 지원 버전
Hugging Face에서 다운로드한 사전 임베딩 데이터 활용
"""

import os
import json
import time
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict

try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)

# 청크 검색 모듈 임포트
from chunked_search import ChunkedEmbeddingSearcher, SearchResult

from src.data_structures import Document, IRI, ModalityType
from src.data_loaders import UnifiedDataManager
from src.iri_query_builder import IRIQueryBuilder
from src.config import RetrieverConfig, OptimizationConfig, IRIConfig
from src.retriever_enhanced import EnhancedHybridRetriever
from src.unified_optimizer import UnifiedOptimizer
from src.iri_extractor_2025 import IRI2025Extractor


@dataclass
class ExperimentResult:
    """실험 결과 저장용 데이터 클래스"""
    method: str
    dataset: str
    query_id: str
    query_text: str

    # 검색 결과
    retrieved_docs: int
    avg_relevance_score: float
    diversity_score: float
    coverage_score: float

    # 효율성 메트릭
    processing_time_ms: float
    token_count: int
    avg_doc_length: float

    # 모달리티 균형
    text_docs: int
    image_docs: int
    chart_docs: int

    # 상세 메트릭 (SETR 논문 스타일)
    detailed_metrics: Dict[str, Any] = None

    def __post_init__(self):
        if self.detailed_metrics is None:
            self.detailed_metrics = {}

    def to_dict(self):
        return asdict(self)


class ChunkedCorpusManager:
    """청크로 저장된 임베딩 코퍼스 관리"""

    def __init__(self, index_path: Path, model_name: str = None):
        """
        Args:
            index_path: master_index.json 경로
            model_name: 사용할 임베딩 모델 이름
        """
        self.searcher = ChunkedEmbeddingSearcher(index_path, model_name)
        self.encoder_model = None

    def set_encoder(self, encoder_model):
        """텍스트 인코더 모델 설정"""
        self.encoder_model = encoder_model

    def search_text(self, query_text: str, top_k: int = 10) -> List[Document]:
        """텍스트 쿼리로 검색하여 Document 객체 반환"""
        if self.encoder_model is None:
            raise ValueError("인코더 모델이 설정되지 않았습니다. set_encoder()를 먼저 호출하세요.")

        # 청크 검색 실행
        results = self.searcher.search_with_text_query(
            query_text,
            self.encoder_model,
            top_k
        )

        # SearchResult를 Document로 변환
        documents = []
        for result in results:
            doc = Document(
                text=result.text,
                doc_id=result.metadata.get('id', f"chunk_{result.chunk_idx}_{result.doc_idx}"),
                metadata={
                    **result.metadata,
                    'relevance_score': result.score,
                    'chunk_idx': result.chunk_idx,
                    'doc_idx': result.doc_idx
                }
            )
            documents.append(doc)

        return documents

    def search_embedding(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Document]:
        """임베딩으로 직접 검색"""
        results = self.searcher.search(query_embedding, top_k)

        # SearchResult를 Document로 변환
        documents = []
        for result in results:
            doc = Document(
                text=result.text,
                doc_id=result.metadata.get('id', f"chunk_{result.chunk_idx}_{result.doc_idx}"),
                metadata={
                    **result.metadata,
                    'relevance_score': result.score,
                    'chunk_idx': result.chunk_idx,
                    'doc_idx': result.doc_idx
                }
            )
            documents.append(doc)

        return documents


class SETRExperimentChunked:
    """청크 임베딩을 활용한 SETR 비교 실험"""

    def __init__(self, use_chunked_corpus: bool = True):
        """
        Args:
            use_chunked_corpus: True면 청크 임베딩 사용, False면 기존 방식
        """
        logger.info("🔬 SETR 비교 실험 시작 (청크 임베딩 지원)")

        self.use_chunked_corpus = use_chunked_corpus

        # 설정 로드
        self.retriever_config = RetrieverConfig()
        self.optimizer_config = OptimizationConfig()

        # 실제 검색 시스템 초기화
        self.retriever = EnhancedHybridRetriever(self.retriever_config)
        self.optimizer = UnifiedOptimizer(self.optimizer_config)

        # 데이터 매니저 초기화
        self.data_manager = UnifiedDataManager()

        # IRI 시스템 초기화
        self.iri_builder = IRIQueryBuilder()

        # 실험 설정
        self.experiment_config = {
            "top_k_values": [5, 10, 20, 50],
            "optimization_methods": ["setr", "top_k", "mmr", "diverse"],
            "datasets": ["hotpot_dev", "qrecc"],
            "num_queries": 100,
            "num_samples_per_dataset": 50,
            "wikipedia_corpus_size": 100000,
            "use_chunked_corpus": use_chunked_corpus
        }

        # 결과 저장
        self.results = []
        self.use_mock_documents = False

        # 테스트 쿼리들 로드
        self.test_queries = {}

        # 청크 코퍼스 매니저 초기화
        self.corpus_manager = None
        if use_chunked_corpus:
            self._setup_chunked_corpus()
        else:
            self._setup_document_corpus()

    def _setup_chunked_corpus(self):
        """청크로 저장된 임베딩 코퍼스 설정"""
        logger.info("📚 청크 임베딩 코퍼스 설정 중...")

        # 사용 가능한 청크 인덱스 찾기
        corpus_dirs = [
            Path("corpus_cache/precomputed_embeddings/cohere_chunked"),
            Path("corpus_cache/precomputed_embeddings/supabase_chunked"),
        ]

        index_file = None
        for corpus_dir in corpus_dirs:
            master_index = corpus_dir / "master_index.json"
            if master_index.exists():
                index_file = master_index
                logger.info(f"✅ 청크 인덱스 발견: {index_file}")
                break

        if not index_file:
            logger.warning("⚠️ 청크 임베딩 인덱스를 찾을 수 없습니다.")
            logger.info("대신 기존 방식으로 전환합니다.")
            self.use_chunked_corpus = False
            self._setup_document_corpus()
            return

        # 청크 매니저 초기화
        try:
            self.corpus_manager = ChunkedCorpusManager(index_file)

            # 인코더 모델 설정 (필요한 경우)
            try:
                from sentence_transformers import SentenceTransformer
                model_name = "all-MiniLM-L6-v2"  # 또는 다른 모델
                encoder = SentenceTransformer(model_name)
                self.corpus_manager.set_encoder(encoder)
                logger.info(f"✅ 인코더 모델 로드: {model_name}")
            except ImportError:
                logger.warning("sentence-transformers 없음, 임베딩 검색만 가능")

            logger.info("✅ 청크 임베딩 코퍼스 준비 완료")

        except Exception as e:
            logger.error(f"청크 코퍼스 초기화 실패: {e}")
            self.use_chunked_corpus = False
            self._setup_document_corpus()

    def _setup_document_corpus(self):
        """기존 방식의 문서 코퍼스 설정 (TSV 파일)"""
        logger.info("📚 기존 방식 문서 말뭉치 설정 중...")
        # 기존 experiment_setr_comparison.py의 _setup_document_corpus 로직
        # ... (기존 코드와 동일)
        pass

    def run_retrieval_experiment(self, query: str, method: str = "setr", top_k: int = 10, query_data: Dict[str, Any] = None) -> ExperimentResult:
        """단일 쿼리에 대한 검색 실험 실행"""

        start_time = time.time()

        # 검색 실행
        if self.use_chunked_corpus and self.corpus_manager:
            # 청크 코퍼스에서 검색
            retrieved_docs = self._retrieve_from_chunks(query, method, top_k)
        else:
            # 기존 방식으로 검색
            retrieved_docs = self._retrieve_standard(query, method, top_k)

        processing_time = (time.time() - start_time) * 1000  # ms

        # 메트릭 계산 (gold_answer 포함)
        metrics = self._calculate_metrics(retrieved_docs, query, query_data)

        # 결과 생성
        result = ExperimentResult(
            method=method,
            dataset=query_data.get('dataset', "chunked_corpus" if self.use_chunked_corpus else "standard_corpus") if query_data else "unknown",
            query_id=query_data.get('id', f"q_{hash(query) % 10000}") if query_data else f"q_{hash(query) % 10000}",
            query_text=query,
            retrieved_docs=len(retrieved_docs),
            avg_relevance_score=metrics['avg_relevance'],
            diversity_score=metrics['diversity'],
            coverage_score=metrics['coverage'],
            processing_time_ms=processing_time,
            token_count=sum(len(doc.text.split()) for doc in retrieved_docs),
            avg_doc_length=np.mean([len(doc.text) for doc in retrieved_docs]) if retrieved_docs else 0,
            text_docs=len(retrieved_docs),  # 간단화
            image_docs=0,
            chart_docs=0,
            detailed_metrics=metrics
        )

        return result

    def _retrieve_from_chunks(self, query: str, method: str, top_k: int) -> List[Document]:
        """청크 코퍼스에서 문서 검색"""

        if method == "top_k":
            # 단순 top-k 검색 (기준선)
            documents = self.corpus_manager.search_text(query, top_k)
            logger.info(f"  Top-k: {len(documents)}개 문서 검색")

        elif method == "set_selection" or method == "setr":
            # Set Selection with Facility Location
            # 1단계: 후보 풀 확보 (k의 5배)
            candidate_size = min(top_k * 5, 100)  # 최대 100개로 제한
            candidates = self.corpus_manager.search_text(query, candidate_size)
            logger.info(f"  Set Selection: {len(candidates)}개 후보에서 선택")

            # 2단계: Facility Location으로 최적 집합 선택
            documents = self._apply_fl_set_selection(candidates, query, top_k)

        elif method == "mmr":
            # MMR (Maximal Marginal Relevance)
            candidates = self.corpus_manager.search_text(query, top_k * 3)
            documents = self._apply_mmr(candidates, query, top_k)

        elif method == "diverse":
            # 다양성 중심 검색
            candidates = self.corpus_manager.search_text(query, top_k * 3)
            documents = self._apply_diversity(candidates, top_k)

        else:
            documents = self.corpus_manager.search_text(query, top_k)

        return documents

    def _retrieve_standard(self, query: str, method: str, top_k: int) -> List[Document]:
        """기존 방식으로 문서 검색"""
        # 기존 experiment_setr_comparison.py의 검색 로직
        # IRI 생성 및 retriever.retrieve() 호출
        iri = self.iri_builder.build_from_text(query)
        documents = self.retriever.retrieve(iri, top_k=top_k)
        return documents

    def _apply_fl_set_selection(self, candidates: List[Document], query: str, top_k: int) -> List[Document]:
        """Facility Location 기반 Set Selection (SETR 논문 방식)"""
        if len(candidates) <= top_k:
            return candidates

        # UnifiedOptimizer가 이미 초기화되어 있으면 사용, 없으면 생성
        if not hasattr(self, 'optimizer') or self.optimizer is None:
            try:
                from src.unified_optimizer import UnifiedOptimizer
                from src.config import OptimizationConfig

                opt_config = OptimizationConfig()
                self.optimizer = UnifiedOptimizer(opt_config)
                logger.info("✅ UnifiedOptimizer 초기화 완료")
            except Exception as e:
                logger.warning(f"UnifiedOptimizer 초기화 실패: {e}")
                # Fallback to simple greedy selection
                return self._simple_set_selection(candidates, query, top_k)

        # IRI 생성
        try:
            iri = self.iri_builder.build_from_text(query)

            # Facility Location으로 최적 집합 선택
            result = self.optimizer.optimize(
                candidates=candidates,
                iri=iri,
                k=top_k,
                method="fl_rigorous"  # 수학적으로 엄격한 FL 사용
            )

            selected_docs = result.selected_documents

            # 메트릭 로깅
            logger.debug(f"  FL Score: {result.objective_score:.3f}")
            logger.debug(f"  Component Scores: {result.component_scores}")

            return selected_docs

        except Exception as e:
            logger.warning(f"FL Set Selection 실패: {e}")
            # Fallback to simple selection
            return self._simple_set_selection(candidates, query, top_k)

    def _simple_set_selection(self, candidates: List[Document], query: str, top_k: int) -> List[Document]:
        """간단한 그리디 집합 선택 (fallback)"""
        if len(candidates) <= top_k:
            return candidates

        selected = []
        remaining = candidates.copy()

        # 첫 번째 문서는 가장 관련성 높은 것 선택
        selected.append(remaining.pop(0))

        # 나머지는 다양성과 관련성의 균형으로 선택
        while len(selected) < top_k and remaining:
            best_score = -1
            best_idx = -1

            for i, doc in enumerate(remaining):
                # 관련성 점수
                relevance = doc.metadata.get('relevance_score', 0.5)

                # 기존 선택된 문서들과의 다양성
                diversity = 1.0
                for sel_doc in selected:
                    words1 = set(doc.text.lower().split()[:50])
                    words2 = set(sel_doc.text.lower().split()[:50])
                    if words1 and words2:
                        jaccard = len(words1 & words2) / len(words1 | words2)
                        diversity *= (1 - jaccard)

                # 종합 점수
                score = 0.7 * relevance + 0.3 * diversity

                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx >= 0:
                selected.append(remaining.pop(best_idx))

        return selected

    def _apply_mmr(self, candidates: List[Document], query: str, top_k: int, lambda_param: float = 0.5) -> List[Document]:
        """Maximal Marginal Relevance 적용"""
        if len(candidates) <= top_k:
            return candidates

        selected = []
        remaining = candidates.copy()

        # 첫 문서 선택
        selected.append(remaining.pop(0))

        while len(selected) < top_k and remaining:
            best_score = -1
            best_idx = -1

            for i, doc in enumerate(remaining):
                relevance = doc.metadata.get('relevance_score', 0.5)

                # 기존 선택 문서들과의 최대 유사도
                max_sim = 0
                for sel_doc in selected:
                    words1 = set(doc.text.lower().split()[:50])
                    words2 = set(sel_doc.text.lower().split()[:50])
                    if words1 and words2:
                        sim = len(words1 & words2) / len(words1 | words2)
                        max_sim = max(max_sim, sim)

                # MMR 점수
                mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            if best_idx >= 0:
                selected.append(remaining.pop(best_idx))

        return selected

    def _apply_diversity(self, candidates: List[Document], top_k: int) -> List[Document]:
        """다양성 중심 선택"""
        if len(candidates) <= top_k:
            return candidates

        # 클러스터링 기반 선택 (간단 버전)
        selected = []
        remaining = candidates.copy()

        # 균등 간격으로 선택
        step = len(remaining) // top_k
        for i in range(0, min(len(remaining), top_k * step), max(1, step)):
            if len(selected) < top_k and i < len(remaining):
                selected.append(remaining[i])

        return selected[:top_k]

    def load_test_queries(self) -> Dict[str, List[Dict]]:
        """실제 평가 데이터셋에서 테스트 쿼리 로드"""
        queries = {}

        # 1. HotpotQA Dev 데이터 로드
        try:
            logger.info("HotpotQA dev 데이터 로드 중...")
            hotpot_dev_file = Path("datasets/evaluation/hotpot_dev.json")

            if hotpot_dev_file.exists():
                with open(hotpot_dev_file, 'r', encoding='utf-8') as f:
                    dev_data = json.load(f)

                dev_queries = []
                max_samples = self.experiment_config.get("num_samples_per_dataset", 50)
                for i, item in enumerate(dev_data[:min(100, max_samples)]):
                    dev_queries.append({
                        "id": f"hotpot_dev_{item.get('_id', i)}",
                        "text": item["question"],
                        "type": "multihop_evaluation",
                        "gold_answer": item.get("answer", ""),
                        "level": item.get("level", "medium"),
                        "supporting_facts": item.get("supporting_facts", [])
                    })

                queries["hotpot_dev"] = dev_queries
                logger.info(f"✅ HotpotQA dev 쿼리 로드: {len(dev_queries)}개")
            else:
                logger.warning(f"HotpotQA dev 파일이 없습니다: {hotpot_dev_file}")

        except Exception as e:
            logger.error(f"HotpotQA dev 로드 실패: {e}")

        # 2. QReCC 데이터 로드
        try:
            logger.info("QReCC 데이터 로드 중...")
            qrecc_file = Path("datasets/qrecc/qrecc_test.json")

            if qrecc_file.exists():
                with open(qrecc_file, 'r', encoding='utf-8') as f:
                    qrecc_data = json.load(f)

                qrecc_queries = []
                max_samples = self.experiment_config.get("num_samples_per_dataset", 50)
                for i, item in enumerate(qrecc_data[:min(50, max_samples)]):
                    qrecc_queries.append({
                        "id": f"qrecc_{item.get('Conversation_no', i)}_{item.get('Turn_no', 0)}",
                        "text": item.get("Question", ""),
                        "type": "conversational",
                        "gold_answer": item.get("Answer", ""),
                        "context": item.get("Context", []),
                        "rewrite": item.get("Rewrite", "")
                    })

                queries["qrecc"] = qrecc_queries
                logger.info(f"✅ QReCC 쿼리 로드: {len(qrecc_queries)}개")
            else:
                logger.warning(f"QReCC 파일이 없습니다: {qrecc_file}")

        except Exception as e:
            logger.error(f"QReCC 로드 실패: {e}")

        # 3. Fallback: 하드코딩된 샘플 쿼리
        if not queries:
            logger.warning("실제 데이터셋 파일 로드 실패, 기본 테스트 쿼리를 사용합니다.")
            queries["default"] = [
                {"id": "test_001", "text": "What is artificial intelligence?", "type": "simple", "gold_answer": ""},
                {"id": "test_002", "text": "How does photosynthesis work?", "type": "simple", "gold_answer": ""},
                {"id": "test_003", "text": "Who invented the telephone?", "type": "simple", "gold_answer": "Alexander Graham Bell"},
                {"id": "test_004", "text": "What causes earthquakes?", "type": "simple", "gold_answer": ""},
                {"id": "test_005", "text": "How do vaccines work?", "type": "simple", "gold_answer": ""},
            ]

        total_queries = sum(len(v) for v in queries.values())
        logger.info(f"📊 총 로드된 테스트 쿼리: {total_queries}개")

        return queries

    def _calculate_metrics(self, documents: List[Document], query: str, query_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """검색 결과 메트릭 계산 (gold_answer 활용)"""

        if not documents:
            return {
                'avg_relevance': 0.0,
                'diversity': 0.0,
                'coverage': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'answer_coverage': 0.0,
                'answer_f1': 0.0
            }

        # 평균 관련성
        relevances = [doc.metadata.get('relevance_score', 0.5) for doc in documents]
        avg_relevance = np.mean(relevances) if relevances else 0.0

        # 다양성 (페어와이즈 비유사도)
        diversity_scores = []
        for i in range(len(documents)):
            for j in range(i+1, len(documents)):
                words1 = set(documents[i].text.lower().split()[:50])
                words2 = set(documents[j].text.lower().split()[:50])
                if words1 and words2:
                    jaccard = len(words1 & words2) / len(words1 | words2)
                    diversity_scores.append(1 - jaccard)

        diversity = np.mean(diversity_scores) if diversity_scores else 0.0

        # 커버리지 (쿼리 단어 포함 비율)
        query_words = set(query.lower().split())
        covered_words = set()
        for doc in documents:
            doc_words = set(doc.text.lower().split())
            covered_words.update(query_words & doc_words)

        coverage = len(covered_words) / len(query_words) if query_words else 0.0

        # Gold answer 기반 평가 추가
        answer_coverage = 0.0
        answer_f1 = 0.0

        if query_data and query_data.get('gold_answer'):
            gold_answer = query_data['gold_answer'].lower().strip()
            if gold_answer and len(gold_answer) > 2:
                gold_words = set(gold_answer.split())
                total_doc_text = ' '.join([doc.text.lower() for doc in documents])

                # Answer coverage: 정답 단어들이 문서에 포함되어 있는지
                found_words = set()
                for word in gold_words:
                    if word in total_doc_text:
                        found_words.add(word)

                answer_coverage = len(found_words) / len(gold_words) if gold_words else 0.0

                # 간단한 F1 추정 (정확한 F1은 생성된 답변과 비교해야 하지만, 여기서는 근사치)
                if answer_coverage > 0:
                    # 문서에 정답이 포함되어 있으면 높은 F1 가능성
                    answer_f1 = answer_coverage * avg_relevance

                logger.debug(f"Gold answer evaluation: coverage={answer_coverage:.2f}, F1={answer_f1:.2f}")

        return {
            'avg_relevance': float(avg_relevance),
            'diversity': float(diversity),
            'coverage': float(coverage),
            'precision': float(avg_relevance),  # 간단화
            'recall': float(coverage),  # 간단화
            'answer_coverage': float(answer_coverage),
            'answer_f1': float(answer_f1)
        }

    def run_full_experiment(self):
        """전체 실험 실행 (실제 데이터셋 사용)"""
        logger.info("🚀 전체 실험 시작")
        logger.info("📊 비교: Top-k vs Set Selection")

        # 실제 평가 데이터셋 로드
        if not self.test_queries:
            self.test_queries = self.load_test_queries()

        if not self.test_queries:
            logger.error("테스트 쿼리를 로드할 수 없습니다.")
            return []

        results = []

        # 핵심 비교: top-k vs set_selection
        comparison_methods = ["top_k", "set_selection"]
        k_values = [5, 10, 20]

        # 각 데이터셋별로 실험
        for dataset_name, dataset_queries in self.test_queries.items():
            logger.info(f"\n\n{'='*60}")
            logger.info(f"📚 데이터셋: {dataset_name}")
            logger.info(f"📝 쿼리 수: {len(dataset_queries)}개")
            logger.info(f"{'='*60}")

            # 데이터셋에서 샘플 쿼리 선택 (최대 10개)
            sample_queries = dataset_queries[:min(10, len(dataset_queries))]

            for query_idx, query_data in enumerate(sample_queries, 1):
                query_text = query_data['text']
                logger.info(f"\n[{query_idx}/{len(sample_queries)}] 쿼리: {query_text[:50]}...")

                if query_data.get('gold_answer'):
                    logger.info(f"  정답: {query_data['gold_answer'][:50]}...")

                # 쿼리 데이터에 데이터셋 이름 추가
                query_data['dataset'] = dataset_name

                for method in comparison_methods:
                    for k in k_values:
                        logger.info(f"  실행중: {method} (k={k})")
                        result = self.run_retrieval_experiment(
                            query_text,
                            method,
                            k,
                            query_data
                        )
                        results.append(result)

                        # 결과 즉시 출력
                        logger.info(f"    ✓ {method:15} k={k:2}: "
                                  f"관련성={result.avg_relevance_score:.3f}, "
                                  f"다양성={result.diversity_score:.3f}, "
                                  f"커버리지={result.coverage_score:.3f}")

                        # Gold answer 기반 메트릭 출력 (있는 경우)
                        if result.detailed_metrics and result.detailed_metrics.get('answer_coverage', 0) > 0:
                            logger.info(f"    📌 정답 평가: "
                                      f"답변커버리지={result.detailed_metrics['answer_coverage']:.3f}, "
                                      f"F1={result.detailed_metrics['answer_f1']:.3f}")

        # MMR과 Diverse 방법도 일부 테스트
        logger.info("\n추가 방법 테스트 (MMR, Diverse)...")
        for dataset_name, dataset_queries in self.test_queries.items():
            if dataset_queries:
                # 각 데이터셋에서 2개씩만
                for query_data in dataset_queries[:2]:
                    query_text = query_data['text']
                    query_data['dataset'] = dataset_name

                    for method in ["mmr", "diverse"]:
                        result = self.run_retrieval_experiment(
                            query_text,
                            method,
                            10,
                            query_data
                        )
                        results.append(result)

        # 결과 저장 및 분석
        self._save_results(results)
        self._print_comparison_analysis(results)

        return results

    def _save_results(self, results: List[ExperimentResult]):
        """실험 결과 저장"""
        output_dir = Path("experiment_results")
        output_dir.mkdir(exist_ok=True)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        corpus_type = "chunked" if self.use_chunked_corpus else "standard"

        # JSON 저장
        output_file = output_dir / f"setr_experiment_{corpus_type}_{timestamp}.json"

        results_dict = {
            'config': self.experiment_config,
            'corpus_type': corpus_type,
            'results': [r.to_dict() for r in results]
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"✅ 결과 저장: {output_file}")

        # 요약 통계
        self._print_summary(results)

    def _print_summary(self, results: List[ExperimentResult]):
        """결과 요약 출력"""
        print("\n" + "="*80)
        print("실험 결과 요약")
        print("="*80)

        # 메서드별 평균
        from collections import defaultdict
        method_metrics = defaultdict(list)

        for r in results:
            method_metrics[r.method].append({
                'relevance': r.avg_relevance_score,
                'diversity': r.diversity_score,
                'coverage': r.coverage_score,
                'time': r.processing_time_ms
            })

        for method, metrics in method_metrics.items():
            avg_rel = np.mean([m['relevance'] for m in metrics])
            avg_div = np.mean([m['diversity'] for m in metrics])
            avg_cov = np.mean([m['coverage'] for m in metrics])
            avg_time = np.mean([m['time'] for m in metrics])

            print(f"\n{method.upper()}:")
            print(f"  평균 관련성: {avg_rel:.3f}")
            print(f"  평균 다양성: {avg_div:.3f}")
            print(f"  평균 커버리지: {avg_cov:.3f}")
            print(f"  평균 처리시간: {avg_time:.1f}ms")

    def _print_comparison_analysis(self, results: List[ExperimentResult]):
        """Top-k vs Set Selection 상세 비교 분석 (데이터셋별)"""
        print("\n" + "="*80)
        print("🔬 Top-k vs Set Selection 비교 분석")
        print("="*80)

        # 데이터셋별로 결과 그룹화
        from collections import defaultdict
        dataset_results = defaultdict(list)
        for r in results:
            dataset_results[r.dataset].append(r)

        # 각 데이터셋별로 분석
        for dataset_name, dataset_res in dataset_results.items():
            print(f"\n📚 데이터셋: {dataset_name}")
            print("-" * 60)

            # 해당 데이터셋의 메서드별 결과 분리
            top_k_results = [r for r in dataset_res if r.method == "top_k"]
            set_sel_results = [r for r in dataset_res if r.method in ["set_selection", "setr"]]

            if not top_k_results or not set_sel_results:
                print(f"  {dataset_name}: 비교할 수 있는 충분한 데이터가 없습니다.")
                continue

            # k값별 비교
            k_values = sorted(set([r.retrieved_docs for r in top_k_results]))

            print(f"\n  📊 k값별 성능 비교:")
            print(f"  {'k값':<5} | {'메트릭':<10} | {'Top-k':<12} | {'Set Selection':<12} | {'개선율':<10}")
            print("  " + "-" * 58)

        for k in k_values:
            tk_k = [r for r in top_k_results if r.retrieved_docs == k]
            ss_k = [r for r in set_sel_results if r.retrieved_docs == k]

            if tk_k and ss_k:
                # 평균 계산
                tk_rel = np.mean([r.avg_relevance_score for r in tk_k])
                ss_rel = np.mean([r.avg_relevance_score for r in ss_k])
                rel_improve = ((ss_rel - tk_rel) / tk_rel * 100) if tk_rel > 0 else 0

                tk_div = np.mean([r.diversity_score for r in tk_k])
                ss_div = np.mean([r.diversity_score for r in ss_k])
                div_improve = ((ss_div - tk_div) / tk_div * 100) if tk_div > 0 else 0

                tk_cov = np.mean([r.coverage_score for r in tk_k])
                ss_cov = np.mean([r.coverage_score for r in ss_k])
                cov_improve = ((ss_cov - tk_cov) / tk_cov * 100) if tk_cov > 0 else 0

                print(f"  {k:<5} | {'관련성':<10} | {tk_rel:<12.3f} | {ss_rel:<12.3f} | {rel_improve:+9.1f}%")
                print(f"  {'':<5} | {'다양성':<10} | {tk_div:<12.3f} | {ss_div:<12.3f} | {div_improve:+9.1f}%")
                print(f"  {'':<5} | {'커버리지':<10} | {tk_cov:<12.3f} | {ss_cov:<12.3f} | {cov_improve:+9.1f}%")

                # Gold answer 메트릭이 있으면 추가 출력
                tk_ans_cov = np.mean([r.detailed_metrics.get('answer_coverage', 0) for r in tk_k if r.detailed_metrics])
                ss_ans_cov = np.mean([r.detailed_metrics.get('answer_coverage', 0) for r in ss_k if r.detailed_metrics])
                if tk_ans_cov > 0 or ss_ans_cov > 0:
                    ans_improve = ((ss_ans_cov - tk_ans_cov) / tk_ans_cov * 100) if tk_ans_cov > 0 else 0
                    print(f"  {'':<5} | {'정답커버리지':<10} | {tk_ans_cov:<12.3f} | {ss_ans_cov:<12.3f} | {ans_improve:+9.1f}%")

                print("  " + "-" * 58)

        # 전체 요약
        print("\n📈 전체 성능 요약:")

        overall_tk_rel = np.mean([r.avg_relevance_score for r in top_k_results])
        overall_ss_rel = np.mean([r.avg_relevance_score for r in set_sel_results])

        overall_tk_div = np.mean([r.diversity_score for r in top_k_results])
        overall_ss_div = np.mean([r.diversity_score for r in set_sel_results])

        overall_tk_time = np.mean([r.processing_time_ms for r in top_k_results])
        overall_ss_time = np.mean([r.processing_time_ms for r in set_sel_results])

        print(f"Top-k:")
        print(f"  - 평균 관련성: {overall_tk_rel:.3f}")
        print(f"  - 평균 다양성: {overall_tk_div:.3f}")
        print(f"  - 평균 처리시간: {overall_tk_time:.1f}ms")

        print(f"\nSet Selection:")
        print(f"  - 평균 관련성: {overall_ss_rel:.3f}")
        print(f"  - 평균 다양성: {overall_ss_div:.3f}")
        print(f"  - 평균 처리시간: {overall_ss_time:.1f}ms")

        print(f"\n🎯 결론:")
        if overall_ss_div > overall_tk_div * 1.1:
            print("✅ Set Selection이 다양성 측면에서 우수 (10% 이상 개선)")
        if overall_ss_rel > overall_tk_rel * 1.05:
            print("✅ Set Selection이 관련성 측면에서도 개선")
        if overall_ss_time < overall_tk_time * 2:
            print("✅ Set Selection의 추가 처리시간이 합리적 수준")

        print("\n" + "="*80)


def main():
    """메인 실행 함수"""
    import argparse

    parser = argparse.ArgumentParser(description='SETR 실험 - 청크 임베딩 지원')
    parser.add_argument('--use-chunks', action='store_true',
                       help='청크 임베딩 사용 (Hugging Face 데이터)')
    parser.add_argument('--test', action='store_true',
                       help='간단한 테스트만 실행')

    args = parser.parse_args()

    # 실험 실행
    experiment = SETRExperimentChunked(use_chunked_corpus=args.use_chunks)

    if args.test:
        # 단일 테스트
        result = experiment.run_retrieval_experiment(
            "What is machine learning?",
            method="setr",
            top_k=10
        )
        print(f"\n테스트 결과:")
        print(f"  관련성: {result.avg_relevance_score:.3f}")
        print(f"  다양성: {result.diversity_score:.3f}")
        print(f"  처리시간: {result.processing_time_ms:.1f}ms")
    else:
        # 전체 실험
        experiment.run_full_experiment()


if __name__ == "__main__":
    main()