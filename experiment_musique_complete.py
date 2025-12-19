#!/usr/bin/env python3
"""
MuSiQue Multi-hop 실험 스크립트
Set Selection vs Top-k 비교 실험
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
class MuSiQueExperimentResult:
    """MuSiQue 실험 결과"""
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
    k: int
    num_docs_selected: int
    selected_doc_ids: List[str]
    supporting_facts: List[str]  # Gold supporting facts

    # Multi-hop 평가
    hop_accuracy: Dict[int, float]  # Hop별 정확도
    chain_completeness: float  # Reasoning chain 완성도
    aspect_coverage: float
    information_diversity: float
    redundancy: float

    # Answer Quality
    gold_answer: str
    generated_answer: str
    answer_f1: float
    answer_em: float
    answer_rouge_l: float

    # Retrieval Quality
    supporting_fact_recall: float  # Supporting facts 재현율
    supporting_fact_precision: float  # Supporting facts 정밀도
    avg_relevance: float

    # Efficiency
    total_tokens: int
    processing_time_ms: float

    # Detailed metrics
    detailed_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class MuSiQueExperiment:
    """MuSiQue Multi-hop 실험"""

    def __init__(self, use_gpu: bool = True):
        """초기화"""
        logger.info("=" * 80)
        logger.info("   MuSiQue Multi-hop Experiment")
        logger.info("=" * 80)

        # 디렉토리 설정
        self.indices_dir = Path("indices") / "musique"
        self.datasets_dir = Path("datasets") / "musique"
        self.results_dir = Path("experiment_results") / "musique"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # GPU 설정
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        logger.info(f"🖥️ Device: {self.device}")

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
        self.iri_extractor = IRI2025Extractor(iri_config)

        # Sentence encoder
        self.encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.encoder.to(self.device)

        # Optimizer
        opt_config = OptimizationConfig()
        # Multi-hop에 맞게 가중치 조정
        opt_config.objective_weights = {
            'coverage': 0.35,  # Hop coverage 중요
            'redundancy': 0.15,  # 중복 최소화
            'history': 0.15,
            'modality': 0.05,  # Text only
            'cost': 0.3  # Token 효율성
        }
        self.optimizer = UnifiedOptimizer(opt_config)

        # Answer generator
        self.answer_generator = GPTAnswerGenerator(
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            use_together=True
        )
        logger.info("✅ Llama-3.1-8B-Instruct-Turbo answer generator initialized (Together AI)")

        logger.info("✅ 모델 초기화 완료")

    def _load_indices(self):
        """인덱스 로드"""
        logger.info("📚 인덱스 로드 중...")

        # BM25 인덱스
        bm25_path = self.indices_dir / "bm25_index.pkl"
        if bm25_path.exists():
            with open(bm25_path, 'rb') as f:
                bm25_data = pickle.load(f)
                self.bm25 = bm25_data['bm25']
                self.tokenized_docs = bm25_data['tokenized_docs']
                self.doc_id_to_idx = bm25_data['doc_id_to_idx']
            logger.info(f"✅ BM25 인덱스 로드: {len(self.tokenized_docs)} 문서")
        else:
            logger.error(f"❌ BM25 인덱스 없음: {bm25_path}")
            raise FileNotFoundError(f"Run setup_musique_indices.py first")

        # FAISS 인덱스
        faiss_path = self.indices_dir / "faiss_index.bin"
        if faiss_path.exists():
            self.faiss_index = faiss.read_index(str(faiss_path))
            logger.info(f"✅ FAISS 인덱스 로드: {self.faiss_index.ntotal} 벡터")
        else:
            logger.error(f"❌ FAISS 인덱스 없음: {faiss_path}")
            raise FileNotFoundError(f"Run setup_musique_indices.py first")

        # 문서 메타데이터
        docs_path = self.indices_dir / "documents.pkl"
        if docs_path.exists():
            with open(docs_path, 'rb') as f:
                docs_data = pickle.load(f)
                self.documents = docs_data['documents']
            logger.info(f"✅ 문서 메타데이터 로드: {len(self.documents)} 문서")
        else:
            logger.error(f"❌ 문서 메타데이터 없음: {docs_path}")
            raise FileNotFoundError(f"Run setup_musique_indices.py first")

    def _load_dataset(self):
        """MuSiQue 데이터셋 로드"""
        logger.info("📊 데이터셋 로드 중...")

        # Dev set 로드
        dev_path = self.datasets_dir / "musique_dev.jsonl"
        if dev_path.exists():
            self.queries = []
            with open(dev_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data = json.loads(line)
                    self.queries.append(data)
            logger.info(f"✅ Dev set 로드: {len(self.queries)} queries")
        else:
            logger.warning(f"⚠️ Dev set 없음: {dev_path}")
            self.queries = []

        # Supporting facts 로드 (있다면)
        support_path = self.datasets_dir / "supporting_paragraphs.jsonl"
        if support_path.exists():
            self.supporting_facts = {}
            with open(support_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data = json.loads(line)
                    self.supporting_facts[data['id']] = data
            logger.info(f"✅ Supporting facts 로드: {len(self.supporting_facts)} entries")

    def search_hybrid(self, query: str, k: int = 100) -> List[Document]:
        """하이브리드 검색 (BM25 + Dense)"""

        # BM25 검색
        query_tokens = word_tokenize(query.lower())
        query_tokens = [t for t in query_tokens if t not in string.punctuation]
        bm25_scores = self.bm25.get_scores(query_tokens)

        # Dense 검색
        query_embedding = self.encoder.encode([query], normalize_embeddings=True)
        dense_scores, dense_indices = self.faiss_index.search(
            query_embedding.astype('float32'), k=min(k*2, len(self.documents))
        )

        # 점수 결합 (Reciprocal Rank Fusion)
        combined_scores = defaultdict(float)

        # BM25 scores
        bm25_top_k = np.argsort(bm25_scores)[-k:][::-1]
        for rank, idx in enumerate(bm25_top_k):
            combined_scores[idx] += 1.0 / (rank + 1)

        # Dense scores
        for rank, idx in enumerate(dense_indices[0]):
            combined_scores[idx] += 1.0 / (rank + 1)

        # Top-k 선택
        sorted_indices = sorted(combined_scores.keys(),
                               key=lambda x: combined_scores[x],
                               reverse=True)[:k]

        # Document 객체 생성
        results = []
        for idx in sorted_indices:
            doc_data = self.documents[idx]
            doc = Document(
                doc_id=doc_data['doc_id'],
                content=doc_data['text'],
                modality=ModalityType.TEXT,
                metadata={
                    'title': doc_data['title'],
                    **doc_data.get('metadata', {})
                },
                relevance_score=float(combined_scores[idx])
            )
            results.append(doc)

        return results

    def extract_iri(self, query: str) -> IRI:
        """IRI 추출 with multi-hop awareness"""
        try:
            # Multi-hop specific prompting
            enhanced_query = f"Multi-hop question requiring step-by-step reasoning: {query}"
            iri = self.iri_extractor.extract_iri(enhanced_query)

            # Multi-hop 질문 특성 강화
            if "when" in query.lower() or "where" in query.lower():
                if "temporal" not in iri.attributes:
                    iri.attributes.append("temporal_reasoning")
            if "which" in query.lower() or "who" in query.lower():
                if "entity_selection" not in iri.operations:
                    iri.operations.append("entity_selection")

            return iri
        except Exception as e:
            logger.warning(f"IRI 추출 실패, fallback 사용: {e}")
            # Fallback IRI
            return IRI(
                entities=query.split()[:5],
                attributes=["multi_hop", "reasoning"],
                operations=["search", "combine"],
                required_modalities=["text"]
            )

    def calculate_hop_accuracy(self, selected_docs: List[Document],
                              query_data: Dict) -> Dict[int, float]:
        """Hop별 정확도 계산"""
        hop_accuracy = {}

        # Supporting facts가 있는 경우
        if 'supporting_facts' in query_data:
            supporting_titles = set()
            for fact in query_data['supporting_facts']:
                if isinstance(fact, list) and len(fact) >= 1:
                    supporting_titles.add(fact[0])  # Title

            # 선택된 문서 제목
            selected_titles = {doc.metadata.get('title', '') for doc in selected_docs}

            # 재현율 계산
            if supporting_titles:
                recall = len(supporting_titles & selected_titles) / len(supporting_titles)
                hop_accuracy[0] = recall

        # Question type별 hop 수
        q_type = query_data.get('question_type', '')
        if '2hop' in q_type:
            hop_accuracy['total_hops'] = 2
        elif '3hop' in q_type:
            hop_accuracy['total_hops'] = 3
        elif '4hop' in q_type:
            hop_accuracy['total_hops'] = 4
        else:
            hop_accuracy['total_hops'] = 2  # Default

        return hop_accuracy

    def run_experiment_single(self, query_data: Dict,
                            method: str = "set-selection") -> MuSiQueExperimentResult:
        """단일 쿼리 실험"""

        query_id = query_data.get('id', 'unknown')
        query_text = query_data['question']
        gold_answer = query_data.get('answer', '')

        logger.debug(f"Processing: {query_id} - {query_text[:50]}...")

        start_time = time.time()

        # 1. IRI 추출
        iri = self.extract_iri(query_text)

        # 2. 초기 검색 (Top-100)
        candidates = self.search_hybrid(query_text, k=100)

        # 3. 문서 선택
        if method == "top-k":
            # Baseline: Top-k
            k = 10  # Standard for multi-hop
            selected_docs = candidates[:k]
        else:
            # Set Selection
            result = self.optimizer.optimize(
                candidates=candidates,
                iri=iri,
                k=None,  # Adaptive k
                method="rigorous_fl"
            )
            selected_docs = result.selected_documents
            k = len(selected_docs)

        # 4. 답변 생성
        result = self.answer_generator.generate_answer(
            question=query_text,
            documents=selected_docs  # Use all selected documents
        )
        generated_answer = result.answer if hasattr(result, 'answer') else str(result)

        # 5. 평가 메트릭 계산
        processing_time = (time.time() - start_time) * 1000

        # Hop accuracy
        hop_accuracy = self.calculate_hop_accuracy(selected_docs, query_data)

        # Supporting fact recall/precision
        sf_recall = 0.0
        sf_precision = 0.0
        if 'supporting_facts' in query_data:
            supporting_titles = set()
            for fact in query_data['supporting_facts']:
                if isinstance(fact, list) and len(fact) >= 1:
                    supporting_titles.add(fact[0])

            selected_titles = {doc.metadata.get('title', '') for doc in selected_docs}

            if supporting_titles:
                sf_recall = len(supporting_titles & selected_titles) / len(supporting_titles)
            if selected_titles:
                sf_precision = len(supporting_titles & selected_titles) / len(selected_titles)

        # Token count
        total_tokens = sum(len(doc.content.split()) for doc in selected_docs)

        # Create result
        result = MuSiQueExperimentResult(
            method=method,
            query_id=query_id,
            query_text=query_text,
            answer=generated_answer,
            question_type=query_data.get('question_type', 'unknown'),
            iri_entities=iri.entities,
            iri_operations=iri.operations,
            iri_attributes=iri.attributes,
            k=k,
            num_docs_selected=len(selected_docs),
            selected_doc_ids=[doc.doc_id for doc in selected_docs],
            supporting_facts=query_data.get('supporting_facts', []),
            hop_accuracy=hop_accuracy,
            chain_completeness=sf_recall,  # Simplified
            aspect_coverage=0.0,  # To be calculated
            information_diversity=0.0,  # To be calculated
            redundancy=0.0,  # To be calculated
            gold_answer=gold_answer,
            generated_answer=generated_answer,
            answer_f1=0.0,  # To be calculated
            answer_em=float(generated_answer.lower().strip() == gold_answer.lower().strip()),
            answer_rouge_l=0.0,  # To be calculated
            supporting_fact_recall=sf_recall,
            supporting_fact_precision=sf_precision,
            avg_relevance=np.mean([doc.relevance_score for doc in selected_docs]),
            total_tokens=total_tokens,
            processing_time_ms=processing_time,
            detailed_metrics={
                'num_candidates': len(candidates),
                'hop_count': hop_accuracy.get('total_hops', 2)
            }
        )

        return result

    def run_full_experiment(self, num_samples: int = 100):
        """전체 실험 실행"""
        logger.info(f"\n🚀 실험 시작: {num_samples} samples")

        results = []

        # Sample queries
        sample_queries = self.queries[:num_samples]

        # Run both methods
        for method in ["top-k", "set-selection"]:
            logger.info(f"\n📊 Method: {method}")

            method_results = []
            for query_data in tqdm(sample_queries, desc=f"{method} 진행"):
                try:
                    result = self.run_experiment_single(query_data, method)
                    method_results.append(result)
                except Exception as e:
                    logger.error(f"Error processing {query_data.get('id')}: {e}")
                    continue

            results.extend(method_results)

            # 중간 결과 저장
            self.save_results(method_results, suffix=f"_{method}")

        # 최종 결과 저장
        self.save_results(results, suffix="_complete")

        # 결과 분석
        self.analyze_results(results)

        return results

    def save_results(self, results: List[MuSiQueExperimentResult], suffix: str = ""):
        """결과 저장"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"musique_results{suffix}_{timestamp}.json"
        filepath = self.results_dir / filename

        results_dict = [r.to_dict() for r in results]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"💾 결과 저장: {filepath}")

    def analyze_results(self, results: List[MuSiQueExperimentResult]):
        """결과 분석 및 출력"""
        logger.info("\n" + "="*80)
        logger.info("📊 실험 결과 분석")
        logger.info("="*80)

        # Method별 그룹화
        top_k_results = [r for r in results if r.method == "top-k"]
        setr_results = [r for r in results if r.method == "set-selection"]

        # 비교 분석
        metrics = {
            "top-k": self._calculate_metrics(top_k_results),
            "set-selection": self._calculate_metrics(setr_results)
        }

        # 결과 테이블 출력
        print("\n📈 성능 비교:")
        print("-" * 60)
        print(f"{'Metric':<30} {'Top-k':>12} {'Set Selection':>15}")
        print("-" * 60)

        metric_names = [
            ("평균 문서 수", "avg_docs"),
            ("평균 토큰 수", "avg_tokens"),
            ("Supporting Fact Recall", "sf_recall"),
            ("Supporting Fact Precision", "sf_precision"),
            ("Answer EM", "answer_em"),
            ("평균 처리 시간 (ms)", "avg_time")
        ]

        for display_name, key in metric_names:
            top_k_val = metrics["top-k"].get(key, 0)
            setr_val = metrics["set-selection"].get(key, 0)

            # 개선율 계산
            if key in ["avg_docs", "avg_tokens", "avg_time"] and top_k_val > 0:
                improvement = (top_k_val - setr_val) / top_k_val * 100
                print(f"{display_name:<30} {top_k_val:>12.2f} {setr_val:>12.2f} (-{improvement:.1f}%)")
            else:
                print(f"{display_name:<30} {top_k_val:>12.3f} {setr_val:>12.3f}")

        # Question type별 분석
        print("\n📊 Question Type별 성능:")
        print("-" * 60)

        for q_type in ["2hop", "3hop", "4hop", "comparison"]:
            type_results_topk = [r for r in top_k_results if q_type in r.question_type]
            type_results_setr = [r for r in setr_results if q_type in r.question_type]

            if type_results_topk and type_results_setr:
                topk_recall = np.mean([r.supporting_fact_recall for r in type_results_topk])
                setr_recall = np.mean([r.supporting_fact_recall for r in type_results_setr])
                topk_docs = np.mean([r.num_docs_selected for r in type_results_topk])
                setr_docs = np.mean([r.num_docs_selected for r in type_results_setr])

                print(f"{q_type:15} Recall: {topk_recall:.3f} → {setr_recall:.3f} | "
                      f"Docs: {topk_docs:.1f} → {setr_docs:.1f}")

        print("\n✅ 분석 완료")

    def _calculate_metrics(self, results: List[MuSiQueExperimentResult]) -> Dict:
        """메트릭 계산"""
        if not results:
            return {}

        return {
            "avg_docs": np.mean([r.num_docs_selected for r in results]),
            "avg_tokens": np.mean([r.total_tokens for r in results]),
            "sf_recall": np.mean([r.supporting_fact_recall for r in results]),
            "sf_precision": np.mean([r.supporting_fact_precision for r in results]),
            "answer_em": np.mean([r.answer_em for r in results]),
            "avg_time": np.mean([r.processing_time_ms for r in results])
        }


def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description="MuSiQue Multi-hop 실험")
    parser.add_argument("--num_samples", type=int, default=100,
                       help="실험할 샘플 수")
    parser.add_argument("--no_gpu", action="store_true",
                       help="GPU 사용 안 함")

    args = parser.parse_args()

    # 실험 실행
    experiment = MuSiQueExperiment(use_gpu=not args.no_gpu)
    results = experiment.run_full_experiment(num_samples=args.num_samples)

    logger.info("\n🎉 MuSiQue 실험 완료!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n⚠️ 실험 중단됨")
    except Exception as e:
        logger.error(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()