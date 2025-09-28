#!/usr/bin/env python3
"""
청크로 분할 저장된 임베딩에서 검색하는 모듈
메모리 효율적으로 대용량 임베딩 검색 지원
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import heapq
from dataclasses import dataclass
import gc
import time
import sys
import io

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("[WARNING] FAISS not available, using slow brute-force search")

# Windows console encoding fix
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

@dataclass
class SearchResult:
    """검색 결과 저장 클래스"""
    text: str
    metadata: Dict[str, Any]
    score: float
    chunk_idx: int
    doc_idx: int

    def __lt__(self, other):
        return self.score > other.score  # 높은 점수가 우선

class ChunkedEmbeddingSearcher:
    """청크로 저장된 임베딩에서 검색하는 클래스"""

    def __init__(self, index_path: Path, model_name: str = None, use_faiss: bool = True, use_distributed_faiss: bool = True):
        """
        Args:
            index_path: master_index.json 파일 경로
            model_name: 사용할 임베딩 모델 이름 (None이면 첫 번째 모델 사용)
            use_faiss: FAISS 인덱스 사용 여부
        """
        self.base_dir = index_path.parent
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.use_distributed_faiss = use_distributed_faiss
        self.faiss_index = None
        self.faiss_metadata = None
        self.distributed_searcher = None

        # 인덱스 로드
        with open(index_path, 'r', encoding='utf-8') as f:
            self.index = json.load(f)

        try:
            print(f"✅ 인덱스 로드: {self.index['total_documents']:,}개 문서, {self.index['total_chunks']}개 청크")
        except UnicodeEncodeError:
            print(f"[OK] Index loaded: {self.index['total_documents']:,} documents, {self.index['total_chunks']} chunks")

        # Try to load FAISS index if available
        if self.use_faiss:
            # First try distributed FAISS (multiple small indices)
            if self.use_distributed_faiss:
                distributed_dir = Path("corpus_cache/faiss_indices/temp_chunks")
                if distributed_dir.exists() and list(distributed_dir.glob("batch_*.faiss")):
                    try:
                        print("[INFO] Loading distributed FAISS indices for fast search...")
                        from chunked_faiss_searcher import ChunkedFAISSSearcher
                        self.distributed_searcher = ChunkedFAISSSearcher(distributed_dir)
                        print(f"[OK] Distributed FAISS loaded: {self.distributed_searcher.total_vectors:,} vectors")
                        self.use_faiss = True
                    except Exception as e:
                        print(f"[WARNING] Failed to load distributed FAISS: {e}")
                        self.use_distributed_faiss = False

            # Fallback to single index if distributed not available
            if not self.use_distributed_faiss:
                faiss_dir = Path("corpus_cache/faiss_indices")
                faiss_index_path = faiss_dir / "cohere_index.faiss"
                faiss_metadata_path = faiss_dir / "cohere_metadata.pkl"

                if faiss_index_path.exists() and faiss_metadata_path.exists():
                    try:
                        print("[INFO] Loading single FAISS index...")
                        self.faiss_index = faiss.read_index(str(faiss_index_path))
                        with open(faiss_metadata_path, 'rb') as f:
                            self.faiss_metadata = pickle.load(f)
                        print(f"[OK] FAISS index loaded: {self.faiss_index.ntotal:,} vectors")

                        # Use GPU if available
                        if faiss.get_num_gpus() > 0:
                            res = faiss.StandardGpuResources()
                            self.faiss_index = faiss.index_cpu_to_gpu(res, 0, self.faiss_index)
                            print("[OK] FAISS index moved to GPU")
                    except Exception as e:
                        print(f"[WARNING] Failed to load FAISS index: {e}")
                        self.use_faiss = False
                else:
                    print("[INFO] FAISS index not found. Run build_faiss_index_incremental.py first.")
                    self.use_faiss = False

        # 사용 가능한 모델 확인
        self.available_models = set()
        for chunk in self.index['chunks']:
            for emb_info in chunk['embeddings']:
                self.available_models.add(emb_info['model'])

        # 모델 선택
        if model_name and model_name in self.available_models:
            self.model_name = model_name
        else:
            # 첫 번째 사용 가능한 모델 선택
            self.model_name = list(self.available_models)[0] if self.available_models else None

        if not self.model_name:
            raise ValueError("사용 가능한 임베딩 모델이 없습니다")

        try:
            print(f"📊 사용 모델: {self.model_name}")
            print(f"   사용 가능한 모델들: {self.available_models}")
            if self.use_faiss:
                if self.use_distributed_faiss and self.distributed_searcher:
                    print(f"   ⚡ 분산 FAISS 가속 활성화 (8개 인덱스)")
                else:
                    print(f"   ⚡ FAISS 가속 활성화")
        except UnicodeEncodeError:
            print(f"[INFO] Using model: {self.model_name}")
            print(f"   Available models: {self.available_models}")
            if self.use_faiss:
                if self.use_distributed_faiss and self.distributed_searcher:
                    print(f"   [FAST] Distributed FAISS enabled (8 indices)")
                else:
                    print(f"   [FAST] FAISS acceleration enabled")

        # 캐시 (선택적)
        self.cache_chunks = {}
        # 100k 문서 청크는 약 300-400MB이므로, 4GB RAM에서는 3-4개 정도 캐싱 가능
        self.max_cache_size = 3  # GPU VRAM 4GB 환경에 최적화

    def _load_chunk(self, chunk_idx: int) -> Tuple[List[str], List[Dict], np.ndarray]:
        """특정 청크 로드 (캐싱 지원)"""
        # 캐시 확인
        if chunk_idx in self.cache_chunks:
            return self.cache_chunks[chunk_idx]

        chunk_info = self.index['chunks'][chunk_idx]
        chunk_dir = self.base_dir / chunk_info['directory']

        # 패시지 로드
        with open(chunk_dir / chunk_info['passages_file'], 'rb') as f:
            passages = pickle.load(f)

        # 해당 모델의 임베딩 찾기
        embedding_file = None
        for emb_info in chunk_info['embeddings']:
            if emb_info['model'] == self.model_name:
                embedding_file = chunk_dir / emb_info['file']
                break

        if not embedding_file:
            raise ValueError(f"청크 {chunk_idx}에 {self.model_name} 임베딩이 없습니다")

        embeddings = np.load(embedding_file)

        # 캐시에 저장 (LRU 방식)
        if len(self.cache_chunks) >= self.max_cache_size:
            # 가장 오래된 캐시 제거
            oldest = list(self.cache_chunks.keys())[0]
            del self.cache_chunks[oldest]
            gc.collect()

        result = (passages['texts'], passages['metadata'], embeddings)
        self.cache_chunks[chunk_idx] = result

        return result

    def search(self, query_embedding: np.ndarray, top_k: int = 10,
              batch_size: int = 1000) -> List[SearchResult]:
        """
        쿼리 임베딩으로 가장 유사한 문서 검색

        Args:
            query_embedding: 쿼리 임베딩 벡터
            top_k: 반환할 상위 문서 수
            batch_size: 배치 처리 크기

        Returns:
            SearchResult 리스트
        """
        # Use FAISS if available
        if self.use_faiss:
            if self.use_distributed_faiss and self.distributed_searcher is not None:
                return self._search_distributed_faiss(query_embedding, top_k)
            elif self.faiss_index is not None:
                return self._search_faiss(query_embedding, top_k)

        # Fallback to brute force
        return self._search_brute_force(query_embedding, top_k, batch_size)

    def _search_distributed_faiss(self, query_embedding: np.ndarray, top_k: int = 10) -> List[SearchResult]:
        """
        Search using distributed FAISS indices (memory efficient)
        """
        start_time = time.time()
        print(f"[⚡ Distributed FAISS] Fast search across 8 indices for top-{top_k}...")

        # Use the distributed searcher
        faiss_results = self.distributed_searcher.search(query_embedding, top_k)

        # Convert to SearchResult and load text
        results = []
        for faiss_result in faiss_results:
            # Load the actual text and metadata
            texts, metadata, _ = self._load_chunk(faiss_result.chunk_idx)

            results.append(SearchResult(
                text=texts[faiss_result.doc_idx],
                metadata=metadata[faiss_result.doc_idx],
                score=faiss_result.score,
                chunk_idx=faiss_result.chunk_idx,
                doc_idx=faiss_result.doc_idx
            ))

        elapsed = time.time() - start_time
        print(f"[✅ Distributed FAISS] Search completed in {elapsed:.3f}s")

        return results

    def _search_faiss(self, query_embedding: np.ndarray, top_k: int = 10) -> List[SearchResult]:
        """
        Search using single FAISS index (fast but memory intensive)
        """
        start_time = time.time()
        print(f"[⚡ FAISS] Fast search for top-{top_k} documents...")

        # Normalize query
        query_norm = query_embedding.astype('float32').reshape(1, -1)
        query_norm = query_norm / np.linalg.norm(query_norm)

        # Search
        D, I = self.faiss_index.search(query_norm, top_k)

        # Convert to SearchResult
        results = []
        for idx, (score, doc_id) in enumerate(zip(D[0], I[0])):
            if doc_id < 0:  # Invalid index
                continue

            chunk_idx, doc_idx = self.faiss_metadata['metadata'][doc_id]

            # Load the actual text and metadata
            texts, metadata, _ = self._load_chunk(chunk_idx)

            results.append(SearchResult(
                text=texts[doc_idx],
                metadata=metadata[doc_idx],
                score=float(score),
                chunk_idx=chunk_idx,
                doc_idx=doc_idx
            ))

        elapsed = time.time() - start_time
        print(f"[✅ FAISS] Search completed in {elapsed:.3f}s")

        return results

    def _search_brute_force(self, query_embedding: np.ndarray, top_k: int = 10,
                            batch_size: int = 1000) -> List[SearchResult]:
        """
        Original brute-force search (slow but doesn't require index)
        """
        # Rename brute-force search method
        # 쿼리 정규화 (코사인 유사도용)
        query_norm = query_embedding / np.linalg.norm(query_embedding)

        # 상위 k개 결과를 위한 최소 힙
        top_results = []

        try:
            print(f"🔍 검색 시작: {self.index['total_chunks']}개 청크에서 top-{top_k} 검색")
        except UnicodeEncodeError:
            print(f"[SEARCH] Starting search: top-{top_k} from {self.index['total_chunks']} chunks")
        start_time = time.time()

        # 각 청크를 순회하며 검색
        for chunk_idx in range(self.index['total_chunks']):
            if chunk_idx % 10 == 0:
                print(f"  진행률: {chunk_idx}/{self.index['total_chunks']} 청크")

            # 청크 로드
            texts, metadata, embeddings = self._load_chunk(chunk_idx)

            # 배치 단위로 유사도 계산
            for i in range(0, len(embeddings), batch_size):
                batch_embeddings = embeddings[i:i+batch_size]
                batch_texts = texts[i:i+batch_size]
                batch_metadata = metadata[i:i+batch_size]

                # 정규화
                norms = np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1  # 0으로 나누기 방지
                batch_norm = batch_embeddings / norms

                # 코사인 유사도 계산
                similarities = np.dot(batch_norm, query_norm)

                # 상위 k개 업데이트
                for j, score in enumerate(similarities):
                    if len(top_results) < top_k:
                        heapq.heappush(top_results, SearchResult(
                            text=batch_texts[j],
                            metadata=batch_metadata[j],
                            score=float(score),
                            chunk_idx=chunk_idx,
                            doc_idx=i+j
                        ))
                    elif score > top_results[0].score:
                        heapq.heapreplace(top_results, SearchResult(
                            text=batch_texts[j],
                            metadata=batch_metadata[j],
                            score=float(score),
                            chunk_idx=chunk_idx,
                            doc_idx=i+j
                        ))

            # 메모리 정리 (캐시되지 않은 청크)
            if chunk_idx not in self.cache_chunks:
                del texts, metadata, embeddings
                gc.collect()

        # 결과 정렬 (점수 높은 순)
        results = sorted(top_results, reverse=True)

        elapsed = time.time() - start_time
        try:
            print(f"✅ 검색 완료: {elapsed:.2f}초")
        except UnicodeEncodeError:
            print(f"[DONE] Search completed: {elapsed:.2f}s")

        return results

    def search_with_text_query(self, query_text: str, encoder_model, top_k: int = 10) -> List[SearchResult]:
        """
        텍스트 쿼리로 검색 (임베딩 모델 필요)

        Args:
            query_text: 검색할 텍스트
            encoder_model: 텍스트를 임베딩으로 변환할 모델
            top_k: 반환할 상위 문서 수

        Returns:
            SearchResult 리스트
        """
        print(f"📝 쿼리: {query_text[:100]}...")

        # 쿼리 임베딩 생성
        query_embedding = encoder_model.encode(query_text)
        if isinstance(query_embedding, list):
            query_embedding = np.array(query_embedding)

        return self.search(query_embedding, top_k)

    def get_document_by_location(self, chunk_idx: int, doc_idx: int) -> Tuple[str, Dict]:
        """
        청크 인덱스와 문서 인덱스로 특정 문서 가져오기

        Args:
            chunk_idx: 청크 인덱스
            doc_idx: 청크 내 문서 인덱스

        Returns:
            (텍스트, 메타데이터) 튜플
        """
        texts, metadata, _ = self._load_chunk(chunk_idx)
        return texts[doc_idx], metadata[doc_idx]

    def print_search_results(self, results: List[SearchResult], max_text_length: int = 200):
        """검색 결과 출력"""
        print(f"\n{'='*80}")
        print(f"검색 결과: Top-{len(results)}")
        print(f"{'='*80}")

        for i, result in enumerate(results, 1):
            text_preview = result.text[:max_text_length]
            if len(result.text) > max_text_length:
                text_preview += "..."

            print(f"\n[{i}] Score: {result.score:.4f}")
            print(f"    Chunk: {result.chunk_idx}, Doc: {result.doc_idx}")
            print(f"    Metadata: {result.metadata}")
            print(f"    Text: {text_preview}")
            print(f"    {'-'*70}")


class HybridChunkedSearcher(ChunkedEmbeddingSearcher):
    """
    하이브리드 검색: 임베딩 + BM25
    """

    def __init__(self, index_path: Path, model_name: str = None):
        super().__init__(index_path, model_name)
        self.bm25_index = None  # 필요시 BM25 인덱스 추가

    def search_hybrid(self, query_text: str, query_embedding: np.ndarray,
                      top_k: int = 10, alpha: float = 0.5) -> List[SearchResult]:
        """
        하이브리드 검색 (임베딩 + 키워드)

        Args:
            query_text: 검색 텍스트
            query_embedding: 쿼리 임베딩
            top_k: 반환할 문서 수
            alpha: 임베딩 가중치 (1-alpha는 BM25 가중치)

        Returns:
            SearchResult 리스트
        """
        # 임베딩 검색
        embedding_results = self.search(query_embedding, top_k * 2)

        # TODO: BM25 검색 구현
        # bm25_results = self.search_bm25(query_text, top_k * 2)

        # 점수 결합
        # combined_scores = alpha * embedding_scores + (1-alpha) * bm25_scores

        return embedding_results[:top_k]


def demo_search():
    """검색 데모"""
    print("="*80)
    print("청크 임베딩 검색 데모")
    print("="*80)

    # 인덱스 파일 경로 설정
    index_path = Path("corpus_cache/precomputed_embeddings/cohere_chunked/master_index.json")

    if not index_path.exists():
        print(f"❌ 인덱스 파일이 없습니다: {index_path}")
        print("먼저 download_precomputed_embeddings_chunked.py를 실행하세요")
        return

    # 검색기 초기화
    searcher = ChunkedEmbeddingSearcher(index_path)

    # 예시 쿼리 (실제로는 인코더 모델 필요)
    print("\n예시: 랜덤 벡터로 검색 (실제로는 텍스트 인코딩 필요)")

    # 더미 쿼리 임베딩 (실제로는 모델로 생성)
    query_embedding = np.random.randn(768)  # Cohere는 768차원

    # 검색 실행
    results = searcher.search(query_embedding, top_k=5)

    # 결과 출력
    searcher.print_search_results(results)

    print("\n💡 실제 사용 예시:")
    print("```python")
    print("from sentence_transformers import SentenceTransformer")
    print("model = SentenceTransformer('all-MiniLM-L6-v2')")
    print("results = searcher.search_with_text_query('What is artificial intelligence?', model)")
    print("```")


if __name__ == "__main__":
    demo_search()