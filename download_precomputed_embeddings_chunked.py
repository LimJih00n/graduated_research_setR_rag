#!/usr/bin/env python3
"""
사전 임베딩된 Wikipedia 다운로드 스크립트 (청크 기반 저장)
대용량 데이터셋도 메모리 효율적으로 처리
"""

import os
import sys
import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
import time
import gc  # 가비지 컬렉션

# Hugging Face datasets 체크
try:
    from datasets import load_dataset, Dataset
    import pandas as pd
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
    print("Warning: datasets 패키지가 필요합니다: pip install datasets")

class ChunkedEmbeddingWriter:
    """청크 단위로 임베딩을 저장하는 클래스"""

    def __init__(self, output_dir: Path, chunk_size: int = 100000):
        self.output_dir = output_dir
        self.chunk_size = chunk_size
        self.current_chunk = []
        self.chunk_index = 0
        self.texts_buffer = []
        self.metadata_buffer = []
        self.embedding_buffers = {}  # 모델별 임베딩 버퍼
        self.total_docs = 0

    def add_document(self, text: str, metadata: Dict, embeddings: Dict[str, List[float]]):
        """문서 하나씩 추가"""
        self.texts_buffer.append(text)
        self.metadata_buffer.append(metadata)

        # 각 모델별 임베딩 추가
        for model_name, embedding in embeddings.items():
            if model_name not in self.embedding_buffers:
                self.embedding_buffers[model_name] = []
            self.embedding_buffers[model_name].append(embedding)

        self.total_docs += 1

        # 청크가 가득 차면 디스크에 저장
        if len(self.texts_buffer) >= self.chunk_size:
            self._save_chunk()

    def _save_chunk(self):
        """현재 청크를 디스크에 저장"""
        if not self.texts_buffer:
            return

        chunk_dir = self.output_dir / f"chunk_{self.chunk_index:04d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        # 텍스트와 메타데이터 저장
        passages_file = chunk_dir / "passages.pkl"
        with open(passages_file, 'wb') as f:
            pickle.dump({
                'texts': self.texts_buffer,
                'metadata': self.metadata_buffer,
                'chunk_index': self.chunk_index,
                'docs_in_chunk': len(self.texts_buffer)
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

        # 각 모델별 임베딩 저장
        for model_name, embeddings in self.embedding_buffers.items():
            if embeddings:
                embedding_file = chunk_dir / f"embeddings_{model_name}.npy"
                np.save(embedding_file, np.array(embeddings))
                print(f"  Chunk {self.chunk_index}: {model_name} 임베딩 저장 ({len(embeddings)} docs)")

        print(f"✅ Chunk {self.chunk_index} 저장 완료: {len(self.texts_buffer)} 문서")

        # 버퍼 초기화 및 메모리 정리
        self.texts_buffer = []
        self.metadata_buffer = []
        self.embedding_buffers = {}
        self.chunk_index += 1
        gc.collect()  # 강제 가비지 컬렉션

    def finalize(self):
        """마지막 청크 저장 및 인덱스 생성"""
        # 남은 데이터 저장
        if self.texts_buffer:
            self._save_chunk()

        # 전체 인덱스 파일 생성
        index_file = self.output_dir / "master_index.json"
        index_data = {
            'total_documents': self.total_docs,
            'total_chunks': self.chunk_index,
            'chunk_size': self.chunk_size,
            'chunks': []
        }

        # 각 청크 정보 수집
        for i in range(self.chunk_index):
            chunk_dir = self.output_dir / f"chunk_{i:04d}"
            chunk_info = {
                'chunk_index': i,
                'directory': str(chunk_dir.name),
                'passages_file': 'passages.pkl',
                'embeddings': []
            }

            # 임베딩 파일 정보
            for embedding_file in chunk_dir.glob("embeddings_*.npy"):
                model_name = embedding_file.stem.replace('embeddings_', '')
                chunk_info['embeddings'].append({
                    'model': model_name,
                    'file': embedding_file.name
                })

            index_data['chunks'].append(chunk_info)

        with open(index_file, 'w') as f:
            json.dump(index_data, f, indent=2)

        print(f"✅ 마스터 인덱스 생성: {index_file}")
        return index_data

def download_cohere_wikipedia_chunked(output_dir: Path, max_docs: Optional[int] = None, chunk_size: int = 100000):
    """Cohere Wikipedia 임베딩을 청크 단위로 다운로드"""
    print("📥 Cohere Wikipedia 임베딩 다운로드 중 (청크 방식)...")

    try:
        # 청크 라이터 초기화
        writer = ChunkedEmbeddingWriter(output_dir / "cohere_chunked", chunk_size)

        # 스트리밍으로 로드
        dataset = load_dataset(
            "Cohere/wikipedia-22-12-en-embeddings",
            split="train",
            streaming=True
        )

        print(f"🔄 데이터 스트리밍 및 청크 저장 중 (청크 크기: {chunk_size})...")
        count = 0

        for item in dataset:
            if max_docs and count >= max_docs:
                break

            if count % 1000 == 0:
                print(f"  진행률: {count:,} 문서 처리됨 (메모리 사용량 안정)")

            # 문서 정보 추출
            text = item.get('text', '')
            metadata = {
                'id': f"cohere_{count}",
                'title': item.get('title', f'Document_{count}'),
                'url': item.get('url', ''),
                'source': 'cohere_wikipedia'
            }

            # 임베딩 추출
            embeddings = {}
            if 'emb' in item and item['emb']:
                embeddings['cohere'] = item['emb']

            # 청크 라이터에 추가 (자동으로 청크 관리)
            writer.add_document(text, metadata, embeddings)
            count += 1

        # 최종 저장 및 인덱스 생성
        index_data = writer.finalize()

        print(f"✅ 다운로드 완료: {count:,} 문서, {index_data['total_chunks']} 청크")
        return index_data

    except Exception as e:
        print(f"❌ Cohere 다운로드 실패: {e}")
        return {}

def download_supabase_wikipedia_chunked(output_dir: Path, max_docs: Optional[int] = None, chunk_size: int = 100000):
    """Supabase Wikipedia 임베딩을 청크 단위로 다운로드"""
    print("📥 Supabase Wikipedia 임베딩 다운로드 중 (청크 방식)...")

    try:
        # 청크 라이터 초기화
        writer = ChunkedEmbeddingWriter(output_dir / "supabase_chunked", chunk_size)

        # Hugging Face에서 데이터셋 로드
        dataset = load_dataset("Supabase/wikipedia-en-embeddings", split="train")

        if max_docs:
            dataset = dataset.select(range(min(max_docs, len(dataset))))

        print(f"✅ 데이터셋 로드 완료: {len(dataset)}개 문서")
        print(f"🔄 청크 단위로 저장 중 (청크 크기: {chunk_size})...")

        for i, item in enumerate(dataset):
            if i % 1000 == 0:
                print(f"  진행률: {i}/{len(dataset)}")

            # 문서 정보 추출
            text = item.get('content', '')
            metadata = {
                'id': f"supabase_{i}",
                'title': item.get('title', f'Document_{i}'),
                'source': 'supabase_wikipedia'
            }

            # 각 모델의 임베딩 추출
            embeddings = {}
            if 'embedding_minilm' in item and item['embedding_minilm']:
                embeddings['minilm'] = item['embedding_minilm']
            if 'embedding_gte' in item and item['embedding_gte']:
                embeddings['gte'] = item['embedding_gte']
            if 'embedding_openai' in item and item['embedding_openai']:
                embeddings['openai'] = item['embedding_openai']

            # 청크 라이터에 추가
            writer.add_document(text, metadata, embeddings)

        # 최종 저장 및 인덱스 생성
        index_data = writer.finalize()

        print(f"✅ 다운로드 완료: {len(dataset)} 문서, {index_data['total_chunks']} 청크")
        return index_data

    except Exception as e:
        print(f"❌ Supabase 다운로드 실패: {e}")
        return {}

class ChunkedEmbeddingReader:
    """청크로 저장된 임베딩을 읽는 클래스"""

    def __init__(self, index_file: Path):
        with open(index_file, 'r') as f:
            self.index = json.load(f)
        self.base_dir = index_file.parent

    def load_chunk(self, chunk_index: int):
        """특정 청크 로드"""
        chunk_info = self.index['chunks'][chunk_index]
        chunk_dir = self.base_dir / chunk_info['directory']

        # 패시지 로드
        with open(chunk_dir / chunk_info['passages_file'], 'rb') as f:
            passages = pickle.load(f)

        # 임베딩 로드
        embeddings = {}
        for emb_info in chunk_info['embeddings']:
            emb_file = chunk_dir / emb_info['file']
            embeddings[emb_info['model']] = np.load(emb_file)

        return passages, embeddings

    def iterate_documents(self, batch_size: int = 100):
        """문서를 배치 단위로 이터레이트"""
        for chunk_idx in range(self.index['total_chunks']):
            passages, embeddings = self.load_chunk(chunk_idx)

            # 배치 단위로 yield
            for i in range(0, len(passages['texts']), batch_size):
                batch_texts = passages['texts'][i:i+batch_size]
                batch_metadata = passages['metadata'][i:i+batch_size]
                batch_embeddings = {
                    model: emb[i:i+batch_size]
                    for model, emb in embeddings.items()
                }

                yield batch_texts, batch_metadata, batch_embeddings

            # 청크 처리 후 메모리 정리
            del passages, embeddings
            gc.collect()

def main():
    """메인 다운로드 함수"""
    print("=" * 70)
    print("사전 임베딩된 Wikipedia 다운로드 (메모리 효율 버전)")
    print("=" * 70)

    if not DATASETS_AVAILABLE:
        print("❌ Hugging Face datasets 패키지가 설치되지 않았습니다.")
        print("설치 명령: pip install datasets")
        return

    # 출력 디렉토리 설정
    output_dir = Path("corpus_cache/precomputed_embeddings")

    print(f"📁 출력 디렉토리: {output_dir.absolute()}")

    # 다운로드 옵션 선택
    print(f"\n📋 사용 가능한 사전 임베딩:")
    print(f"1. Supabase Wikipedia (224k 문서, 빠름)")
    print(f"   - 모델: all-MiniLM-L6-v2, GTE-small, OpenAI")
    print(f"2. Cohere Wikipedia (35M 문서, 대용량)")
    print(f"   - 모델: Cohere multilingual-22-12")
    print(f"   - 메모리 효율적 청크 저장 지원")

    choice = input(f"\n선택하세요 (1 또는 2): ").strip()

    # 문서 수 제한 설정
    max_docs = None
    if choice in ['1', '2']:
        max_input = input(f"최대 문서 수 (엔터: 제한없음): ").strip()
        if max_input.isdigit():
            max_docs = int(max_input)
            print(f"📊 최대 {max_docs:,}개 문서로 제한")

    # 청크 크기 설정
    chunk_size = 100000
    if choice == '2':
        chunk_input = input(f"청크 크기 (기본: 100000): ").strip()
        if chunk_input.isdigit():
            chunk_size = int(chunk_input)
            print(f"📦 청크 크기: {chunk_size:,}개 문서")

    try:
        start_time = time.time()

        # 선택에 따라 다운로드
        if choice == '1':
            print(f"\n🚀 Supabase Wikipedia 다운로드 시작")
            index_data = download_supabase_wikipedia_chunked(output_dir, max_docs, chunk_size)
        elif choice == '2':
            print(f"\n🚀 Cohere Wikipedia 다운로드 시작 (메모리 효율 모드)")
            index_data = download_cohere_wikipedia_chunked(output_dir, max_docs, chunk_size)
        else:
            print("❌ 잘못된 선택입니다.")
            return

        if not index_data:
            print("❌ 다운로드 실패")
            return

        # 완료 메시지
        end_time = time.time()
        elapsed = end_time - start_time

        print(f"\n" + "=" * 70)
        print("🎉 사전 임베딩 다운로드 완료!")
        print("=" * 70)
        print(f"⏱️  총 소요 시간: {elapsed/60:.1f}분")
        print(f"📊 다운로드 문서: {index_data['total_documents']:,}개")
        print(f"📦 생성된 청크: {index_data['total_chunks']}개")
        print(f"📁 저장 위치: {output_dir.absolute()}")

        print(f"\n💡 사용 예시:")
        print(f"```python")
        print(f"from download_precomputed_embeddings_chunked import ChunkedEmbeddingReader")
        print(f"reader = ChunkedEmbeddingReader('path/to/master_index.json')")
        print(f"for texts, metadata, embeddings in reader.iterate_documents():")
        print(f"    # 배치 단위로 처리")
        print(f"```")

    except KeyboardInterrupt:
        print(f"\n⚠️  사용자가 중단했습니다.")
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()