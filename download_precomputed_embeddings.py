#!/usr/bin/env python3
"""
사전 임베딩된 Wikipedia 다운로드 스크립트
Hugging Face에서 사전 계산된 Wikipedia 임베딩을 다운로드
"""

import os
import sys
import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
import time

# Hugging Face datasets 체크
try:
    from datasets import load_dataset, Dataset
    import pandas as pd
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
    print("⚠️  datasets 패키지가 필요합니다: pip install datasets")

def download_supabase_wikipedia(output_dir: Path, max_docs: Optional[int] = None) -> Dict[str, Any]:
    """
    Supabase Wikipedia 임베딩 다운로드
    - 224k 문서 (중간 크기)
    - all-MiniLM-L6-v2, GTE-small, OpenAI 임베딩 포함
    """
    print("📥 Supabase Wikipedia 임베딩 다운로드 중...")

    try:
        # Hugging Face에서 데이터셋 로드
        dataset = load_dataset("Supabase/wikipedia-en-embeddings", split="train")

        if max_docs:
            dataset = dataset.select(range(min(max_docs, len(dataset))))

        print(f"✅ 데이터셋 로드 완료: {len(dataset)}개 문서")

        # 데이터 추출
        texts = []
        metadata = []
        embeddings_miniLM = []
        embeddings_gte = []
        embeddings_openai = []

        print("🔄 데이터 변환 중...")
        for i, item in enumerate(dataset):
            if i % 1000 == 0:
                print(f"  진행률: {i}/{len(dataset)}")

            texts.append(item.get('content', ''))

            metadata.append({
                'id': f"supabase_{i}",
                'title': item.get('title', f'Document_{i}'),
                'source': 'supabase_wikipedia'
            })

            # 각 모델의 임베딩 추출
            if 'embedding_minilm' in item and item['embedding_minilm']:
                embeddings_miniLM.append(item['embedding_minilm'])

            if 'embedding_gte' in item and item['embedding_gte']:
                embeddings_gte.append(item['embedding_gte'])

            if 'embedding_openai' in item and item['embedding_openai']:
                embeddings_openai.append(item['embedding_openai'])

        # NumPy 배열로 변환
        result = {
            'texts': texts,
            'metadata': metadata,
            'source': 'Supabase/wikipedia-en-embeddings'
        }

        if embeddings_miniLM:
            result['embeddings_miniLM'] = np.array(embeddings_miniLM)
            print(f"✅ MiniLM 임베딩: {result['embeddings_miniLM'].shape}")

        if embeddings_gte:
            result['embeddings_gte'] = np.array(embeddings_gte)
            print(f"✅ GTE 임베딩: {result['embeddings_gte'].shape}")

        if embeddings_openai:
            result['embeddings_openai'] = np.array(embeddings_openai)
            print(f"✅ OpenAI 임베딩: {result['embeddings_openai'].shape}")

        return result

    except Exception as e:
        print(f"❌ Supabase 다운로드 실패: {e}")
        return {}

def download_cohere_wikipedia(output_dir: Path, max_docs: Optional[int] = None) -> Dict[str, Any]:
    """
    Cohere Wikipedia 임베딩 다운로드 (영어)
    - 35M 문서 (대용량)
    - Cohere multilingual-22-12 임베딩
    """
    print("📥 Cohere Wikipedia 임베딩 다운로드 중...")

    try:
        # 스트리밍으로 로드 (메모리 효율)
        dataset = load_dataset(
            "Cohere/wikipedia-22-12-en-embeddings",
            split="train",
            streaming=True
        )

        texts = []
        metadata = []
        embeddings = []

        print("🔄 데이터 스트리밍 중...")
        count = 0

        for item in dataset:
            if max_docs and count >= max_docs:
                break

            if count % 1000 == 0:
                print(f"  진행률: {count} 문서 처리됨")

            texts.append(item.get('text', ''))

            metadata.append({
                'id': f"cohere_{count}",
                'title': item.get('title', f'Document_{count}'),
                'url': item.get('url', ''),
                'source': 'cohere_wikipedia'
            })

            if 'emb' in item and item['emb']:
                embeddings.append(item['emb'])

            count += 1

        result = {
            'texts': texts,
            'metadata': metadata,
            'source': 'Cohere/wikipedia-22-12-en-embeddings'
        }

        if embeddings:
            result['embeddings'] = np.array(embeddings)
            print(f"✅ Cohere 임베딩: {result['embeddings'].shape}")

        return result

    except Exception as e:
        print(f"❌ Cohere 다운로드 실패: {e}")
        return {}

def save_embeddings_data(data: Dict[str, Any], output_dir: Path):
    """임베딩 데이터를 파일로 저장"""
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"💾 임베딩 데이터 저장 중: {output_dir}")

    # 텍스트와 메타데이터 저장
    passages_file = output_dir / "wikipedia_passages.pkl"
    passages_data = {
        'texts': data['texts'],
        'metadata': data['metadata'],
        'source': data['source'],
        'total_docs': len(data['texts'])
    }

    with open(passages_file, 'wb') as f:
        pickle.dump(passages_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"✅ 패시지 데이터 저장: {passages_file}")

    # 각 임베딩 모델별로 저장
    saved_embeddings = []

    for key, embeddings in data.items():
        if key.startswith('embeddings'):
            model_name = key.replace('embeddings_', '') if '_' in key else 'default'
            embedding_file = output_dir / f"wikipedia_embeddings_{model_name}.npy"

            np.save(embedding_file, embeddings)
            size_mb = embedding_file.stat().st_size / (1024*1024)

            print(f"✅ {model_name} 임베딩 저장: {embedding_file.name} ({size_mb:.1f} MB)")
            saved_embeddings.append((model_name, embedding_file, embeddings.shape))

    # 검색 인덱스 생성
    index_file = output_dir / "search_index.json"
    index_data = {
        'total_documents': len(data['texts']),
        'source': data['source'],
        'embedding_models': [
            {
                'model': model,
                'file': str(file_path.name),
                'shape': shape
            }
            for model, file_path, shape in saved_embeddings
        ],
        'passages_file': str(passages_file.name)
    }

    with open(index_file, 'w') as f:
        json.dump(index_data, f, indent=2)

    print(f"✅ 검색 인덱스 저장: {index_file}")

    return {
        'passages_file': passages_file,
        'embeddings': saved_embeddings,
        'index_file': index_file
    }

def main():
    """메인 다운로드 함수"""
    print("=" * 70)
    print("🔥 사전 임베딩된 Wikipedia 다운로드")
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
    print(f"   - 크기: ~중간")
    print(f"2. Cohere Wikipedia (35M 문서, 대용량)")
    print(f"   - 모델: Cohere multilingual-22-12")
    print(f"   - 크기: ~대용량")

    choice = input(f"\n선택하세요 (1 또는 2): ").strip()

    # 문서 수 제한 설정
    max_docs = None
    if choice in ['1', '2']:
        max_input = input(f"최대 문서 수 (엔터: 제한없음): ").strip()
        if max_input.isdigit():
            max_docs = int(max_input)
            print(f"📊 최대 {max_docs:,}개 문서로 제한")

    try:
        start_time = time.time()

        # 선택에 따라 다운로드
        if choice == '1':
            print(f"\n🚀 Supabase Wikipedia 다운로드 시작")
            data = download_supabase_wikipedia(output_dir, max_docs)
        elif choice == '2':
            print(f"\n🚀 Cohere Wikipedia 다운로드 시작")
            data = download_cohere_wikipedia(output_dir, max_docs)
        else:
            print("❌ 잘못된 선택입니다.")
            return

        if not data:
            print("❌ 다운로드 실패")
            return

        # 데이터 저장
        print(f"\n" + "─" * 50)
        print("💾 데이터 저장 중")
        print("─" * 50)
        saved_files = save_embeddings_data(data, output_dir)

        # 완료 메시지
        end_time = time.time()
        elapsed = end_time - start_time

        print(f"\n" + "=" * 70)
        print("🎉 사전 임베딩 다운로드 완료!")
        print("=" * 70)
        print(f"⏱️  총 소요 시간: {elapsed/60:.1f}분")
        print(f"📊 다운로드 문서: {len(data['texts']):,}개")
        print(f"📁 저장 위치: {output_dir.absolute()}")

        print(f"\n📄 생성된 파일들:")
        print(f"  📋 패시지 데이터: {saved_files['passages_file'].name}")

        for model, file_path, shape in saved_files['embeddings']:
            size_mb = file_path.stat().st_size / (1024*1024)
            print(f"  🔢 {model} 임베딩: {file_path.name} {shape} ({size_mb:.1f} MB)")

        print(f"  📊 검색 인덱스: {saved_files['index_file'].name}")

        print(f"\n💡 이제 experiment_setr_comparison.py에서 이 임베딩을 사용할 수 있습니다!")

    except KeyboardInterrupt:
        print(f"\n⚠️  사용자가 중단했습니다.")
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()