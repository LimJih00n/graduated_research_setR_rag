#!/usr/bin/env python3
"""
Wikipedia TSV 파일로부터 빠른 임베딩 생성
기존 psgs_w100.tsv 파일을 사용해서 효율적으로 임베딩 생성
"""

import os
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import time
from tqdm import tqdm

# Optional imports with fallbacks
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

def load_wikipedia_tsv(file_path: Path, max_docs: int = 100000) -> Tuple[List[str], List[Dict]]:
    """Wikipedia TSV 파일 로드"""
    print(f"📖 Wikipedia TSV 로딩 중: {file_path}")

    texts = []
    metadata = []

    with open(file_path, 'r', encoding='utf-8') as f:
        # 헤더 읽기
        header = f.readline().strip().split('\t')
        print(f"TSV 헤더: {header}")

        for i, line in enumerate(tqdm(f, desc="문서 로딩", unit="docs")):
            if i >= max_docs:
                break

            parts = line.strip().split('\t')
            if len(parts) >= 3:
                doc_id, text, title = parts[0], parts[1], parts[2]

                # 텍스트와 메타데이터 저장
                full_text = f"Title: {title}\n\nContent: {text}"
                texts.append(full_text)

                metadata.append({
                    "id": f"wiki_{doc_id}",
                    "title": title,
                    "original_id": doc_id,
                    "text_length": len(full_text)
                })

    print(f"✅ {len(texts)}개 문서 로딩 완료")
    return texts, metadata

def generate_embeddings_batch(texts: List[str], model, batch_size: int = 32) -> np.ndarray:
    """배치 단위로 임베딩 생성"""
    print(f"🔢 임베딩 생성 중 (batch_size={batch_size})...")

    embeddings = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for i in tqdm(range(0, len(texts), batch_size), desc="임베딩 생성", unit="batch"):
        batch_texts = texts[i:i + batch_size]

        try:
            # 배치 임베딩 생성
            batch_embeddings = model.encode(
                batch_texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True  # 코사인 유사도를 위한 정규화
            )
            embeddings.append(batch_embeddings)

            # 메모리 정리 (GPU 사용 시)
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"⚠️  배치 {i//batch_size + 1}/{total_batches} 실패: {e}")
            # 실패한 배치는 0으로 채움
            dummy_embeddings = np.zeros((len(batch_texts), model.get_sentence_embedding_dimension()))
            embeddings.append(dummy_embeddings)

    # 모든 배치 결합
    final_embeddings = np.vstack(embeddings)
    print(f"✅ 임베딩 생성 완료: {final_embeddings.shape}")

    return final_embeddings

def save_embeddings_data(texts: List[str], metadata: List[Dict], embeddings: np.ndarray, output_dir: Path):
    """생성된 임베딩과 메타데이터 저장"""
    print(f"💾 임베딩 데이터 저장 중...")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 임베딩 배열 저장 (.npy)
    embeddings_file = output_dir / "wikipedia_embeddings.npy"
    np.save(embeddings_file, embeddings)
    print(f"✅ 임베딩 배열 저장: {embeddings_file} ({embeddings.shape})")

    # 2. 텍스트 + 메타데이터 저장 (.pkl)
    passages_file = output_dir / "wikipedia_passages.pkl"
    passages_data = {
        "texts": texts,
        "metadata": metadata,
        "embeddings_shape": embeddings.shape,
        "model_info": {
            "model_name": getattr(model, 'model_name', 'unknown'),
            "embedding_dim": embeddings.shape[1] if len(embeddings.shape) > 1 else 0
        }
    }

    with open(passages_file, 'wb') as f:
        pickle.dump(passages_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"✅ 패시지 데이터 저장: {passages_file}")

    # 3. 검색 인덱스 저장 (.pkl) - 나중에 빠른 로딩을 위해
    index_file = output_dir / "wikipedia_search_index.pkl"
    index_data = {
        "doc_ids": [meta["id"] for meta in metadata],
        "titles": [meta["title"] for meta in metadata],
        "text_lengths": [meta["text_length"] for meta in metadata],
        "embeddings_file": "wikipedia_embeddings.npy",  # 상대 경로
        "total_docs": len(texts)
    }

    with open(index_file, 'wb') as f:
        pickle.dump(index_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"✅ 검색 인덱스 저장: {index_file}")

    return {
        "embeddings_file": embeddings_file,
        "passages_file": passages_file,
        "index_file": index_file
    }

def main():
    """메인 임베딩 생성 함수"""
    print("=" * 70)
    print("🚀 Wikipedia 임베딩 생성기")
    print("=" * 70)

    # 의존성 확인
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        print("❌ sentence-transformers가 설치되지 않았습니다:")
        print("   pip install sentence-transformers")
        return

    # 파일 경로 설정
    input_file = Path("corpus/wikipedia/psgs_w100.tsv")
    output_dir = Path("corpus_cache/embeddings")

    if not input_file.exists():
        print(f"❌ Wikipedia TSV 파일이 없습니다: {input_file}")
        print("먼저 download_wikipedia.py를 실행하세요.")
        return

    print(f"📁 입력 파일: {input_file}")
    print(f"📁 출력 디렉토리: {output_dir}")

    # 설정
    max_documents = 50000  # 처음에는 5만개로 테스트 (메모리 고려)
    batch_size = 16  # 배치 크기 (GPU 메모리에 따라 조정)
    model_name = "all-MiniLM-L6-v2"  # 빠르고 효율적인 모델

    print(f"\n⚙️  설정:")
    print(f"   최대 문서 수: {max_documents:,}")
    print(f"   배치 크기: {batch_size}")
    print(f"   모델: {model_name}")
    print(f"   GPU 사용: {'✅' if TORCH_AVAILABLE and torch.cuda.is_available() else '❌'}")

    # 사용자 확인
    user_input = input(f"\n계속하시겠습니까? (y/N): ").strip().lower()
    if user_input not in ['y', 'yes']:
        print("❌ 임베딩 생성 취소")
        return

    try:
        start_time = time.time()

        # 1. Wikipedia TSV 로딩
        print(f"\n" + "─" * 50)
        print("1️⃣ Wikipedia 문서 로딩")
        print("─" * 50)
        texts, metadata = load_wikipedia_tsv(input_file, max_documents)

        if not texts:
            print("❌ 로딩된 문서가 없습니다.")
            return

        # 2. 임베딩 모델 로딩
        print(f"\n" + "─" * 50)
        print("2️⃣ 임베딩 모델 로딩")
        print("─" * 50)
        print(f"📥 {model_name} 모델 로딩 중...")
        model = SentenceTransformer(model_name)

        if TORCH_AVAILABLE and torch.cuda.is_available():
            print("🚀 GPU에서 실행됩니다")
        else:
            print("🐌 CPU에서 실행됩니다 (시간이 오래 걸릴 수 있습니다)")

        print(f"✅ 모델 로딩 완료 (임베딩 차원: {model.get_sentence_embedding_dimension()})")

        # 3. 임베딩 생성
        print(f"\n" + "─" * 50)
        print("3️⃣ 임베딩 생성")
        print("─" * 50)
        embeddings = generate_embeddings_batch(texts, model, batch_size)

        # 4. 결과 저장
        print(f"\n" + "─" * 50)
        print("4️⃣ 결과 저장")
        print("─" * 50)
        saved_files = save_embeddings_data(texts, metadata, embeddings, output_dir)

        # 완료 메시지
        end_time = time.time()
        elapsed = end_time - start_time

        print(f"\n" + "=" * 70)
        print("🎉 임베딩 생성 완료!")
        print("=" * 70)
        print(f"⏱️  총 소요 시간: {elapsed/60:.1f}분")
        print(f"📊 처리된 문서: {len(texts):,}개")
        print(f"📐 임베딩 차원: {embeddings.shape[1]}")
        print(f"💾 임베딩 크기: {embeddings.nbytes / (1024*1024):.1f} MB")

        print(f"\n📁 생성된 파일들:")
        for desc, file_path in [
            ("임베딩 배열", saved_files["embeddings_file"]),
            ("패시지 데이터", saved_files["passages_file"]),
            ("검색 인덱스", saved_files["index_file"])
        ]:
            size_mb = file_path.stat().st_size / (1024*1024)
            print(f"  📄 {desc}: {file_path.name} ({size_mb:.1f} MB)")

        print(f"\n💡 이제 experiment_setr_comparison.py에서 이 임베딩을 사용할 수 있습니다!")

    except KeyboardInterrupt:
        print(f"\n⚠️  사용자가 중단했습니다.")
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()