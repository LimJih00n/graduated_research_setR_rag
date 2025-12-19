# NFCorpus 데이터 저장 위치 안내 📁

## 📍 전체 저장 구조

```
C:\Users\jihoo\Desktop\jihoon_work_forder\MultiModalRag\SetSelection_MultiModal_RAG\
│
├── datasets/
│   └── nfcorpus/                      # 🗂️ 메인 데이터 폴더
│       │
│       ├── nfcorpus.zip               # 원본 압축 파일 (다운로드)
│       │
│       ├── nfcorpus/                  # 압축 해제된 원본 데이터
│       │   ├── corpus.jsonl           # 3,633개 문서
│       │   ├── queries.jsonl          # 323개 쿼리
│       │   └── qrels/                 # 관련성 판단
│       │       ├── train.tsv
│       │       ├── dev.tsv
│       │       └── test.tsv
│       │
│       ├── nfcorpus_processed.pkl     # ⭐ 처리된 전체 데이터 (빠른 로드용)
│       ├── metadata.json              # 데이터셋 통계 정보
│       ├── corpus_sample.json         # 문서 샘플 (확인용)
│       └── queries_sample.json        # 쿼리 샘플 (확인용)
│
└── indices/
    └── nfcorpus/                      # 🔍 검색 인덱스 폴더
        ├── document_embeddings.npy    # 문서 임베딩 벡터
        ├── faiss.index                # FAISS 검색 인덱스
        ├── bm25_index.pkl             # BM25 검색 인덱스
        ├── evaluation_splits.json     # train/dev/test 분할
        └── experiment_config.json     # 실험 설정
```

## 📊 파일 크기 예상

| 파일/폴더 | 크기 | 설명 |
|-----------|------|------|
| `nfcorpus.zip` | ~1.5MB | 원본 압축 파일 |
| `nfcorpus/` 폴더 | ~5MB | 압축 해제된 데이터 |
| `nfcorpus_processed.pkl` | ~10MB | 처리된 전체 데이터 |
| `document_embeddings.npy` | ~5.3MB | 3,633 × 384차원 벡터 |
| `faiss.index` | ~5.5MB | 검색 인덱스 |
| **전체** | **~30MB** | 매우 작음! |

## 🔍 주요 파일 접근 방법

### Python에서 데이터 로드
```python
import pickle
from pathlib import Path

# 처리된 데이터 로드
data_path = Path("datasets/nfcorpus/nfcorpus_processed.pkl")
with open(data_path, 'rb') as f:
    data = pickle.load(f)

print(f"문서 수: {len(data['corpus'])}")
print(f"쿼리 수: {len(data['queries'])}")

# 샘플 문서 보기
sample_doc = list(data['corpus'].values())[0]
print(f"샘플 문서: {sample_doc['text'][:200]}...")
```

### 검색 인덱스 사용
```python
import faiss
import numpy as np

# FAISS 인덱스 로드
index = faiss.read_index("indices/nfcorpus/faiss.index")
print(f"인덱스 크기: {index.ntotal} 문서")

# 임베딩 로드
embeddings = np.load("indices/nfcorpus/document_embeddings.npy")
print(f"임베딩 shape: {embeddings.shape}")
```

## 💡 파일 위치 변경하기

기본 경로를 변경하려면:

```python
# download_nfcorpus.py에서
downloader = NFCorpusDownloader(data_dir="원하는/경로/nfcorpus")

# setup_nfcorpus_experiment.py에서
setup = NFCorpusExperimentSetup(data_dir="원하는/경로/nfcorpus")
```

## 🗑️ 삭제 방법

실험 후 삭제하려면:

```bash
# Windows 명령 프롬프트
rmdir /s datasets\nfcorpus
rmdir /s indices\nfcorpus

# 또는 파일 탐색기에서 직접 삭제
```

## ✅ 확인 방법

데이터가 제대로 다운로드되었는지 확인:

```bash
# 폴더 구조 확인
dir datasets\nfcorpus
dir indices\nfcorpus

# Python으로 확인
python -c "from pathlib import Path; print('✅ Ready' if Path('datasets/nfcorpus/nfcorpus_processed.pkl').exists() else '❌ Not found')"
```

## 📝 요약

- **메인 데이터**: `datasets/nfcorpus/` (원본 + 처리된 데이터)
- **검색 인덱스**: `indices/nfcorpus/` (FAISS, BM25)
- **전체 크기**: ~30MB (매우 작음!)
- **중요 파일**: `nfcorpus_processed.pkl` (전체 데이터)