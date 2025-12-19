# 디렉토리 동기화 가이드

## 📂 두 개의 소스 디렉토리

본 프로젝트는 **두 개의 독립적인 소스 디렉토리**를 유지합니다:

### 1. Main Directory (로컬 개발용)
```
SetSelection_MultiModal_RAG/
└── src/
    ├── fl_greedy.py
    ├── fl_greedy_improved.py
    ├── unified_optimizer.py
    ├── iri_extractor_2025.py
    └── ... (기타 파일들)
```

**목적:**
- 로컬 개발 및 테스트
- 빠른 반복 개발
- 버전 관리 (Git)

---

### 2. Colab Directory (실험 배포용)
```
SetSelection_MultiModal_RAG/
└── exp_real/
    └── colab_bge_experiment_FIXED/
        └── src_package/
            └── src/
                ├── fl_greedy.py
                ├── fl_greedy_improved.py
                ├── unified_optimizer.py
                ├── iri_extractor_2025.py
                └── ... (기타 파일들)
```

**목적:**
- Google Colab에서 실험 실행
- 패키지 형태로 배포
- 대규모 실험 (GPU 사용)

---

## ⚠️ 중요: 양쪽 디렉토리 동기화 필수

### 왜 동기화가 필요한가?

1. **개발은 Main에서**: `src/`에서 코드 작성 및 수정
2. **실험은 Colab에서**: `exp_real/colab_bge_experiment_FIXED/`에서 실행
3. **동기화 안 하면**: Colab에서 구버전 코드로 실험하게 됨!

```
개발 (Main)          실험 (Colab)
    │                    │
    ├─ 코드 수정         │
    │                    │
    ├─ ❌ 동기화 안함    │
    │                    │
    │              ❌ 구버전으로 실험
    │                    │
    ❌ 잘못된 결과!
```

---

## 📋 동기화가 필요한 파일 목록

### 최근 수정된 파일 (2025-10-28)

| 파일명 | 수정 내용 | Main 경로 | Colab 경로 |
|--------|----------|----------|-----------|
| `fl_greedy_improved.py` | Multi-hop bridge detection<br>Entity importance scoring<br>Content redundancy | `src/` | `exp_real/colab_bge_experiment_FIXED/src_package/src/` |
| `unified_optimizer.py` | ImprovedFLGreedy 통합<br>Fallback 설정 | `src/` | `exp_real/colab_bge_experiment_FIXED/src_package/src/` |
| `iri_extractor_2025.py` | 프롬프트 수정<br>Entity ordering 지시 | `src/` | `exp_real/colab_bge_experiment_FIXED/src_package/src/` |

### 자주 수정되는 파일

| 파일명 | 설명 | 동기화 필요 |
|--------|------|-----------|
| `fl_greedy*.py` | Set selection 알고리즘 | ✅ 필수 |
| `unified_optimizer.py` | Optimizer 통합 | ✅ 필수 |
| `iri_extractor*.py` | IRI 추출 프롬프트 | ✅ 필수 |
| `config.py` | 설정 파일 | ✅ 필수 |
| `data_structures.py` | 데이터 구조 | ✅ 필수 |
| `objective_function*.py` | 목적 함수 | ✅ 필수 |
| `answer_generator*.py` | 답변 생성 | ✅ 필수 |
| `corpus_manager.py` | 코퍼스 관리 | ⚠️ 필요시 |
| `evaluation_harness.py` | 평가 | ⚠️ 필요시 |

---

## 🔄 동기화 방법

### Method 1: 개별 파일 복사 (권장)

**수정한 파일만 복사:**

```bash
# Windows (PowerShell/CMD)
cp "C:\Users\jihoo\Desktop\jihoon_work_forder\MultiModalRag\SetSelection_MultiModal_RAG\src\fl_greedy_improved.py" "C:\Users\jihoo\Desktop\jihoon_work_forder\MultiModalRag\SetSelection_MultiModal_RAG\exp_real\colab_bge_experiment_FIXED\src_package\src\fl_greedy_improved.py"

# 여러 파일 한번에
cp "src\fl_greedy_improved.py" "exp_real\colab_bge_experiment_FIXED\src_package\src\fl_greedy_improved.py"
cp "src\unified_optimizer.py" "exp_real\colab_bge_experiment_FIXED\src_package\src\unified_optimizer.py"
cp "src\iri_extractor_2025.py" "exp_real\colab_bge_experiment_FIXED\src_package\src\iri_extractor_2025.py"
```

---

### Method 2: 스크립트 사용 (편리)

**동기화 스크립트 만들기:**

파일: `sync_to_colab.bat` (Windows) 또는 `sync_to_colab.sh` (Linux/Mac)

```bash
@echo off
REM Sync Main src to Colab src_package

set MAIN_SRC=src
set COLAB_SRC=exp_real\colab_bge_experiment_FIXED\src_package\src

echo Syncing files from %MAIN_SRC% to %COLAB_SRC%...

REM Core algorithm files
copy /Y "%MAIN_SRC%\fl_greedy.py" "%COLAB_SRC%\fl_greedy.py"
copy /Y "%MAIN_SRC%\fl_greedy_improved.py" "%COLAB_SRC%\fl_greedy_improved.py"
copy /Y "%MAIN_SRC%\fl_greedy_rigorous.py" "%COLAB_SRC%\fl_greedy_rigorous.py"
copy /Y "%MAIN_SRC%\unified_optimizer.py" "%COLAB_SRC%\unified_optimizer.py"

REM IRI extractor
copy /Y "%MAIN_SRC%\iri_extractor_2025.py" "%COLAB_SRC%\iri_extractor_2025.py"

REM Config and data structures
copy /Y "%MAIN_SRC%\config.py" "%COLAB_SRC%\config.py"
copy /Y "%MAIN_SRC%\data_structures.py" "%COLAB_SRC%\data_structures.py"

REM Objective function
copy /Y "%MAIN_SRC%\objective_function_v2.py" "%COLAB_SRC%\objective_function_v2.py"

REM Answer generator
copy /Y "%MAIN_SRC%\answer_generator_gpt.py" "%COLAB_SRC%\answer_generator_gpt.py"

echo Sync completed!
pause
```

**사용법:**
```bash
# Windows
.\sync_to_colab.bat

# Linux/Mac
./sync_to_colab.sh
```

---

### Method 3: Python 스크립트 (고급)

파일: `sync_to_colab.py`

```python
#!/usr/bin/env python3
"""
Sync Main src to Colab src_package
"""
import shutil
from pathlib import Path

# Paths
MAIN_SRC = Path("src")
COLAB_SRC = Path("exp_real/colab_bge_experiment_FIXED/src_package/src")

# Files to sync
FILES_TO_SYNC = [
    "fl_greedy.py",
    "fl_greedy_improved.py",
    "fl_greedy_rigorous.py",
    "unified_optimizer.py",
    "iri_extractor_2025.py",
    "config.py",
    "data_structures.py",
    "objective_function_v2.py",
    "answer_generator_gpt.py",
]

def sync_files():
    """Sync files from Main to Colab"""
    print("Syncing files from Main src to Colab src_package...")

    for filename in FILES_TO_SYNC:
        src_file = MAIN_SRC / filename
        dst_file = COLAB_SRC / filename

        if src_file.exists():
            shutil.copy2(src_file, dst_file)
            print(f"  ✓ {filename}")
        else:
            print(f"  ✗ {filename} (not found)")

    print("\nSync completed!")

if __name__ == "__main__":
    sync_files()
```

**사용법:**
```bash
python sync_to_colab.py
```

---

## ✅ 동기화 체크리스트

### 코드 수정 후 반드시 확인:

- [ ] 1. Main `src/`에서 코드 수정 완료
- [ ] 2. Syntax check 통과 (`python -m py_compile`)
- [ ] 3. Colab `src_package/src/`로 파일 복사
- [ ] 4. 복사 확인 (파일 크기, 수정 시간)
- [ ] 5. Import 테스트 (Colab에서)

```python
# Import 테스트
from src.fl_greedy_improved import ImprovedFLGreedy
from src.unified_optimizer import UnifiedOptimizer
print("Import successful!")
```

---

## 📝 동기화 로그 (최근)

### 2025-10-28

**수정 파일:**
1. `fl_greedy_improved.py`
   - Multi-hop bridge detection 추가 (`_compute_bridge_score()`)
   - Entity importance scoring 추가 (`_score_entity_importance()`)
   - Content-level redundancy 개선
   - Stopwords 하드코딩 제거

2. `unified_optimizer.py`
   - ImprovedFLGreedy 통합
   - `method="fl_improved"` 라우팅
   - Fallback 설정

3. `iri_extractor_2025.py`
   - 프롬프트에 entity ordering 지시 추가
   - 예시 수정 (importance annotation)

**동기화 상태:**
- ✅ Main → Colab 복사 완료
- ✅ Syntax check 통과
- ✅ Integration test 통과

---

## 🚨 주의사항

### 1. 항상 Main → Colab 방향으로만

```
✅ 올바른 흐름:
Main (개발) → Colab (실험)

❌ 잘못된 흐름:
Colab (수정) → Main (복사)
```

**이유:** Main이 항상 최신 버전이어야 함 (Git 버전 관리)

---

### 2. 실험 전 동기화 확인

```bash
# 실험 실행 전 체크
cd exp_real/colab_bge_experiment_FIXED
python -c "from src.fl_greedy_improved import ImprovedFLGreedy; print('OK')"

# 버전 확인 (파일 수정 시간)
ls -l src_package/src/fl_greedy_improved.py
ls -l ../../src/fl_greedy_improved.py
# → 두 파일의 수정 시간이 같아야 함!
```

---

### 3. Git Commit 전 동기화

```bash
# Git commit 전에 항상 동기화
./sync_to_colab.bat

# Git add (양쪽 모두)
git add src/fl_greedy_improved.py
git add exp_real/colab_bge_experiment_FIXED/src_package/src/fl_greedy_improved.py

# Commit
git commit -m "Add entity importance scoring to improved FL greedy"
```

---

## 🔍 동기화 검증 방법

### Method 1: 파일 비교 (간단)

```bash
# Windows
fc src\fl_greedy_improved.py exp_real\colab_bge_experiment_FIXED\src_package\src\fl_greedy_improved.py

# Linux/Mac
diff src/fl_greedy_improved.py exp_real/colab_bge_experiment_FIXED/src_package/src/fl_greedy_improved.py
```

**결과:**
- 차이 없음 → ✅ 동기화 완료
- 차이 있음 → ❌ 다시 복사 필요

---

### Method 2: Hash 비교 (정확)

```python
import hashlib

def file_hash(filepath):
    """Calculate SHA256 hash of file"""
    with open(filepath, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()

# 비교
main_hash = file_hash("src/fl_greedy_improved.py")
colab_hash = file_hash("exp_real/colab_bge_experiment_FIXED/src_package/src/fl_greedy_improved.py")

if main_hash == colab_hash:
    print("✅ Files are identical")
else:
    print("❌ Files are different!")
```

---

## 📚 참고: 디렉토리 구조

```
SetSelection_MultiModal_RAG/
│
├── src/                              # Main 소스 (개발용)
│   ├── fl_greedy.py
│   ├── fl_greedy_improved.py        # ← 여기서 개발
│   ├── unified_optimizer.py
│   ├── iri_extractor_2025.py
│   └── ...
│
├── exp_real/
│   └── colab_bge_experiment_FIXED/  # Colab 실험용
│       ├── experiment_hotpotqa_bge.py  # 실험 스크립트
│       ├── src_package/
│       │   ├── setup.py
│       │   └── src/
│       │       ├── fl_greedy.py
│       │       ├── fl_greedy_improved.py  # ← 여기로 복사
│       │       ├── unified_optimizer.py
│       │       ├── iri_extractor_2025.py
│       │       └── ...
│       └── ...
│
└── sync_to_colab.bat                # 동기화 스크립트
```

---

## 🎯 Quick Reference

### 수정 후 동기화 (3-step)

```bash
# 1. Main에서 개발
code src/fl_greedy_improved.py

# 2. 복사
cp src/fl_greedy_improved.py exp_real/colab_bge_experiment_FIXED/src_package/src/

# 3. 확인
python -c "from src.fl_greedy_improved import ImprovedFLGreedy; print('OK')"
```

### 실험 전 체크 (1-step)

```bash
# Colab에서 import 테스트
cd exp_real/colab_bge_experiment_FIXED
python -c "from src.fl_greedy_improved import ImprovedFLGreedy; print('Ready!')"
```

---

## ❓ FAQ

**Q: 왜 두 개의 디렉토리가 필요한가요?**
A: 개발(Main)과 실험(Colab)을 분리하여 안정적인 배포를 위해서입니다.

**Q: 매번 수동으로 복사해야 하나요?**
A: `sync_to_colab.bat` 스크립트를 사용하면 자동화할 수 있습니다.

**Q: Colab에서 직접 수정하면 안 되나요?**
A: 안 됩니다! 항상 Main에서 수정하고 Colab으로 복사해야 버전 관리가 됩니다.

**Q: 동기화를 깜빡했는데 실험을 돌렸어요?**
A: 결과가 구버전 코드 기준이므로, 동기화 후 다시 실험해야 합니다.

**Q: 어떤 파일들을 동기화해야 하나요?**
A: 위의 "동기화가 필요한 파일 목록" 표를 참고하세요. 일반적으로 `fl_greedy*.py`, `unified_optimizer.py`, `iri_extractor*.py` 등입니다.

---

## 📌 Remember

```
개발 (Main) → 복사 → 실험 (Colab) → 결과
    ↓                                  ↓
  Git Commit                      분석 & 피드백
```

**항상 Main이 최신이어야 합니다!**
