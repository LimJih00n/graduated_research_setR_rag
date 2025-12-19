# 동기화 Quick Reference

## 🚀 Quick Start

### 코드 수정 후 바로 동기화 (3초)

```bash
# Windows
.\sync_to_colab.bat

# Python (모든 OS)
python sync_to_colab.py
```

---

## 📋 체크리스트

수정 후 반드시 확인:

```
☐ Main src/에서 코드 수정
☐ 동기화 스크립트 실행
☐ Import 테스트 통과
☐ 실험 실행
```

---

## 📂 두 개의 디렉토리

```
Main (개발):    src/
                ↓ 복사
Colab (실험):   exp_real/colab_bge_experiment_FIXED/src_package/src/
```

**규칙:** 항상 Main → Colab 방향으로만!

---

## 🔥 최근 수정 파일 (2025-10-28)

- `fl_greedy_improved.py` - Bridge detection, Entity importance
- `unified_optimizer.py` - ImprovedFLGreedy 통합
- `iri_extractor_2025.py` - 프롬프트 수정 (entity ordering)

✅ 모두 동기화 완료

---

## ⚡ 개별 파일 복사 (빠른 방법)

```bash
# 한 파일만 수정했을 때
cp src\fl_greedy_improved.py exp_real\colab_bge_experiment_FIXED\src_package\src\fl_greedy_improved.py
```

---

## ✅ 동기화 확인

```python
# Import 테스트
python -c "from src.fl_greedy_improved import ImprovedFLGreedy; print('OK')"
```

---

## 🚨 주의

- ❌ Colab에서 직접 수정하지 마세요!
- ❌ 동기화 없이 실험 돌리지 마세요!
- ✅ 항상 Main에서 개발 → Colab으로 복사

---

## 📚 자세한 내용

전체 가이드: `SYNC_DIRECTORIES_GUIDE.md`
