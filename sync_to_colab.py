#!/usr/bin/env python3
"""
Sync Main src to Colab src_package

Usage:
    python sync_to_colab.py
"""
import shutil
from pathlib import Path
import sys

# Paths
MAIN_SRC = Path("src")
COLAB_SRC = Path("exp_real/colab_bge_experiment_FIXED/src_package/src")

# Files to sync (order matters for display)
FILES_TO_SYNC = [
    # Core algorithm files
    ("FL Greedy", [
        "fl_greedy.py",
        "fl_greedy_improved.py",
        "fl_greedy_rigorous.py",
        "fl_greedy_variants.py",
    ]),
    # Optimizer
    ("Optimizer", [
        "unified_optimizer.py",
    ]),
    # IRI extractor
    ("IRI Extractor", [
        "iri_extractor_2025.py",
    ]),
    # Config
    ("Config", [
        "config.py",
    ]),
    # Data structures
    ("Data Structures", [
        "data_structures.py",
    ]),
    # Objective function
    ("Objective Function", [
        "objective_function_v2.py",
    ]),
    # Answer generator
    ("Answer Generator", [
        "answer_generator_gpt.py",
    ]),
    # Corpus manager
    ("Corpus Manager", [
        "corpus_manager.py",
    ]),
    # Searcher
    ("Searcher", [
        "bm25_searcher_fast.py",
    ]),
]


def sync_files():
    """Sync files from Main to Colab"""
    print()
    print("=" * 50)
    print("  Syncing src to Colab src_package")
    print("=" * 50)
    print()
    print(f"Source: {MAIN_SRC}")
    print(f"Target: {COLAB_SRC}")
    print()

    total_files = 0
    synced_files = 0
    missing_files = []

    for i, (category, files) in enumerate(FILES_TO_SYNC, 1):
        print(f"[{i}/{len(FILES_TO_SYNC)}] Syncing {category}...")

        for filename in files:
            total_files += 1
            src_file = MAIN_SRC / filename
            dst_file = COLAB_SRC / filename

            if src_file.exists():
                shutil.copy2(src_file, dst_file)
                print(f"  ✓ {filename}")
                synced_files += 1
            else:
                print(f"  ✗ {filename} (not found)")
                missing_files.append(filename)

    print()
    print("=" * 50)
    print(f"  Sync Completed: {synced_files}/{total_files} files")
    print("=" * 50)
    print()

    # Report missing files
    if missing_files:
        print("⚠️  Missing files:")
        for filename in missing_files:
            print(f"  - {filename}")
        print()

    # Verification
    print("Verifying imports...")
    try:
        sys.path.insert(0, str(MAIN_SRC.parent))
        from src.fl_greedy_improved import ImprovedFLGreedy
        from src.unified_optimizer import UnifiedOptimizer
        print("  ✓ Import test: PASSED")
    except Exception as e:
        print(f"  ✗ Import test: FAILED")
        print(f"    Error: {e}")

    print()


if __name__ == "__main__":
    try:
        sync_files()
    except KeyboardInterrupt:
        print("\n\nSync cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        sys.exit(1)
