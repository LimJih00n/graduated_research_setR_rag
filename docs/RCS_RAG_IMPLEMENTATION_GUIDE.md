# RCS-RAG Implementation Guide

**작성일**: 2025-11-22
**상태**: Ready for Implementation

---

## 🎯 Overview

이 가이드는 **RCS-RAG** (Re-rank, Compress, Select for RAG)를 단계별로 구현하는 방법을 설명합니다.

---

## 📦 구현된 모듈

### ✅ 완료된 파일

1. **`src/sentence_reranker.py`** - Stage 1: Sentence-Level Re-ranking
   - 문서를 문장 단위로 분해
   - Multi-signal scoring (entity, query, SF, position)
   - Global re-ranking

2. **`src/selective_compressor.py`** - Stage 2: Selective Compression
   - Extractive compression (top-k sentences)
   - Abstractive compression (LLM-based, optional)
   - Adaptive compression ratio

3. **`src/rcs_pipeline.py`** - Integration Pipeline
   - 3-stage pipeline orchestration
   - Compression-aware FL Greedy
   - Metrics computation

### 📝 필요한 추가 작업

1. **`src/unified_optimizer.py` 수정** - RCS method 추가
2. **실험 스크립트 작성** - `experiment_rcs_rag.py`
3. **Config 업데이트** - RCS-specific configurations
4. **테스트 작성** - Unit tests for each stage

---

## 🔧 Step-by-Step Implementation

### Step 1: unified_optimizer.py 수정

`src/unified_optimizer.py`에 RCS 메서드 추가:

```python
# Add import at top
from .rcs_pipeline import RCSPipeline

# In __init__ method
def __init__(self, config: OptimizationConfig, mode: str = 'fixed', ...):
    ...
    # Add RCS pipeline
    self.rcs_pipeline = RCSPipeline(
        config=config,
        compression_mode='extractive',  # or 'abstractive'
        compression_ratio=0.5
    )

# In optimize method
def optimize(self, candidates, iri, history, k, method, query):
    ...
    elif method == 'rcs':
        # RCS-RAG pipeline
        rcs_result = self.rcs_pipeline.run(
            candidates=candidates,
            iri=iri,
            query=query,
            k=k
        )

        return SetSelectionResult(
            selected=set(rcs_result.selected_documents),
            scores={doc.id: doc.score for doc in rcs_result.selected_documents},
            metadata={
                'method': 'rcs',
                'metrics': rcs_result.metrics,
                'timing': rcs_result.timing
            }
        )
```

### Step 2: Config 업데이트

`src/config.py`에 RCS 설정 추가:

```python
@dataclass
class OptimizationConfig:
    ...

    # RCS-specific configurations
    rcs_compression_mode: str = 'extractive'  # 'extractive' or 'abstractive'
    rcs_compression_ratio: float = 0.5
    rcs_enable_stage1: bool = True
    rcs_enable_stage2: bool = True
    rcs_enable_stage3: bool = True

    # Sentence re-ranking weights
    rcs_entity_weight: float = 0.40
    rcs_query_weight: float = 0.30
    rcs_sf_weight: float = 0.20
    rcs_position_weight: float = 0.10
```

### Step 3: 실험 스크립트 작성

`experiment_rcs_rag.py` 생성:

```python
#!/usr/bin/env python3
"""
RCS-RAG Experiment Script
Compare RCS-RAG with baseline methods
"""

import json
import argparse
from pathlib import Path
from loguru import logger

from src.data_loaders import UnifiedDataManager
from src.corpus_manager import UnifiedCorpusManager, CorpusConfig
from src.candidate_generator import CandidateGenerator
from src.unified_optimizer import UnifiedOptimizer
from src.config import OptimizationConfig
from src.iri_extractor_2025 import IRI2025Extractor
from src.evaluation_harness import EvaluationHarness


def run_experiment(
    dataset: str = 'hotpotqa',
    method: str = 'rcs',
    num_samples: int = 100,
    k: int = 5,
    compression_mode: str = 'extractive',
    compression_ratio: float = 0.5
):
    """
    Run RCS-RAG experiment
    """
    logger.info(f"Starting RCS-RAG experiment on {dataset}")

    # Initialize components
    data_manager = UnifiedDataManager()
    corpus_manager = UnifiedCorpusManager(CorpusConfig())
    candidate_generator = CandidateGenerator(corpus_manager)
    iri_extractor = IRI2025Extractor()

    # Load dataset
    queries = data_manager.load_dataset(dataset, split='dev')[:num_samples]

    # Initialize optimizer with RCS
    config = OptimizationConfig(
        rcs_compression_mode=compression_mode,
        rcs_compression_ratio=compression_ratio
    )
    optimizer = UnifiedOptimizer(config, mode='fixed')

    # Run experiments
    results = []

    for i, query_data in enumerate(queries):
        query = query_data['question']
        gold_answer = query_data.get('answer', '')

        logger.info(f"\n[{i+1}/{len(queries)}] {query}")

        # Extract IRI
        iri = iri_extractor.extract(query)

        # Generate candidates
        candidates = candidate_generator.generate(query, top_k=50)

        # Optimize with RCS
        result = optimizer.optimize(
            candidates=candidates,
            iri=iri,
            k=k,
            method=method,
            query=query
        )

        # Evaluate
        selected_docs = list(result.selected)

        metrics = {
            'query': query,
            'num_selected': len(selected_docs),
            'total_tokens': result.metadata['metrics']['total_tokens'],
            'avg_compression_ratio': result.metadata['metrics'].get('avg_compression_ratio', 1.0),
            'timing': result.metadata['timing']
        }

        # Check SF recall (if available)
        if 'supporting_facts' in query_data:
            sf_titles = set(sf[0] for sf in query_data['supporting_facts'])
            selected_titles = set(doc.metadata.get('title', '') for doc in selected_docs)
            sf_recall = len(sf_titles & selected_titles) / len(sf_titles) if sf_titles else 0
            metrics['sf_recall'] = sf_recall

        results.append(metrics)

        logger.info(f"  Selected: {metrics['num_selected']} docs")
        logger.info(f"  Tokens: {metrics['total_tokens']}")
        if 'sf_recall' in metrics:
            logger.info(f"  SF Recall: {metrics['sf_recall']:.2%}")

    # Aggregate results
    avg_metrics = {
        'num_samples': len(results),
        'avg_selected': sum(r['num_selected'] for r in results) / len(results),
        'avg_tokens': sum(r['total_tokens'] for r in results) / len(results),
        'avg_compression_ratio': sum(r.get('avg_compression_ratio', 1.0) for r in results) / len(results),
        'avg_sf_recall': sum(r.get('sf_recall', 0) for r in results) / len(results) if any('sf_recall' in r for r in results) else None,
        'avg_time': sum(r['timing']['total'] for r in results) / len(results)
    }

    # Save results
    output_dir = Path('results') / 'rcs_rag'
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f'{dataset}_{method}_k{k}_{compression_mode}.json'
    with open(output_file, 'w') as f:
        json.dump({
            'config': {
                'dataset': dataset,
                'method': method,
                'k': k,
                'compression_mode': compression_mode,
                'compression_ratio': compression_ratio,
                'num_samples': num_samples
            },
            'aggregate': avg_metrics,
            'details': results
        }, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"Experiment Complete!")
    logger.info(f"{'='*60}")
    logger.info(f"Average Selected Docs: {avg_metrics['avg_selected']:.1f}")
    logger.info(f"Average Tokens: {avg_metrics['avg_tokens']:.0f}")
    logger.info(f"Average Compression Ratio: {avg_metrics['avg_compression_ratio']:.1%}")
    if avg_metrics['avg_sf_recall']:
        logger.info(f"Average SF Recall: {avg_metrics['avg_sf_recall']:.1%}")
    logger.info(f"Results saved to: {output_file}")
    logger.info(f"{'='*60}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RCS-RAG Experiment')
    parser.add_argument('--dataset', type=str, default='hotpotqa',
                       choices=['hotpotqa', 'musique', 'asqa', 'nq'])
    parser.add_argument('--method', type=str, default='rcs')
    parser.add_argument('--num_samples', type=int, default=100)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--compression_mode', type=str, default='extractive',
                       choices=['extractive', 'abstractive'])
    parser.add_argument('--compression_ratio', type=float, default=0.5)

    args = parser.parse_args()

    run_experiment(
        dataset=args.dataset,
        method=args.method,
        num_samples=args.num_samples,
        k=args.k,
        compression_mode=args.compression_mode,
        compression_ratio=args.compression_ratio
    )
```

### Step 4: Ablation Study 스크립트

`experiment_rcs_ablation.py`:

```python
#!/usr/bin/env python3
"""
RCS-RAG Ablation Study
Test different configurations and stage combinations
"""

import json
from pathlib import Path
from loguru import logger

from src.rcs_pipeline import RCSPipeline
from src.config import OptimizationConfig
# ... (same imports as above)


def run_ablation_study():
    """
    Test different configurations:
    1. Full RCS (all stages)
    2. RC (no set selection)
    3. RS (no compression)
    4. CS (no re-ranking)
    5. R only
    6. C only
    7. S only (baseline SetR)
    """

    configurations = [
        {'name': 'Full-RCS', 'stage1': True, 'stage2': True, 'stage3': True},
        {'name': 'RC-only', 'stage1': True, 'stage2': True, 'stage3': False},
        {'name': 'RS-only', 'stage1': True, 'stage2': False, 'stage3': True},
        {'name': 'CS-only', 'stage1': False, 'stage2': True, 'stage3': True},
        {'name': 'R-only', 'stage1': True, 'stage2': False, 'stage3': False},
        {'name': 'C-only', 'stage1': False, 'stage2': True, 'stage3': False},
        {'name': 'S-only', 'stage1': False, 'stage2': False, 'stage3': True},
    ]

    results = {}

    for config in configurations:
        logger.info(f"\n{'='*60}")
        logger.info(f"Testing: {config['name']}")
        logger.info(f"{'='*60}")

        # Run experiment with this configuration
        # ... (similar to run_experiment but with different stage settings)

    # Compare results
    # ... (generate comparison table)
```

---

## 🧪 Testing Plan

### Unit Tests

`tests/test_rcs_pipeline.py`:

```python
import pytest
from src.rcs_pipeline import RCSPipeline
from src.sentence_reranker import SentenceLevelReranker
from src.selective_compressor import SelectiveCompressor
from src.data_structures import Document, IRI
from src.config import OptimizationConfig


def test_sentence_reranker():
    """Test sentence-level re-ranking"""
    config = OptimizationConfig()
    reranker = SentenceLevelReranker(config)

    # Create test documents
    docs = [
        Document(id='1', text='Albert Einstein was born in Germany. He developed relativity theory.'),
        Document(id='2', text='Marie Curie won Nobel Prizes. She discovered radium.')
    ]

    # Create test IRI
    iri = IRI(
        entities=['Albert Einstein', 'relativity'],
        query_type='bridge'
    )

    # Re-rank
    scored = reranker.rerank_sentences(docs, iri, 'Who developed relativity?')

    # Check results
    assert len(scored) > 0
    assert scored[0].score > 0
    assert 'relativity' in scored[0].sentence.lower() or 'Einstein' in scored[0].sentence


def test_selective_compressor():
    """Test selective compression"""
    # ... (similar tests for compression)
    pass


def test_full_pipeline():
    """Test end-to-end RCS pipeline"""
    # ... (integration test)
    pass
```

---

## 📊 Evaluation Metrics

RCS-RAG를 평가할 때 다음 메트릭 사용:

### 효율성 (Efficiency)
- **Token Reduction**: Original vs Compressed token count
- **Compression Ratio**: Percentage of content retained
- **Runtime**: Time for each stage

### 효과성 (Effectiveness)
- **SF Recall**: Supporting Fact recall (HotpotQA)
- **F1 Score**: Answer accuracy
- **Coverage**: IRI aspect coverage
- **Diversity**: Document diversity

### 품질 (Quality)
- **Compression Quality**: Average compression quality score
- **Information Density**: Entities per 100 tokens

---

## 🚀 Quick Start

```bash
# 1. Install dependencies (if needed)
pip install loguru numpy scipy

# 2. Run quick test
python -c "
from src.rcs_pipeline import RCSPipeline
from src.config import OptimizationConfig
from src.data_structures import Document, IRI

config = OptimizationConfig()
pipeline = RCSPipeline(config, compression_mode='extractive')

docs = [Document(id='1', text='Test document...' * 100)]
iri = IRI(entities=['test'], query_type='factoid')

result = pipeline.run(docs, iri, 'Test query?', k=5)
print(f'Selected: {len(result.selected_documents)} documents')
print(f'Total tokens: {result.metrics[\"total_tokens\"]}')
"

# 3. Run full experiment
python experiment_rcs_rag.py --dataset hotpotqa --num_samples 100 --k 5

# 4. Run ablation study
python experiment_rcs_ablation.py
```

---

## 📈 Expected Timeline

- **Week 1**: Testing & Debugging
  - Unit tests for each module
  - Integration testing
  - Bug fixes

- **Week 2**: Experiments
  - HotpotQA baseline
  - MuSiQue experiments
  - Parameter tuning

- **Week 3**: Ablation & Analysis
  - Ablation study (7 configurations)
  - Compression ratio experiments (30%, 50%, 70%)
  - Result analysis

- **Week 4**: Paper Writing
  - Write methodology section
  - Create figures and tables
  - Draft paper

---

## 🔗 References

- [RECOMP Paper](https://arxiv.org/abs/2310.04408)
- [DSLR Paper](https://aclanthology.org/2024.knowledgenlp-1.6/)
- [SetR Repository](https://github.com/LGAI-Research/SetR)

---

**Next Action**: Run `experiment_rcs_rag.py` on HotpotQA!
