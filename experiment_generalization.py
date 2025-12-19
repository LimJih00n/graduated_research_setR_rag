#!/usr/bin/env python3
"""
Comprehensive Generalization Experiment for Simple ICAS

Tests Simple ICAS vs Top-k baseline across:
- 3 datasets: HotpotQA, MuSiQue, MultiHop-RAG
- 3 k values: 5, 10, 15
- 100 samples per configuration

Goal: Verify that Simple ICAS generalizes without dataset-specific tuning
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import argparse
import numpy as np
from scipy import stats

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger

# Import experiment module
from experiment_multihop_rag import (
    run_experiment,
    analyze_results,
    analyze_by_type,
    print_summary,
    print_by_type_summary
)


def extract_sample_data(results, methods: List[str]) -> Dict[str, Dict[str, List[float]]]:
    """Extract per-sample EM and F1 scores for each method."""
    from collections import defaultdict

    # Group results by query_id and method
    question_results = defaultdict(dict)
    for r in results:
        question_results[r.query_id][r.method] = {
            'em': r.em,
            'f1': r.f1,
            'sp_recall': r.sp_recall
        }

    # Extract aligned arrays for each method
    sample_data = {m: {'em': [], 'f1': [], 'sp_recall': []} for m in methods}

    for qid in sorted(question_results.keys()):
        q_data = question_results[qid]
        # Only include if all methods have results for this question
        if all(m in q_data for m in methods):
            for m in methods:
                sample_data[m]['em'].append(q_data[m]['em'])
                sample_data[m]['f1'].append(q_data[m]['f1'])
                sample_data[m]['sp_recall'].append(q_data[m]['sp_recall'])

    return sample_data


def compute_pvalues(sample_data: Dict, baseline: str = 'top_k') -> Dict[str, Dict[str, float]]:
    """Compute paired t-test p-values comparing each method to baseline."""
    p_values = {}

    if baseline not in sample_data:
        return p_values

    baseline_em = np.array(sample_data[baseline]['em'])
    baseline_f1 = np.array(sample_data[baseline]['f1'])

    for method, data in sample_data.items():
        if method == baseline:
            continue

        method_em = np.array(data['em'])
        method_f1 = np.array(data['f1'])

        if len(method_em) < 2:
            continue

        # Paired t-test (same questions, different methods)
        try:
            _, p_em = stats.ttest_rel(method_em, baseline_em)
            _, p_f1 = stats.ttest_rel(method_f1, baseline_f1)

            p_values[method] = {
                'em_vs_baseline': float(p_em),
                'f1_vs_baseline': float(p_f1),
                'em_significant': p_em < 0.05,
                'f1_significant': p_f1 < 0.05,
                'em_diff': float(np.mean(method_em) - np.mean(baseline_em)),
                'f1_diff': float(np.mean(method_f1) - np.mean(baseline_f1))
            }
        except Exception as e:
            logger.warning(f"Failed to compute p-value for {method}: {e}")

    return p_values


# Dataset configurations
DATASETS = {
    'hotpotqa': {
        'path': 'datasets/evaluation/hotpot_dev.json',
        'name': 'HotpotQA Distractor',
        'num_docs': 10,  # 2 gold + 8 distractors
        'description': '2-hop reasoning with distractors'
    },
    'musique': {
        'path': 'datasets/musique/data/musique_full_v1.0_dev.jsonl',
        'name': 'MuSiQue',
        'num_docs': 20,  # Variable, typically 20
        'description': '2-4 hop multi-step reasoning'
    },
    'multihop_rag': {
        'path': 'datasets/multihop_rag/multihop_rag_hotpot_format.json',
        'name': 'MultiHop-RAG',
        'num_docs': 10,  # News articles
        'description': 'News articles with temporal/comparison queries'
    }
}


def run_generalization_experiment(
    num_samples: int = 100,
    k_values: List[int] = [5, 10, 15],
    methods: List[str] = ['top_k', 'simple_icas'],
    datasets: List[str] = None,
    output_dir: str = 'results/generalization',
    api_model: str = 'gpt-4o-mini'
) -> Dict[str, Any]:
    """
    Run comprehensive generalization experiment.

    Args:
        num_samples: Samples per dataset
        k_values: List of k values to test
        methods: Methods to compare
        datasets: Dataset keys to test (default: all)
        output_dir: Output directory
        api_model: API model for answer generation

    Returns:
        Comprehensive results dictionary
    """
    if datasets is None:
        datasets = list(DATASETS.keys())

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Timestamp for this run
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    all_results = {
        'config': {
            'timestamp': timestamp,
            'num_samples': num_samples,
            'k_values': k_values,
            'methods': methods,
            'datasets': datasets,
            'api_model': api_model
        },
        'by_dataset': {},
        'by_k': {},
        'overall': {}
    }

    total_experiments = len(datasets) * len(k_values)
    current = 0

    logger.info("=" * 80)
    logger.info("COMPREHENSIVE GENERALIZATION EXPERIMENT")
    logger.info("=" * 80)
    logger.info(f"  Datasets: {datasets}")
    logger.info(f"  K values: {k_values}")
    logger.info(f"  Methods: {methods}")
    logger.info(f"  Samples per config: {num_samples}")
    logger.info(f"  Total experiments: {total_experiments}")
    logger.info(f"  Estimated time: {total_experiments * num_samples * 2 // 60} minutes")
    logger.info("=" * 80)

    # Run experiments
    for dataset_key in datasets:
        dataset_info = DATASETS[dataset_key]
        logger.info(f"\n{'='*60}")
        logger.info(f"DATASET: {dataset_info['name']}")
        logger.info(f"  Path: {dataset_info['path']}")
        logger.info(f"  Description: {dataset_info['description']}")
        logger.info(f"{'='*60}")

        all_results['by_dataset'][dataset_key] = {
            'info': dataset_info,
            'by_k': {}
        }

        for k in k_values:
            current += 1
            logger.info(f"\n[{current}/{total_experiments}] {dataset_key} k={k}")
            logger.info("-" * 40)

            try:
                # Run experiment
                results = run_experiment(
                    num_samples=num_samples,
                    k=k,
                    methods=methods,
                    use_answer_generation=True,
                    api_model=api_model,
                    data_path=dataset_info['path']
                )

                # Analyze results
                summary = analyze_results(results)
                type_summary = analyze_by_type(results)

                # Extract per-sample data for statistical tests
                sample_data = extract_sample_data(results, methods)

                # Compute p-values vs baseline (top_k)
                p_values = compute_pvalues(sample_data, baseline='top_k')

                # Store results
                all_results['by_dataset'][dataset_key]['by_k'][k] = {
                    'summary': summary,
                    'by_type': type_summary,
                    'p_values': p_values,
                    'num_results': len(results)
                }

                # Print intermediate results
                print_summary(summary)
                if p_values:
                    print("\n  Statistical Significance (vs top_k):")
                    for method, pv in p_values.items():
                        sig = "*" if pv['em_significant'] else ""
                        print(f"    {method}: EM p={pv['em_vs_baseline']:.4f}{sig} "
                              f"(diff={pv['em_diff']:+.1%}), "
                              f"F1 p={pv['f1_vs_baseline']:.4f}")

                # Save intermediate checkpoint
                checkpoint_path = output_path / f'checkpoint_{timestamp}.json'
                with open(checkpoint_path, 'w', encoding='utf-8') as f:
                    json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
                logger.info(f"Checkpoint saved: {checkpoint_path}")

            except Exception as e:
                logger.error(f"Experiment failed for {dataset_key} k={k}: {e}")
                import traceback
                traceback.print_exc()
                all_results['by_dataset'][dataset_key]['by_k'][k] = {
                    'error': str(e)
                }

    # Aggregate results
    all_results['aggregated'] = aggregate_results(all_results, methods, k_values, datasets)

    # Save final results
    final_path = output_path / f'generalization_results_{timestamp}.json'
    with open(final_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"\nFinal results saved: {final_path}")

    # Print comprehensive summary
    print_comprehensive_summary(all_results, methods, k_values, datasets)

    return all_results


def aggregate_results(
    all_results: Dict,
    methods: List[str],
    k_values: List[int],
    datasets: List[str]
) -> Dict:
    """Aggregate results across all experiments."""
    import numpy as np

    aggregated = {
        'by_method': {m: {'em': [], 'f1': [], 'sp_recall': [], 'tokens': []} for m in methods},
        'by_k': {k: {m: {'em': [], 'f1': [], 'sp_recall': [], 'tokens': []} for m in methods} for k in k_values},
        'by_dataset': {d: {m: {'em': [], 'f1': [], 'sp_recall': [], 'tokens': []} for m in methods} for d in datasets}
    }

    for dataset_key in datasets:
        dataset_results = all_results['by_dataset'].get(dataset_key, {})
        by_k = dataset_results.get('by_k', {})

        for k in k_values:
            k_results = by_k.get(k, {})
            summary = k_results.get('summary', {})

            for method in methods:
                if method in summary:
                    stats = summary[method]

                    # By method (overall)
                    aggregated['by_method'][method]['em'].append(stats.get('avg_em', 0))
                    aggregated['by_method'][method]['f1'].append(stats.get('avg_f1', 0))
                    aggregated['by_method'][method]['sp_recall'].append(stats.get('avg_sp_recall', 0))
                    aggregated['by_method'][method]['tokens'].append(stats.get('avg_tokens', 0))

                    # By k
                    aggregated['by_k'][k][method]['em'].append(stats.get('avg_em', 0))
                    aggregated['by_k'][k][method]['f1'].append(stats.get('avg_f1', 0))
                    aggregated['by_k'][k][method]['sp_recall'].append(stats.get('avg_sp_recall', 0))
                    aggregated['by_k'][k][method]['tokens'].append(stats.get('avg_tokens', 0))

                    # By dataset
                    aggregated['by_dataset'][dataset_key][method]['em'].append(stats.get('avg_em', 0))
                    aggregated['by_dataset'][dataset_key][method]['f1'].append(stats.get('avg_f1', 0))
                    aggregated['by_dataset'][dataset_key][method]['sp_recall'].append(stats.get('avg_sp_recall', 0))
                    aggregated['by_dataset'][dataset_key][method]['tokens'].append(stats.get('avg_tokens', 0))

    # Compute averages
    final = {
        'overall': {},
        'by_k': {},
        'by_dataset': {}
    }

    # Overall averages
    for method in methods:
        metrics = aggregated['by_method'][method]
        final['overall'][method] = {
            'avg_em': np.mean(metrics['em']) if metrics['em'] else 0,
            'avg_f1': np.mean(metrics['f1']) if metrics['f1'] else 0,
            'avg_sp_recall': np.mean(metrics['sp_recall']) if metrics['sp_recall'] else 0,
            'avg_tokens': np.mean(metrics['tokens']) if metrics['tokens'] else 0,
            'std_em': np.std(metrics['em']) if metrics['em'] else 0,
            'std_sp_recall': np.std(metrics['sp_recall']) if metrics['sp_recall'] else 0
        }

    # By k averages
    for k in k_values:
        final['by_k'][k] = {}
        for method in methods:
            metrics = aggregated['by_k'][k][method]
            final['by_k'][k][method] = {
                'avg_em': np.mean(metrics['em']) if metrics['em'] else 0,
                'avg_f1': np.mean(metrics['f1']) if metrics['f1'] else 0,
                'avg_sp_recall': np.mean(metrics['sp_recall']) if metrics['sp_recall'] else 0,
                'avg_tokens': np.mean(metrics['tokens']) if metrics['tokens'] else 0
            }

    # By dataset averages
    for dataset in datasets:
        final['by_dataset'][dataset] = {}
        for method in methods:
            metrics = aggregated['by_dataset'][dataset][method]
            final['by_dataset'][dataset][method] = {
                'avg_em': np.mean(metrics['em']) if metrics['em'] else 0,
                'avg_f1': np.mean(metrics['f1']) if metrics['f1'] else 0,
                'avg_sp_recall': np.mean(metrics['sp_recall']) if metrics['sp_recall'] else 0,
                'avg_tokens': np.mean(metrics['tokens']) if metrics['tokens'] else 0
            }

    return final


def print_comprehensive_summary(
    all_results: Dict,
    methods: List[str],
    k_values: List[int],
    datasets: List[str]
):
    """Print comprehensive summary of all results."""

    aggregated = all_results.get('aggregated', {})

    print("\n" + "=" * 90)
    print("COMPREHENSIVE GENERALIZATION RESULTS")
    print("=" * 90)

    # Overall comparison
    print("\n1. OVERALL COMPARISON (averaged across all datasets and k values)")
    print("-" * 70)
    print(f"{'Method':<15} {'EM':<10} {'F1':<10} {'SP_Recall':<12} {'Tokens':<10} {'EM_std':<10}")
    print("-" * 70)

    overall = aggregated.get('overall', {})
    baseline_em = overall.get('top_k', {}).get('avg_em', 0)
    baseline_sp = overall.get('top_k', {}).get('avg_sp_recall', 0)
    baseline_tokens = overall.get('top_k', {}).get('avg_tokens', 1)

    for method in methods:
        stats = overall.get(method, {})
        em_diff = stats.get('avg_em', 0) - baseline_em
        sp_diff = stats.get('avg_sp_recall', 0) - baseline_sp
        token_pct = ((stats.get('avg_tokens', 0) - baseline_tokens) / baseline_tokens * 100) if baseline_tokens else 0

        print(f"{method:<15} {stats.get('avg_em', 0):.1%}      {stats.get('avg_f1', 0):.1%}      "
              f"{stats.get('avg_sp_recall', 0):.1%}        {stats.get('avg_tokens', 0):.0f}       "
              f"{stats.get('std_em', 0):.2%}")

    # Delta
    if 'simple_icas' in overall and 'top_k' in overall:
        simple = overall['simple_icas']
        top_k = overall['top_k']
        print("-" * 70)
        print(f"{'simple_icas vs top_k:':<15} "
              f"{simple.get('avg_em', 0) - top_k.get('avg_em', 0):+.1%}     "
              f"{simple.get('avg_f1', 0) - top_k.get('avg_f1', 0):+.1%}     "
              f"{simple.get('avg_sp_recall', 0) - top_k.get('avg_sp_recall', 0):+.1%}       "
              f"{(simple.get('avg_tokens', 0) - top_k.get('avg_tokens', 0)) / top_k.get('avg_tokens', 1) * 100:+.1f}%")

    # By K
    print("\n2. RESULTS BY K VALUE")
    print("-" * 70)

    by_k = aggregated.get('by_k', {})
    for k in k_values:
        print(f"\n  k={k}:")
        k_stats = by_k.get(k, {})
        for method in methods:
            stats = k_stats.get(method, {})
            print(f"    {method:<15} EM={stats.get('avg_em', 0):.1%}  F1={stats.get('avg_f1', 0):.1%}  "
                  f"SP_Recall={stats.get('avg_sp_recall', 0):.1%}  Tokens={stats.get('avg_tokens', 0):.0f}")

    # By Dataset
    print("\n3. RESULTS BY DATASET")
    print("-" * 70)

    by_dataset = aggregated.get('by_dataset', {})
    for dataset in datasets:
        print(f"\n  {DATASETS[dataset]['name']}:")
        ds_stats = by_dataset.get(dataset, {})
        for method in methods:
            stats = ds_stats.get(method, {})
            print(f"    {method:<15} EM={stats.get('avg_em', 0):.1%}  F1={stats.get('avg_f1', 0):.1%}  "
                  f"SP_Recall={stats.get('avg_sp_recall', 0):.1%}  Tokens={stats.get('avg_tokens', 0):.0f}")

    # Generalization score
    print("\n4. GENERALIZATION ANALYSIS")
    print("-" * 70)

    for method in methods:
        # Check consistency across datasets
        dataset_ems = []
        for dataset in datasets:
            ds_stats = by_dataset.get(dataset, {}).get(method, {})
            dataset_ems.append(ds_stats.get('avg_em', 0))

        if dataset_ems:
            import numpy as np
            mean_em = np.mean(dataset_ems)
            std_em = np.std(dataset_ems)
            consistency = 1 - (std_em / mean_em) if mean_em > 0 else 0

            print(f"  {method}:")
            print(f"    Cross-dataset EM std: {std_em:.2%}")
            print(f"    Consistency score: {consistency:.1%} (higher = more consistent)")

    print("\n" + "=" * 90)


def main():
    parser = argparse.ArgumentParser(description='Comprehensive Generalization Experiment')
    parser.add_argument('--samples', type=int, default=100, help='Samples per configuration')
    parser.add_argument('--k-values', nargs='+', type=int, default=[5, 10, 15], help='K values to test')
    parser.add_argument('--methods', nargs='+', default=['top_k', 'simple_icas'], help='Methods to compare')
    parser.add_argument('--datasets', nargs='+', default=None, help='Datasets to test (default: all)')
    parser.add_argument('--output', type=str, default='results/generalization', help='Output directory')
    parser.add_argument('--model', type=str, default='gpt-4o-mini', help='API model')

    args = parser.parse_args()

    results = run_generalization_experiment(
        num_samples=args.samples,
        k_values=args.k_values,
        methods=args.methods,
        datasets=args.datasets,
        output_dir=args.output,
        api_model=args.model
    )

    logger.info("Experiment completed!")


if __name__ == "__main__":
    main()
