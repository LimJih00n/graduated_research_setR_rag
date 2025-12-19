#!/usr/bin/env python3
"""
Statistical Experiment for Set Selection Methods

Features:
- Paired t-test and Wilcoxon signed-rank test
- Bootstrap confidence intervals
- Effect size (Cohen's d)
- Publication-ready output format
- 1000 samples default for statistical power
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple
import argparse
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger

from experiment_multihop_rag import (
    run_experiment,
    analyze_results,
    analyze_by_type,
    print_summary,
)


# Dataset configurations
DATASETS = {
    'hotpotqa': {
        'path': 'datasets/evaluation/hotpot_dev.json',
        'name': 'HotpotQA',
        'num_docs': 10,
        'description': '2-hop reasoning'
    },
    'musique': {
        'path': 'datasets/musique/data/musique_full_v1.0_dev.jsonl',
        'name': 'MuSiQue',
        'num_docs': 20,
        'description': '2-4 hop reasoning'
    },
    'multihop_rag': {
        'path': 'datasets/multihop_rag/multihop_rag_hotpot_format.json',
        'name': 'MultiHop-RAG',
        'num_docs': 10,
        'description': 'News multi-hop'
    }
}


def extract_paired_data(results, methods: List[str]) -> Dict[str, Dict[str, List[float]]]:
    """Extract per-sample scores aligned by query_id."""
    from collections import defaultdict

    question_results = defaultdict(dict)
    for r in results:
        question_results[r.query_id][r.method] = {
            'em': r.em,
            'f1': r.f1,
            'sp_recall': r.sp_recall,
            'tokens': r.total_tokens
        }

    sample_data = {m: {'em': [], 'f1': [], 'sp_recall': [], 'tokens': []} for m in methods}

    for qid in sorted(question_results.keys()):
        q_data = question_results[qid]
        if all(m in q_data for m in methods):
            for m in methods:
                sample_data[m]['em'].append(q_data[m]['em'])
                sample_data[m]['f1'].append(q_data[m]['f1'])
                sample_data[m]['sp_recall'].append(q_data[m]['sp_recall'])
                sample_data[m]['tokens'].append(q_data[m]['tokens'])

    return sample_data


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Calculate Cohen's d effect size for paired samples."""
    diff = group1 - group2
    return np.mean(diff) / np.std(diff, ddof=1) if np.std(diff, ddof=1) > 0 else 0


def bootstrap_ci(data: np.ndarray, n_bootstrap: int = 1000, ci: float = 0.95) -> Tuple[float, float]:
    """Calculate bootstrap confidence interval."""
    n = len(data)
    if n < 2:
        return (np.mean(data), np.mean(data))

    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        bootstrap_means.append(np.mean(sample))

    alpha = (1 - ci) / 2
    lower = np.percentile(bootstrap_means, alpha * 100)
    upper = np.percentile(bootstrap_means, (1 - alpha) * 100)
    return (lower, upper)


def compute_statistics(sample_data: Dict, baseline: str = 'top_k') -> Dict[str, Dict]:
    """
    Compute comprehensive statistics comparing each method to baseline.

    Returns:
        Dict with p-values, effect sizes, confidence intervals
    """
    statistics = {}

    if baseline not in sample_data:
        return statistics

    baseline_em = np.array(sample_data[baseline]['em'])
    baseline_f1 = np.array(sample_data[baseline]['f1'])
    baseline_sp = np.array(sample_data[baseline]['sp_recall'])
    baseline_tokens = np.array(sample_data[baseline]['tokens'])

    n_samples = len(baseline_em)

    for method, data in sample_data.items():
        if method == baseline:
            # Baseline statistics
            statistics[method] = {
                'n_samples': n_samples,
                'em_mean': float(np.mean(baseline_em)),
                'em_std': float(np.std(baseline_em)),
                'em_ci': bootstrap_ci(baseline_em),
                'f1_mean': float(np.mean(baseline_f1)),
                'f1_std': float(np.std(baseline_f1)),
                'sp_recall_mean': float(np.mean(baseline_sp)),
                'tokens_mean': float(np.mean(baseline_tokens)),
                'is_baseline': True
            }
            continue

        method_em = np.array(data['em'])
        method_f1 = np.array(data['f1'])
        method_sp = np.array(data['sp_recall'])
        method_tokens = np.array(data['tokens'])

        if len(method_em) < 2:
            continue

        try:
            # Paired t-test
            t_stat_em, p_ttest_em = stats.ttest_rel(method_em, baseline_em)
            t_stat_f1, p_ttest_f1 = stats.ttest_rel(method_f1, baseline_f1)

            # Wilcoxon signed-rank test (non-parametric)
            # Handle case where differences might be all zeros
            em_diff = method_em - baseline_em
            f1_diff = method_f1 - baseline_f1

            if np.sum(em_diff != 0) > 0:
                _, p_wilcoxon_em = stats.wilcoxon(method_em, baseline_em)
            else:
                p_wilcoxon_em = 1.0

            if np.sum(f1_diff != 0) > 0:
                _, p_wilcoxon_f1 = stats.wilcoxon(method_f1, baseline_f1)
            else:
                p_wilcoxon_f1 = 1.0

            # Effect size (Cohen's d)
            d_em = cohens_d(method_em, baseline_em)
            d_f1 = cohens_d(method_f1, baseline_f1)

            # Bootstrap CI for the difference
            em_diff_ci = bootstrap_ci(em_diff)
            f1_diff_ci = bootstrap_ci(f1_diff)

            statistics[method] = {
                'n_samples': n_samples,

                # EM Statistics
                'em_mean': float(np.mean(method_em)),
                'em_std': float(np.std(method_em)),
                'em_ci': bootstrap_ci(method_em),
                'em_diff': float(np.mean(em_diff)),
                'em_diff_ci': em_diff_ci,
                'em_ttest_p': float(p_ttest_em),
                'em_wilcoxon_p': float(p_wilcoxon_em),
                'em_cohens_d': float(d_em),
                'em_significant_001': p_ttest_em < 0.001,
                'em_significant_005': p_ttest_em < 0.05,

                # F1 Statistics
                'f1_mean': float(np.mean(method_f1)),
                'f1_std': float(np.std(method_f1)),
                'f1_diff': float(np.mean(f1_diff)),
                'f1_diff_ci': f1_diff_ci,
                'f1_ttest_p': float(p_ttest_f1),
                'f1_wilcoxon_p': float(p_wilcoxon_f1),
                'f1_cohens_d': float(d_f1),
                'f1_significant_005': p_ttest_f1 < 0.05,

                # SP Recall
                'sp_recall_mean': float(np.mean(method_sp)),
                'sp_recall_diff': float(np.mean(method_sp - baseline_sp)),

                # Tokens
                'tokens_mean': float(np.mean(method_tokens)),
                'tokens_reduction': float((np.mean(baseline_tokens) - np.mean(method_tokens)) / np.mean(baseline_tokens)) if np.mean(baseline_tokens) > 0 else 0,

                'is_baseline': False
            }

        except Exception as e:
            logger.warning(f"Statistics computation failed for {method}: {e}")

    return statistics


def print_publication_table(all_stats: Dict, methods: List[str], datasets: List[str], k_values: List[int]):
    """Print publication-ready LaTeX-style table."""

    print("\n" + "=" * 100)
    print("PUBLICATION-READY RESULTS TABLE")
    print("=" * 100)

    # Table 1: Overall Performance
    print("\nTable 1: Overall Performance Comparison (averaged across datasets)")
    print("-" * 90)
    print(f"{'Method':<15} {'EM (%)':<12} {'F1 (%)':<12} {'SP Recall (%)':<15} {'Tokens':<10} {'Token Red.':<12}")
    print("-" * 90)

    overall_stats = all_stats.get('overall', {})
    baseline_tokens = overall_stats.get('top_k', {}).get('tokens_mean', 1)

    for method in methods:
        stats = overall_stats.get(method, {})
        em = stats.get('em_mean', 0) * 100
        f1 = stats.get('f1_mean', 0) * 100
        sp = stats.get('sp_recall_mean', 0) * 100
        tokens = stats.get('tokens_mean', 0)
        token_red = stats.get('tokens_reduction', 0) * 100 if not stats.get('is_baseline', False) else 0

        # Add significance markers
        sig = ""
        if not stats.get('is_baseline', False):
            if stats.get('em_significant_001', False):
                sig = "***"
            elif stats.get('em_significant_005', False):
                sig = "*"

        print(f"{method:<15} {em:>5.1f}{sig:<6} {f1:>5.1f}{'':6} {sp:>5.1f}{'':10} {tokens:>6.0f}    {token_red:>+5.1f}%")

    print("-" * 90)
    print("* p < 0.05, *** p < 0.001 (paired t-test vs top_k)")

    # Table 2: Statistical Significance Details
    print("\n\nTable 2: Statistical Significance (vs top_k baseline)")
    print("-" * 100)
    cohens_label = "Cohen's d"
    print(f"{'Method':<15} {'EM Diff':<10} {'95% CI':<18} {'t-test p':<12} {'Wilcoxon p':<12} {cohens_label:<12}")
    print("-" * 100)

    for method in methods:
        if method == 'top_k':
            continue
        stats = overall_stats.get(method, {})
        em_diff = stats.get('em_diff', 0) * 100
        ci = stats.get('em_diff_ci', (0, 0))
        ci_str = f"[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]"
        p_t = stats.get('em_ttest_p', 1)
        p_w = stats.get('em_wilcoxon_p', 1)
        d = stats.get('em_cohens_d', 0)

        # Format p-value
        p_t_str = f"{p_t:.4f}" if p_t >= 0.0001 else "<0.0001"
        p_w_str = f"{p_w:.4f}" if p_w >= 0.0001 else "<0.0001"

        print(f"{method:<15} {em_diff:>+6.2f}%    {ci_str:<18} {p_t_str:<12} {p_w_str:<12} {d:>+.3f}")

    print("-" * 100)

    # Table 3: Results by Dataset
    print("\n\nTable 3: Performance by Dataset (EM %)")
    print("-" * 80)
    header = f"{'Method':<15}"
    for ds in datasets:
        header += f" {DATASETS[ds]['name']:<15}"
    header += f" {'Average':<10}"
    print(header)
    print("-" * 80)

    for method in methods:
        row = f"{method:<15}"
        ems = []
        for ds in datasets:
            ds_stats = all_stats.get('by_dataset', {}).get(ds, {}).get(method, {})
            em = ds_stats.get('em_mean', 0) * 100
            ems.append(em)

            sig = ""
            if not ds_stats.get('is_baseline', False) and ds_stats.get('em_significant_005', False):
                sig = "*"
            row += f" {em:>5.1f}{sig:<9}"

        avg = np.mean(ems) if ems else 0
        row += f" {avg:>5.1f}"
        print(row)

    print("-" * 80)

    # Table 4: Results by K
    print("\n\nTable 4: Performance by K value (EM %)")
    print("-" * 70)
    header = f"{'Method':<15}"
    for k in k_values:
        header += f" k={k:<10}"
    print(header)
    print("-" * 70)

    for method in methods:
        row = f"{method:<15}"
        for k in k_values:
            k_stats = all_stats.get('by_k', {}).get(k, {}).get(method, {})
            em = k_stats.get('em_mean', 0) * 100
            row += f" {em:>5.1f}{'':6}"
        print(row)

    print("-" * 70)

    print("\n" + "=" * 100)


def run_statistical_experiment(
    num_samples: int = 1000,
    k_values: List[int] = [5, 10, 15],
    methods: List[str] = ['top_k', 'fl_greedy', 'simple_icas'],
    datasets: List[str] = None,
    output_dir: str = 'results/statistical_experiment',
    api_model: str = 'gpt-4o-mini'
) -> Dict[str, Any]:
    """
    Run comprehensive experiment with statistical analysis.
    """
    if datasets is None:
        datasets = list(DATASETS.keys())

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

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
        'by_k': {k: {} for k in k_values},
        'overall': {},
        'raw_statistics': {}
    }

    # Collect all paired data for overall statistics
    all_paired_data = {m: {'em': [], 'f1': [], 'sp_recall': [], 'tokens': []} for m in methods}

    total = len(datasets) * len(k_values)
    current = 0

    logger.info("=" * 80)
    logger.info("STATISTICAL EXPERIMENT")
    logger.info("=" * 80)
    logger.info(f"  Samples: {num_samples}")
    logger.info(f"  Datasets: {datasets}")
    logger.info(f"  K values: {k_values}")
    logger.info(f"  Methods: {methods}")
    logger.info(f"  Est. time: {total * num_samples * len(methods) * 1.5 // 60} min")
    logger.info("=" * 80)

    for dataset_key in datasets:
        dataset_info = DATASETS[dataset_key]
        logger.info(f"\n{'='*60}")
        logger.info(f"DATASET: {dataset_info['name']}")
        logger.info(f"{'='*60}")

        all_results['by_dataset'][dataset_key] = {'info': dataset_info, 'by_k': {}}
        dataset_paired = {m: {'em': [], 'f1': [], 'sp_recall': [], 'tokens': []} for m in methods}

        for k in k_values:
            current += 1
            logger.info(f"\n[{current}/{total}] {dataset_key} k={k}")

            try:
                results = run_experiment(
                    num_samples=num_samples,
                    k=k,
                    methods=methods,
                    use_answer_generation=True,
                    api_model=api_model,
                    data_path=dataset_info['path']
                )

                # Small delay between experiments to avoid rate limits
                time.sleep(2)

                summary = analyze_results(results)
                paired_data = extract_paired_data(results, methods)
                statistics = compute_statistics(paired_data, baseline='top_k')

                # Store results
                all_results['by_dataset'][dataset_key]['by_k'][k] = {
                    'summary': summary,
                    'statistics': statistics,
                    'num_results': len(results)
                }

                # Aggregate for by_k statistics
                for m in methods:
                    if m in statistics:
                        if m not in all_results['by_k'][k]:
                            all_results['by_k'][k][m] = {'em': [], 'f1': [], 'sp_recall': [], 'tokens': []}
                        all_results['by_k'][k][m]['em'].append(statistics[m].get('em_mean', 0))
                        all_results['by_k'][k][m]['f1'].append(statistics[m].get('f1_mean', 0))
                        all_results['by_k'][k][m]['sp_recall'].append(statistics[m].get('sp_recall_mean', 0))
                        all_results['by_k'][k][m]['tokens'].append(statistics[m].get('tokens_mean', 0))

                # Aggregate paired data
                for m in methods:
                    if m in paired_data:
                        dataset_paired[m]['em'].extend(paired_data[m]['em'])
                        dataset_paired[m]['f1'].extend(paired_data[m]['f1'])
                        dataset_paired[m]['sp_recall'].extend(paired_data[m]['sp_recall'])
                        dataset_paired[m]['tokens'].extend(paired_data[m]['tokens'])

                        all_paired_data[m]['em'].extend(paired_data[m]['em'])
                        all_paired_data[m]['f1'].extend(paired_data[m]['f1'])
                        all_paired_data[m]['sp_recall'].extend(paired_data[m]['sp_recall'])
                        all_paired_data[m]['tokens'].extend(paired_data[m]['tokens'])

                # Print progress
                print_summary(summary)
                for method, stat in statistics.items():
                    if not stat.get('is_baseline', False):
                        sig = "***" if stat.get('em_significant_001') else ("*" if stat.get('em_significant_005') else "")
                        print(f"    {method}: EM diff={stat.get('em_diff', 0):+.1%} p={stat.get('em_ttest_p', 1):.4f}{sig}")

                # Save checkpoint
                checkpoint_path = output_path / f'checkpoint_{timestamp}.json'
                with open(checkpoint_path, 'w', encoding='utf-8') as f:
                    json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

            except Exception as e:
                logger.error(f"Failed: {dataset_key} k={k}: {e}")
                import traceback
                traceback.print_exc()

        # Compute dataset-level statistics
        dataset_stats = compute_statistics(dataset_paired, baseline='top_k')
        all_results['by_dataset'][dataset_key]['statistics'] = dataset_stats

    # Compute overall statistics
    overall_stats = compute_statistics(all_paired_data, baseline='top_k')
    all_results['overall'] = overall_stats

    # Compute by_k averages
    for k in k_values:
        for m in methods:
            if m in all_results['by_k'][k]:
                data = all_results['by_k'][k][m]
                all_results['by_k'][k][m] = {
                    'em_mean': np.mean(data['em']) if data['em'] else 0,
                    'f1_mean': np.mean(data['f1']) if data['f1'] else 0,
                    'sp_recall_mean': np.mean(data['sp_recall']) if data['sp_recall'] else 0,
                    'tokens_mean': np.mean(data['tokens']) if data['tokens'] else 0,
                }

    # Reorganize for publication table
    pub_stats = {
        'overall': overall_stats,
        'by_dataset': {ds: all_results['by_dataset'][ds].get('statistics', {}) for ds in datasets},
        'by_k': all_results['by_k']
    }

    # Save final results
    final_path = output_path / f'statistical_results_{timestamp}.json'
    with open(final_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"\nResults saved: {final_path}")

    # Print publication table
    print_publication_table(pub_stats, methods, datasets, k_values)

    return all_results


def main():
    parser = argparse.ArgumentParser(description='Statistical Experiment for Set Selection')
    parser.add_argument('--samples', type=int, default=1000, help='Samples per dataset (default: 1000)')
    parser.add_argument('--k-values', nargs='+', type=int, default=[5, 10, 15])
    parser.add_argument('--methods', nargs='+', default=['top_k', 'fl_greedy', 'simple_icas'])
    parser.add_argument('--datasets', nargs='+', default=None)
    parser.add_argument('--output', type=str, default='results/statistical_experiment')
    parser.add_argument('--model', type=str, default='gpt-4o-mini')

    args = parser.parse_args()

    run_statistical_experiment(
        num_samples=args.samples,
        k_values=args.k_values,
        methods=args.methods,
        datasets=args.datasets,
        output_dir=args.output,
        api_model=args.model
    )


if __name__ == "__main__":
    main()
