#!/usr/bin/env python3
"""
Generate publication-ready figures for the final report
"""

import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 150

# Load results
results_path = Path("results/statistical_1000samples/statistical_results_20251202_122810.json")
with open(results_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Colors
COLORS = {
    'top_k': '#2196F3',      # Blue
    'fl_greedy': '#4CAF50',  # Green
    'simple_icas': '#FF9800' # Orange
}

LABELS = {
    'top_k': 'Top-k',
    'fl_greedy': 'FL-Greedy',
    'simple_icas': 'Simple-ICAS'
}

output_dir = Path("record")
output_dir.mkdir(exist_ok=True)


def fig1_overall_comparison():
    """Figure 1: Overall Performance Comparison"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    methods = ['top_k', 'fl_greedy', 'simple_icas']
    overall = data['overall']

    # EM Score
    ax = axes[0]
    ems = [overall[m]['em_mean'] * 100 for m in methods]
    bars = ax.bar([LABELS[m] for m in methods], ems, color=[COLORS[m] for m in methods], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Exact Match (%)')
    ax.set_title('(a) Answer Accuracy')
    ax.set_ylim(0, 60)
    for bar, val in zip(bars, ems):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}%',
                ha='center', va='bottom', fontsize=10)

    # SP Recall
    ax = axes[1]
    sp_recalls = [overall[m]['sp_recall_mean'] * 100 for m in methods]
    bars = ax.bar([LABELS[m] for m in methods], sp_recalls, color=[COLORS[m] for m in methods], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('SP Recall (%)')
    ax.set_title('(b) Supporting Fact Recall')
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, sp_recalls):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}%',
                ha='center', va='bottom', fontsize=10)

    # Token Usage
    ax = axes[2]
    tokens = [overall[m]['tokens_mean'] for m in methods]
    bars = ax.bar([LABELS[m] for m in methods], tokens, color=[COLORS[m] for m in methods], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Tokens')
    ax.set_title('(c) Token Usage')
    ax.set_ylim(0, 1100)
    for bar, val in zip(bars, tokens):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, f'{val:.0f}',
                ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig1_overall_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig1_overall_comparison.png")


def fig2_dataset_comparison():
    """Figure 2: Performance by Dataset"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    datasets = ['hotpotqa', 'musique', 'multihop_rag']
    dataset_names = ['HotpotQA', 'MuSiQue', 'MultiHop-RAG']
    methods = ['top_k', 'fl_greedy', 'simple_icas']

    x = np.arange(len(datasets))
    width = 0.25

    # EM by dataset
    ax = axes[0]
    for i, method in enumerate(methods):
        ems = [data['by_dataset'][ds]['statistics'][method]['em_mean'] * 100 for ds in datasets]
        ax.bar(x + (i-1)*width, ems, width, label=LABELS[method], color=COLORS[method], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Exact Match (%)')
    ax.set_title('(a) EM by Dataset')
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_names)
    ax.legend(loc='upper right')
    ax.set_ylim(0, 80)

    # SP Recall by dataset
    ax = axes[1]
    for i, method in enumerate(methods):
        sp = [data['by_dataset'][ds]['statistics'][method]['sp_recall_mean'] * 100 for ds in datasets]
        ax.bar(x + (i-1)*width, sp, width, label=LABELS[method], color=COLORS[method], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('SP Recall (%)')
    ax.set_title('(b) SP Recall by Dataset')
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_names)
    ax.set_ylim(0, 110)

    # Tokens by dataset
    ax = axes[2]
    for i, method in enumerate(methods):
        tokens = [data['by_dataset'][ds]['statistics'][method]['tokens_mean'] for ds in datasets]
        ax.bar(x + (i-1)*width, tokens, width, label=LABELS[method], color=COLORS[method], edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Tokens')
    ax.set_title('(c) Token Usage by Dataset')
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_names)
    ax.set_ylim(0, 1500)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig2_dataset_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig2_dataset_comparison.png")


def fig3_k_value_analysis():
    """Figure 3: Performance by K value"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    k_values = [5, 10, 15]
    methods = ['top_k', 'fl_greedy', 'simple_icas']

    # EM by k
    ax = axes[0]
    for method in methods:
        ems = [data['by_k'][str(k)][method]['em_mean'] * 100 for k in k_values]
        ax.plot(k_values, ems, marker='o', label=LABELS[method], color=COLORS[method], linewidth=2, markersize=8)
    ax.set_xlabel('k value')
    ax.set_ylabel('Exact Match (%)')
    ax.set_title('(a) EM by k')
    ax.legend()
    ax.set_xticks(k_values)
    ax.set_ylim(40, 65)
    ax.grid(True, alpha=0.3)

    # Tokens by k
    ax = axes[1]
    for method in methods:
        tokens = [data['by_k'][str(k)][method]['tokens_mean'] for k in k_values]
        ax.plot(k_values, tokens, marker='s', label=LABELS[method], color=COLORS[method], linewidth=2, markersize=8)
    ax.set_xlabel('k value')
    ax.set_ylabel('Tokens')
    ax.set_title('(b) Token Usage by k')
    ax.legend()
    ax.set_xticks(k_values)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig3_k_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig3_k_analysis.png")


def fig4_statistical_significance():
    """Figure 4: Statistical Significance Heatmap"""
    fig, ax = plt.subplots(figsize=(8, 5))

    datasets = ['hotpotqa', 'musique', 'multihop_rag']
    dataset_names = ['HotpotQA', 'MuSiQue', 'MultiHop-RAG']
    methods = ['fl_greedy', 'simple_icas']
    method_names = ['FL-Greedy', 'Simple-ICAS']

    # Create matrix of EM differences
    diff_matrix = []
    p_matrix = []
    for ds in datasets:
        row_diff = []
        row_p = []
        for method in methods:
            stats = data['by_dataset'][ds]['statistics'].get(method, {})
            diff = stats.get('em_diff', 0) * 100
            p = stats.get('em_ttest_p', 1.0)
            row_diff.append(diff)
            row_p.append(p)
        diff_matrix.append(row_diff)
        p_matrix.append(row_p)

    diff_matrix = np.array(diff_matrix)
    p_matrix = np.array(p_matrix)

    # Create heatmap
    im = ax.imshow(diff_matrix, cmap='RdYlGn', aspect='auto', vmin=-5, vmax=5)

    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('EM Difference vs Top-k (%)', rotation=-90, va="bottom")

    # Add text annotations
    for i in range(len(datasets)):
        for j in range(len(methods)):
            diff = diff_matrix[i, j]
            p = p_matrix[i, j]
            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
            text = f'{diff:+.1f}%{sig}'
            color = 'white' if abs(diff) > 2 else 'black'
            ax.text(j, i, text, ha='center', va='center', color=color, fontsize=11, fontweight='bold')

    ax.set_xticks(np.arange(len(methods)))
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_xticklabels(method_names)
    ax.set_yticklabels(dataset_names)
    ax.set_title('EM Difference vs Top-k Baseline\n(* p<0.05, ** p<0.01, *** p<0.001)')

    plt.tight_layout()
    plt.savefig(output_dir / 'fig4_statistical_significance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig4_statistical_significance.png")


def fig5_efficiency_tradeoff():
    """Figure 5: Efficiency vs Performance Trade-off"""
    fig, ax = plt.subplots(figsize=(8, 6))

    methods = ['top_k', 'fl_greedy', 'simple_icas']
    overall = data['overall']

    for method in methods:
        em = overall[method]['em_mean'] * 100
        tokens = overall[method]['tokens_mean']

        # Size based on SP Recall
        sp_recall = overall[method]['sp_recall_mean']
        size = sp_recall * 300

        ax.scatter(tokens, em, s=size, c=COLORS[method], label=LABELS[method],
                   alpha=0.7, edgecolors='black', linewidth=1.5)

        # Add label
        offset = (20, 5) if method != 'simple_icas' else (-60, -15)
        ax.annotate(LABELS[method], (tokens, em), xytext=offset, textcoords='offset points',
                   fontsize=11, fontweight='bold')

    ax.set_xlabel('Token Usage (avg)')
    ax.set_ylabel('Exact Match (%)')
    ax.set_title('Efficiency vs Performance Trade-off\n(bubble size = SP Recall)')
    ax.set_xlim(500, 1100)
    ax.set_ylim(45, 56)
    ax.grid(True, alpha=0.3)

    # Add annotation for token reduction
    ax.annotate('29.5% token\nreduction', xy=(663, 49.1), xytext=(750, 47),
               arrowprops=dict(arrowstyle='->', color='gray'),
               fontsize=10, color='gray')

    plt.tight_layout()
    plt.savefig(output_dir / 'fig5_efficiency_tradeoff.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig5_efficiency_tradeoff.png")


def fig6_combined_results():
    """Figure 6: Combined Results Table as Image"""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')

    # Create table data
    columns = ['Method', 'EM (%)', 'F1 (%)', 'SP Recall (%)', 'Tokens', 'Token Red.', 'p-value']

    overall = data['overall']
    methods = ['top_k', 'fl_greedy', 'simple_icas']

    table_data = []
    for method in methods:
        stats = overall[method]
        em = f"{stats['em_mean']*100:.1f}"
        f1 = f"{stats['f1_mean']*100:.1f}"
        sp = f"{stats['sp_recall_mean']*100:.1f}"
        tokens = f"{stats['tokens_mean']:.0f}"

        if method == 'top_k':
            reduction = '-'
            pval = '-'
        else:
            reduction = f"{stats.get('tokens_reduction', 0)*100:.1f}%"
            pval = f"{stats.get('em_ttest_p', 1.0):.4f}"
            if stats.get('em_significant_005') == 'True':
                pval += '*'

        table_data.append([LABELS[method], em, f1, sp, tokens, reduction, pval])

    table = ax.table(cellText=table_data, colLabels=columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Color header
    for j in range(len(columns)):
        table[(0, j)].set_facecolor('#4472C4')
        table[(0, j)].set_text_props(color='white', fontweight='bold')

    # Color method names
    for i in range(1, len(methods)+1):
        table[(i, 0)].set_facecolor('#E2EFDA')

    ax.set_title('Table 1: Overall Performance Comparison (n=900 samples, 3 datasets)\n* p < 0.05 vs Top-k baseline',
                fontsize=13, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig6_results_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig6_results_table.png")


if __name__ == "__main__":
    print("Generating publication figures...")
    fig1_overall_comparison()
    fig2_dataset_comparison()
    fig3_k_value_analysis()
    fig4_statistical_significance()
    fig5_efficiency_tradeoff()
    fig6_combined_results()
    print("\nAll figures saved to record/ folder")
