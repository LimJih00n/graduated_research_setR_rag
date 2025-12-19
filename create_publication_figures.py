#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-quality figures for academic papers
IEEE/ACM style
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from pathlib import Path

# Publication-quality settings
plt.rcParams.update({
    # Font settings
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,

    # Figure settings
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,

    # Line and marker settings
    'lines.linewidth': 1.5,
    'lines.markersize': 6,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,

    # Color settings (print-friendly)
    'axes.prop_cycle': mpl.cycler(color=['#000000', '#666666', '#999999']),

    # Remove top and right spines
    'axes.spines.top': False,
    'axes.spines.right': False,

    # Grid
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

def load_results():
    """Load experimental results"""
    results = {
        5: {
            'topk': {'sf_recall': 0.7850, 'answer_em': 0.4367, 'answer_f1': 0.5703,
                    'avg_docs': 5.0, 'avg_tokens': 389.95},
            'setr': {'sf_recall': 0.7433, 'answer_em': 0.3800, 'answer_f1': 0.5247,
                    'avg_docs': 4.40, 'avg_tokens': 359.04}
        },
        10: {
            'topk': {'sf_recall': 0.8583, 'answer_em': 0.4233, 'answer_f1': 0.5791,
                    'avg_docs': 10.0, 'avg_tokens': 844.15},
            'setr': {'sf_recall': 0.7900, 'answer_em': 0.4133, 'answer_f1': 0.5657,
                    'avg_docs': 7.0, 'avg_tokens': 576.02}
        },
        15: {
            'topk': {'sf_recall': 0.8950, 'answer_em': 0.4300, 'answer_f1': 0.5791,
                    'avg_docs': 15.0, 'avg_tokens': 1311.45},
            'setr': {'sf_recall': 0.8150, 'answer_em': 0.4167, 'answer_f1': 0.5616,
                    'avg_docs': 11.0, 'avg_tokens': 932.17}
        }
    }
    return results

def create_performance_comparison(results):
    """Figure 1: Performance Metrics Comparison"""

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))

    k_values = [5, 10, 15]
    x = np.arange(len(k_values))
    width = 0.35

    # Define colors (grayscale for print compatibility)
    color_topk = '#333333'
    color_setr = '#999999'

    # (a) SF Recall
    ax = axes[0]
    topk_recall = [results[k]['topk']['sf_recall'] for k in k_values]
    setr_recall = [results[k]['setr']['sf_recall'] for k in k_values]

    bars1 = ax.bar(x - width/2, topk_recall, width, label='Top-k',
                   color=color_topk, edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, setr_recall, width, label='SetR',
                   color=color_setr, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('k', fontweight='normal')
    ax.set_ylabel('Supporting Fact Recall', fontweight='normal')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.set_ylim(0, 1.0)
    ax.legend(loc='lower right', frameon=True, edgecolor='black', fancybox=False)
    ax.text(-0.15, 1.05, '(a)', transform=ax.transAxes, fontsize=11, fontweight='bold')

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)

    # (b) Answer EM
    ax = axes[1]
    topk_em = [results[k]['topk']['answer_em'] for k in k_values]
    setr_em = [results[k]['setr']['answer_em'] for k in k_values]

    bars1 = ax.bar(x - width/2, topk_em, width, label='Top-k',
                   color=color_topk, edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, setr_em, width, label='SetR',
                   color=color_setr, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('k', fontweight='normal')
    ax.set_ylabel('Answer Exact Match', fontweight='normal')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.set_ylim(0, 0.5)
    ax.legend(loc='lower right', frameon=True, edgecolor='black', fancybox=False)
    ax.text(-0.15, 1.05, '(b)', transform=ax.transAxes, fontsize=11, fontweight='bold')

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    return fig

def create_efficiency_comparison(results):
    """Figure 2: Efficiency Metrics Comparison"""

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))

    k_values = [5, 10, 15]
    x = np.arange(len(k_values))
    width = 0.35

    color_topk = '#333333'
    color_setr = '#999999'

    # (a) Document Usage
    ax = axes[0]
    topk_docs = [results[k]['topk']['avg_docs'] for k in k_values]
    setr_docs = [results[k]['setr']['avg_docs'] for k in k_values]

    bars1 = ax.bar(x - width/2, topk_docs, width, label='Top-k',
                   color=color_topk, edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, setr_docs, width, label='SetR',
                   color=color_setr, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('k', fontweight='normal')
    ax.set_ylabel('Average Documents Selected', fontweight='normal')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.set_ylim(0, 17)
    ax.legend(loc='upper left', frameon=True, edgecolor='black', fancybox=False)
    ax.text(-0.15, 1.05, '(a)', transform=ax.transAxes, fontsize=11, fontweight='bold')

    # Add reduction percentage
    for i, (t, s) in enumerate(zip(topk_docs, setr_docs)):
        reduction = (t - s) / t * 100
        ax.text(i, max(t, s) + 1, f'−{reduction:.0f}%', ha='center', va='bottom',
               fontsize=8, fontweight='bold')

    # (b) Token Usage
    ax = axes[1]
    topk_tokens = [results[k]['topk']['avg_tokens'] for k in k_values]
    setr_tokens = [results[k]['setr']['avg_tokens'] for k in k_values]

    bars1 = ax.bar(x - width/2, topk_tokens, width, label='Top-k',
                   color=color_topk, edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, setr_tokens, width, label='SetR',
                   color=color_setr, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('k', fontweight='normal')
    ax.set_ylabel('Average Tokens', fontweight='normal')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.set_ylim(0, 1500)
    ax.legend(loc='upper left', frameon=True, edgecolor='black', fancybox=False)
    ax.text(-0.15, 1.05, '(b)', transform=ax.transAxes, fontsize=11, fontweight='bold')

    # Add reduction percentage
    for i, (t, s) in enumerate(zip(topk_tokens, setr_tokens)):
        reduction = (t - s) / t * 100
        ax.text(i, max(t, s) + 80, f'−{reduction:.0f}%', ha='center', va='bottom',
               fontsize=8, fontweight='bold')

    plt.tight_layout()
    return fig

def create_tradeoff_analysis(results):
    """Figure 3: Performance vs Efficiency Trade-off"""

    fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.5))

    k_values = [5, 10, 15]

    # Calculate metrics
    recall_losses = [(results[k]['topk']['sf_recall'] - results[k]['setr']['sf_recall']) * 100
                    for k in k_values]
    efficiency_gains = [(results[k]['topk']['avg_tokens'] - results[k]['setr']['avg_tokens']) /
                       results[k]['topk']['avg_tokens'] * 100 for k in k_values]

    # Plot points
    markers = ['o', 's', '^']
    colors = ['#000000', '#555555', '#999999']

    for i, k in enumerate(k_values):
        ax.scatter(recall_losses[i], efficiency_gains[i], s=100,
                  marker=markers[i], c=colors[i], edgecolors='black', linewidth=1,
                  label=f'k={k}', zorder=3)

    ax.set_xlabel('SF Recall Loss (%)', fontweight='normal')
    ax.set_ylabel('Token Efficiency Gain (%)', fontweight='normal')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.legend(loc='upper left', frameon=True, edgecolor='black', fancybox=False)
    ax.set_xlim(-1, 10)
    ax.set_ylim(-5, 35)

    plt.tight_layout()
    return fig

def create_summary_table_figure(results):
    """Figure 4: Summary Table as Image"""

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.axis('tight')
    ax.axis('off')

    # Prepare data
    k_values = [5, 10, 15]

    table_data = []
    table_data.append(['k', 'Method', 'SF Recall', 'Answer EM', 'Docs', 'Tokens', 'Reduction'])

    for k in k_values:
        topk = results[k]['topk']
        setr = results[k]['setr']

        # Top-k row
        table_data.append([
            str(k),
            'Top-k',
            f"{topk['sf_recall']:.3f}",
            f"{topk['answer_em']:.3f}",
            f"{topk['avg_docs']:.1f}",
            f"{int(topk['avg_tokens'])}",
            '—'
        ])

        # SetR row with reductions
        doc_red = (topk['avg_docs'] - setr['avg_docs']) / topk['avg_docs'] * 100
        tok_red = (topk['avg_tokens'] - setr['avg_tokens']) / topk['avg_tokens'] * 100

        table_data.append([
            '',
            'SetR',
            f"{setr['sf_recall']:.3f}",
            f"{setr['answer_em']:.3f}",
            f"{setr['avg_docs']:.1f}",
            f"{int(setr['avg_tokens'])}",
            f"−{doc_red:.0f}% / −{tok_red:.0f}%"
        ])

    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                    bbox=[0, 0, 1, 1])

    table.auto_set_font_size(False)
    table.set_fontsize(9)

    # Style header row
    for i in range(7):
        cell = table[(0, i)]
        cell.set_facecolor('#CCCCCC')
        cell.set_text_props(weight='bold')
        cell.set_edgecolor('black')
        cell.set_linewidth(1)

    # Style other cells
    for i in range(1, len(table_data)):
        for j in range(7):
            cell = table[(i, j)]
            cell.set_edgecolor('black')
            cell.set_linewidth(0.5)
            if j == 0:  # k column
                cell.set_text_props(weight='bold')

    plt.tight_layout()
    return fig

def main():
    print("="*80)
    print("Generating publication-quality figures")
    print("="*80)

    results = load_results()
    output_dir = Path("results/publication")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Performance Comparison
    print("\n[1/4] Generating Figure 1: Performance Comparison...")
    fig1 = create_performance_comparison(results)
    fig1.savefig(output_dir / "fig1_performance_comparison.pdf", format='pdf', dpi=600)
    fig1.savefig(output_dir / "fig1_performance_comparison.png", format='png', dpi=600)
    plt.close(fig1)
    print("    Saved: fig1_performance_comparison.pdf/png")

    # Figure 2: Efficiency Comparison
    print("\n[2/4] Generating Figure 2: Efficiency Comparison...")
    fig2 = create_efficiency_comparison(results)
    fig2.savefig(output_dir / "fig2_efficiency_comparison.pdf", format='pdf', dpi=600)
    fig2.savefig(output_dir / "fig2_efficiency_comparison.png", format='png', dpi=600)
    plt.close(fig2)
    print("    Saved: fig2_efficiency_comparison.pdf/png")

    # Figure 3: Trade-off Analysis
    print("\n[3/4] Generating Figure 3: Trade-off Analysis...")
    fig3 = create_tradeoff_analysis(results)
    fig3.savefig(output_dir / "fig3_tradeoff_analysis.pdf", format='pdf', dpi=600)
    fig3.savefig(output_dir / "fig3_tradeoff_analysis.png", format='png', dpi=600)
    plt.close(fig3)
    print("    Saved: fig3_tradeoff_analysis.pdf/png")

    # Figure 4: Summary Table
    print("\n[4/4] Generating Figure 4: Summary Table...")
    fig4 = create_summary_table_figure(results)
    fig4.savefig(output_dir / "fig4_summary_table.pdf", format='pdf', dpi=600)
    fig4.savefig(output_dir / "fig4_summary_table.png", format='png', dpi=600)
    plt.close(fig4)
    print("    Saved: fig4_summary_table.pdf/png")

    print("\n" + "="*80)
    print("All figures generated successfully!")
    print(f"Output directory: {output_dir.absolute()}")
    print("\nFiles generated:")
    print("  - fig1_performance_comparison.pdf/png")
    print("  - fig2_efficiency_comparison.pdf/png")
    print("  - fig3_tradeoff_analysis.pdf/png")
    print("  - fig4_summary_table.pdf/png")
    print("\nRecommended usage in LaTeX:")
    print("  \\begin{figure}[t]")
    print("    \\centering")
    print("    \\includegraphics[width=\\columnwidth]{fig1_performance_comparison.pdf}")
    print("    \\caption{Performance comparison between Top-k and SetR.}")
    print("    \\label{fig:performance}")
    print("  \\end{figure}")
    print("="*80)

if __name__ == "__main__":
    main()
