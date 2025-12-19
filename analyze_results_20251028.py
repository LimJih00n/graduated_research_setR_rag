import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# Use a non-interactive backend
matplotlib.use('Agg')

# Set font to support Korean (if needed)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

# Load data from different sample sizes
data_100 = {
    'k5': json.load(open('results/checkpoint_k5_samples100.json')),
    'k10': json.load(open('results/checkpoint_k10_samples100.json')),
    'k15': json.load(open('results/checkpoint_k15_samples100.json'))
}

data_200 = {
    'k5': json.load(open('results/checkpoint_k5_samples200.json')),
    'k10': json.load(open('results/checkpoint_k10_samples200.json')),
    'k15': json.load(open('results/checkpoint_k15_samples200.json'))
}

data_300 = {
    'k5': json.load(open('results/checkpoint_k5_samples300.json')),
    'k10': json.load(open('results/checkpoint_k10_samples300.json')),
    'k15': json.load(open('results/checkpoint_k15_samples300.json'))
}

# Use 300 samples data for main analysis (most comprehensive)
data = data_300

# Extract metrics
k_values = [5, 10, 15]
metrics = {
    'topk': {
        'sf_recall': [],
        'sf_precision': [],
        'sf_f1': [],
        'answer_em': [],
        'answer_f1': [],
        'avg_docs': [],
        'avg_tokens': []
    },
    'setr': {
        'sf_recall': [],
        'sf_precision': [],
        'sf_f1': [],
        'answer_em': [],
        'answer_f1': [],
        'avg_docs': [],
        'avg_tokens': []
    }
}

for k in ['k5', 'k10', 'k15']:
    for method in ['topk', 'setr']:
        for metric in metrics[method].keys():
            metrics[method][metric].append(data[k][method][metric])

# Create comprehensive visualization
fig = plt.figure(figsize=(18, 12))

# 1. SF Recall
ax1 = plt.subplot(3, 3, 1)
ax1.plot(k_values, metrics['topk']['sf_recall'], 'o-', label='Top-k', linewidth=2.5, markersize=10, color='#2E86AB')
ax1.plot(k_values, metrics['setr']['sf_recall'], 's-', label='SetR', linewidth=2.5, markersize=10, color='#A23B72')
ax1.set_xlabel('k value', fontsize=11, fontweight='bold')
ax1.set_ylabel('SF Recall', fontsize=11, fontweight='bold')
ax1.set_title('Supporting Fact Recall', fontsize=12, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(k_values)
ax1.set_ylim([0.65, 0.95])

# 2. SF Precision
ax2 = plt.subplot(3, 3, 2)
ax2.plot(k_values, metrics['topk']['sf_precision'], 'o-', label='Top-k', linewidth=2.5, markersize=10, color='#2E86AB')
ax2.plot(k_values, metrics['setr']['sf_precision'], 's-', label='SetR', linewidth=2.5, markersize=10, color='#A23B72')
ax2.set_xlabel('k value', fontsize=11, fontweight='bold')
ax2.set_ylabel('SF Precision', fontsize=11, fontweight='bold')
ax2.set_title('Supporting Fact Precision', fontsize=12, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xticks(k_values)

# 3. SF F1
ax3 = plt.subplot(3, 3, 3)
ax3.plot(k_values, metrics['topk']['sf_f1'], 'o-', label='Top-k', linewidth=2.5, markersize=10, color='#2E86AB')
ax3.plot(k_values, metrics['setr']['sf_f1'], 's-', label='SetR', linewidth=2.5, markersize=10, color='#A23B72')
ax3.set_xlabel('k value', fontsize=11, fontweight='bold')
ax3.set_ylabel('SF F1', fontsize=11, fontweight='bold')
ax3.set_title('Supporting Fact F1 Score', fontsize=12, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)
ax3.set_xticks(k_values)

# 4. Answer EM
ax4 = plt.subplot(3, 3, 4)
ax4.plot(k_values, metrics['topk']['answer_em'], 'o-', label='Top-k', linewidth=2.5, markersize=10, color='#2E86AB')
ax4.plot(k_values, metrics['setr']['answer_em'], 's-', label='SetR', linewidth=2.5, markersize=10, color='#A23B72')
ax4.set_xlabel('k value', fontsize=11, fontweight='bold')
ax4.set_ylabel('Answer EM', fontsize=11, fontweight='bold')
ax4.set_title('Answer Exact Match', fontsize=12, fontweight='bold')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3)
ax4.set_xticks(k_values)

# 5. Answer F1
ax5 = plt.subplot(3, 3, 5)
ax5.plot(k_values, metrics['topk']['answer_f1'], 'o-', label='Top-k', linewidth=2.5, markersize=10, color='#2E86AB')
ax5.plot(k_values, metrics['setr']['answer_f1'], 's-', label='SetR', linewidth=2.5, markersize=10, color='#A23B72')
ax5.set_xlabel('k value', fontsize=11, fontweight='bold')
ax5.set_ylabel('Answer F1', fontsize=11, fontweight='bold')
ax5.set_title('Answer F1 Score', fontsize=12, fontweight='bold')
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3)
ax5.set_xticks(k_values)

# 6. Average Documents
ax6 = plt.subplot(3, 3, 6)
ax6.plot(k_values, metrics['topk']['avg_docs'], 'o-', label='Top-k', linewidth=2.5, markersize=10, color='#2E86AB')
ax6.plot(k_values, metrics['setr']['avg_docs'], 's-', label='SetR', linewidth=2.5, markersize=10, color='#A23B72')
ax6.set_xlabel('k value', fontsize=11, fontweight='bold')
ax6.set_ylabel('Avg Documents', fontsize=11, fontweight='bold')
ax6.set_title('Average Number of Documents', fontsize=12, fontweight='bold')
ax6.legend(fontsize=10)
ax6.grid(True, alpha=0.3)
ax6.set_xticks(k_values)

# 7. Average Tokens
ax7 = plt.subplot(3, 3, 7)
ax7.plot(k_values, metrics['topk']['avg_tokens'], 'o-', label='Top-k', linewidth=2.5, markersize=10, color='#2E86AB')
ax7.plot(k_values, metrics['setr']['avg_tokens'], 's-', label='SetR', linewidth=2.5, markersize=10, color='#A23B72')
ax7.set_xlabel('k value', fontsize=11, fontweight='bold')
ax7.set_ylabel('Avg Tokens', fontsize=11, fontweight='bold')
ax7.set_title('Average Token Count', fontsize=12, fontweight='bold')
ax7.legend(fontsize=10)
ax7.grid(True, alpha=0.3)
ax7.set_xticks(k_values)

# 8. Performance Gap (SF Recall difference)
ax8 = plt.subplot(3, 3, 8)
gap = [metrics['topk']['sf_recall'][i] - metrics['setr']['sf_recall'][i] for i in range(3)]
colors = ['#E63946' if g > 0 else '#06A77D' for g in gap]
bars = ax8.bar(k_values, gap, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax8.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax8.set_xlabel('k value', fontsize=11, fontweight='bold')
ax8.set_ylabel('Gap (Top-k - SetR)', fontsize=11, fontweight='bold')
ax8.set_title('SF Recall Performance Gap', fontsize=12, fontweight='bold')
ax8.grid(True, alpha=0.3, axis='y')
ax8.set_xticks(k_values)
# Add value labels on bars
for i, (bar, value) in enumerate(zip(bars, gap)):
    ax8.text(bar.get_x() + bar.get_width()/2, value + 0.005 if value > 0 else value - 0.005,
             f'{value:.3f}', ha='center', va='bottom' if value > 0 else 'top', fontweight='bold')

# 9. Efficiency (Tokens saved %)
ax9 = plt.subplot(3, 3, 9)
tokens_saved_pct = [(metrics['topk']['avg_tokens'][i] - metrics['setr']['avg_tokens'][i]) / metrics['topk']['avg_tokens'][i] * 100 for i in range(3)]
bars = ax9.bar(k_values, tokens_saved_pct, color='#06A77D', alpha=0.7, edgecolor='black', linewidth=1.5)
ax9.set_xlabel('k value', fontsize=11, fontweight='bold')
ax9.set_ylabel('Tokens Saved (%)', fontsize=11, fontweight='bold')
ax9.set_title('Token Efficiency (% Reduction)', fontsize=12, fontweight='bold')
ax9.grid(True, alpha=0.3, axis='y')
ax9.set_xticks(k_values)
# Add value labels on bars
for bar, value in zip(bars, tokens_saved_pct):
    ax9.text(bar.get_x() + bar.get_width()/2, value + 1,
             f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('results/results_analysis_20251028.png', dpi=300, bbox_inches='tight')
print("Saved: results/results_analysis_20251028.png")

# Create a second figure for detailed comparison
fig2, axes = plt.subplots(2, 2, figsize=(14, 11))

# Bar chart comparison for k=10
k10_idx = 1
metrics_names = ['SF Recall', 'SF Precision', 'Answer EM', 'Answer F1']
topk_values = [
    metrics['topk']['sf_recall'][k10_idx],
    metrics['topk']['sf_precision'][k10_idx],
    metrics['topk']['answer_em'][k10_idx],
    metrics['topk']['answer_f1'][k10_idx]
]
setr_values = [
    metrics['setr']['sf_recall'][k10_idx],
    metrics['setr']['sf_precision'][k10_idx],
    metrics['setr']['answer_em'][k10_idx],
    metrics['setr']['answer_f1'][k10_idx]
]

x = np.arange(len(metrics_names))
width = 0.35

ax = axes[0, 0]
bars1 = ax.bar(x - width/2, topk_values, width, label='Top-k', alpha=0.8, color='#2E86AB', edgecolor='black', linewidth=1)
bars2 = ax.bar(x + width/2, setr_values, width, label='SetR', alpha=0.8, color='#A23B72', edgecolor='black', linewidth=1)
ax.set_ylabel('Score', fontsize=11, fontweight='bold')
ax.set_title('Performance Comparison (k=10, 300 samples)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, rotation=15, ha='right')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=8)

# Relative performance
ax = axes[0, 1]
relative_perf = [(setr_values[i] / topk_values[i] - 1) * 100 for i in range(len(topk_values))]
colors = ['#06A77D' if p >= 0 else '#E63946' for p in relative_perf]
bars = ax.bar(x, relative_perf, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.set_ylabel('Relative Performance (%)', fontsize=11, fontweight='bold')
ax.set_title('SetR vs Top-k (k=10, % difference)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, rotation=15, ha='right')
ax.grid(True, alpha=0.3, axis='y')
# Add value labels
for bar, value in zip(bars, relative_perf):
    ax.text(bar.get_x() + bar.get_width()/2, value + 1 if value > 0 else value - 1,
            f'{value:.1f}%', ha='center', va='bottom' if value > 0 else 'top', fontweight='bold', fontsize=9)

# Document efficiency
ax = axes[1, 0]
doc_data = {
    'Top-k': metrics['topk']['avg_docs'],
    'SetR': metrics['setr']['avg_docs']
}
x_pos = np.arange(len(k_values))
width = 0.35
bars1 = ax.bar(x_pos - width/2, doc_data['Top-k'], width, label='Top-k', alpha=0.8, color='#2E86AB', edgecolor='black', linewidth=1)
bars2 = ax.bar(x_pos + width/2, doc_data['SetR'], width, label='SetR', alpha=0.8, color='#A23B72', edgecolor='black', linewidth=1)
ax.set_xlabel('k value', fontsize=11, fontweight='bold')
ax.set_ylabel('Average Documents', fontsize=11, fontweight='bold')
ax.set_title('Document Usage Comparison', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(k_values)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.2,
                f'{height:.1f}', ha='center', va='bottom', fontsize=9)

# Token efficiency
ax = axes[1, 1]
token_data = {
    'Top-k': metrics['topk']['avg_tokens'],
    'SetR': metrics['setr']['avg_tokens']
}
bars1 = ax.bar(x_pos - width/2, token_data['Top-k'], width, label='Top-k', alpha=0.8, color='#2E86AB', edgecolor='black', linewidth=1)
bars2 = ax.bar(x_pos + width/2, token_data['SetR'], width, label='SetR', alpha=0.8, color='#A23B72', edgecolor='black', linewidth=1)
ax.set_xlabel('k value', fontsize=11, fontweight='bold')
ax.set_ylabel('Average Tokens', fontsize=11, fontweight='bold')
ax.set_title('Token Usage Comparison', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(k_values)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 20,
                f'{height:.0f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('results/detailed_comparison_20251028.png', dpi=300, bbox_inches='tight')
print("Saved: results/detailed_comparison_20251028.png")

# Print summary statistics
print("\n" + "="*80)
print("EXPERIMENTAL RESULTS SUMMARY (300 samples)")
print("="*80)

for k_idx, k in enumerate(k_values):
    print(f"\n{'='*80}")
    print(f"k={k}")
    print(f"{'='*80}")
    print(f"  Top-k SF Recall:     {metrics['topk']['sf_recall'][k_idx]:.4f}")
    print(f"  SetR SF Recall:      {metrics['setr']['sf_recall'][k_idx]:.4f}")
    print(f"  Performance Gap:     {metrics['topk']['sf_recall'][k_idx] - metrics['setr']['sf_recall'][k_idx]:.4f} ({((metrics['topk']['sf_recall'][k_idx] - metrics['setr']['sf_recall'][k_idx]) / metrics['topk']['sf_recall'][k_idx] * 100):.2f}%)")
    print(f"  ---")
    print(f"  Top-k SF Precision:  {metrics['topk']['sf_precision'][k_idx]:.4f}")
    print(f"  SetR SF Precision:   {metrics['setr']['sf_precision'][k_idx]:.4f}")
    print(f"  Improvement:         {metrics['setr']['sf_precision'][k_idx] - metrics['topk']['sf_precision'][k_idx]:.4f} ({((metrics['setr']['sf_precision'][k_idx] - metrics['topk']['sf_precision'][k_idx]) / metrics['topk']['sf_precision'][k_idx] * 100):.2f}%)")
    print(f"  ---")
    print(f"  Top-k Answer EM:     {metrics['topk']['answer_em'][k_idx]:.4f}")
    print(f"  SetR Answer EM:      {metrics['setr']['answer_em'][k_idx]:.4f}")
    print(f"  Performance Gap:     {metrics['topk']['answer_em'][k_idx] - metrics['setr']['answer_em'][k_idx]:.4f}")
    print(f"  ---")
    print(f"  Top-k Docs:          {metrics['topk']['avg_docs'][k_idx]:.2f}")
    print(f"  SetR Docs:           {metrics['setr']['avg_docs'][k_idx]:.2f}")
    print(f"  Docs Saved:          {metrics['topk']['avg_docs'][k_idx] - metrics['setr']['avg_docs'][k_idx]:.2f} ({((metrics['topk']['avg_docs'][k_idx] - metrics['setr']['avg_docs'][k_idx]) / metrics['topk']['avg_docs'][k_idx] * 100):.1f}%)")
    print(f"  ---")
    print(f"  Top-k Tokens:        {metrics['topk']['avg_tokens'][k_idx]:.2f}")
    print(f"  SetR Tokens:         {metrics['setr']['avg_tokens'][k_idx]:.2f}")
    print(f"  Tokens Saved:        {metrics['topk']['avg_tokens'][k_idx] - metrics['setr']['avg_tokens'][k_idx]:.2f} ({((metrics['topk']['avg_tokens'][k_idx] - metrics['setr']['avg_tokens'][k_idx]) / metrics['topk']['avg_tokens'][k_idx] * 100):.1f}%)")

print("\n" + "="*80)
print("KEY FINDINGS")
print("="*80)

# Calculate average metrics
avg_recall_gap = np.mean([metrics['topk']['sf_recall'][i] - metrics['setr']['sf_recall'][i] for i in range(3)])
avg_precision_improvement = np.mean([metrics['setr']['sf_precision'][i] - metrics['topk']['sf_precision'][i] for i in range(3)])
avg_docs_saved_pct = np.mean([(metrics['topk']['avg_docs'][i] - metrics['setr']['avg_docs'][i]) / metrics['topk']['avg_docs'][i] * 100 for i in range(3)])
avg_tokens_saved_pct = np.mean([(metrics['topk']['avg_tokens'][i] - metrics['setr']['avg_tokens'][i]) / metrics['topk']['avg_tokens'][i] * 100 for i in range(3)])

print(f"\n1. Performance Trade-off:")
print(f"   - Average SF Recall Gap:           {avg_recall_gap:.4f} ({avg_recall_gap/np.mean(metrics['topk']['sf_recall'])*100:.2f}%)")
print(f"   - Average SF Precision Improvement: +{avg_precision_improvement:.4f} ({avg_precision_improvement/np.mean(metrics['topk']['sf_precision'])*100:.1f}%)")

print(f"\n2. Efficiency Gains:")
print(f"   - Average Document Reduction:      {avg_docs_saved_pct:.1f}%")
print(f"   - Average Token Reduction:         {avg_tokens_saved_pct:.1f}%")

print(f"\n3. Best Performance Point:")
best_k_idx = np.argmin([metrics['topk']['sf_recall'][i] - metrics['setr']['sf_recall'][i] for i in range(3)])
print(f"   - k={k_values[best_k_idx]}: Smallest gap ({metrics['topk']['sf_recall'][best_k_idx] - metrics['setr']['sf_recall'][best_k_idx]:.4f})")
print(f"   - SetR achieves {metrics['setr']['sf_recall'][best_k_idx]:.4f} SF Recall with {avg_tokens_saved_pct:.1f}% fewer tokens")

print("\n" + "="*80)
print("Analysis complete!")
print("="*80 + "\n")
