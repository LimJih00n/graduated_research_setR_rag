import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# Use a non-interactive backend
matplotlib.use('Agg')

# Set font to support Korean (if needed)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10

# Load data
data = {
    'k5': json.load(open('results/checkpoints/checkpoint_k5_samples100_summary.json')),
    'k10': json.load(open('results/checkpoints/checkpoint_k10_samples100_summary.json')),
    'k15': json.load(open('results/checkpoints/checkpoint_k15_samples100_summary.json'))
}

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
fig = plt.figure(figsize=(16, 12))

# 1. SF Recall
ax1 = plt.subplot(3, 3, 1)
ax1.plot(k_values, metrics['topk']['sf_recall'], 'o-', label='Top-k', linewidth=2, markersize=8)
ax1.plot(k_values, metrics['setr']['sf_recall'], 's-', label='SetR', linewidth=2, markersize=8)
ax1.set_xlabel('k value')
ax1.set_ylabel('SF Recall')
ax1.set_title('Supporting Fact Recall')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xticks(k_values)

# 2. SF Precision
ax2 = plt.subplot(3, 3, 2)
ax2.plot(k_values, metrics['topk']['sf_precision'], 'o-', label='Top-k', linewidth=2, markersize=8)
ax2.plot(k_values, metrics['setr']['sf_precision'], 's-', label='SetR', linewidth=2, markersize=8)
ax2.set_xlabel('k value')
ax2.set_ylabel('SF Precision')
ax2.set_title('Supporting Fact Precision')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xticks(k_values)

# 3. SF F1
ax3 = plt.subplot(3, 3, 3)
ax3.plot(k_values, metrics['topk']['sf_f1'], 'o-', label='Top-k', linewidth=2, markersize=8)
ax3.plot(k_values, metrics['setr']['sf_f1'], 's-', label='SetR', linewidth=2, markersize=8)
ax3.set_xlabel('k value')
ax3.set_ylabel('SF F1')
ax3.set_title('Supporting Fact F1 Score')
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.set_xticks(k_values)

# 4. Answer EM
ax4 = plt.subplot(3, 3, 4)
ax4.plot(k_values, metrics['topk']['answer_em'], 'o-', label='Top-k', linewidth=2, markersize=8)
ax4.plot(k_values, metrics['setr']['answer_em'], 's-', label='SetR', linewidth=2, markersize=8)
ax4.set_xlabel('k value')
ax4.set_ylabel('Answer EM')
ax4.set_title('Answer Exact Match')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.set_xticks(k_values)

# 5. Answer F1
ax5 = plt.subplot(3, 3, 5)
ax5.plot(k_values, metrics['topk']['answer_f1'], 'o-', label='Top-k', linewidth=2, markersize=8)
ax5.plot(k_values, metrics['setr']['answer_f1'], 's-', label='SetR', linewidth=2, markersize=8)
ax5.set_xlabel('k value')
ax5.set_ylabel('Answer F1')
ax5.set_title('Answer F1 Score')
ax5.legend()
ax5.grid(True, alpha=0.3)
ax5.set_xticks(k_values)

# 6. Average Documents
ax6 = plt.subplot(3, 3, 6)
ax6.plot(k_values, metrics['topk']['avg_docs'], 'o-', label='Top-k', linewidth=2, markersize=8)
ax6.plot(k_values, metrics['setr']['avg_docs'], 's-', label='SetR', linewidth=2, markersize=8)
ax6.set_xlabel('k value')
ax6.set_ylabel('Avg Documents')
ax6.set_title('Average Number of Documents')
ax6.legend()
ax6.grid(True, alpha=0.3)
ax6.set_xticks(k_values)

# 7. Average Tokens
ax7 = plt.subplot(3, 3, 7)
ax7.plot(k_values, metrics['topk']['avg_tokens'], 'o-', label='Top-k', linewidth=2, markersize=8)
ax7.plot(k_values, metrics['setr']['avg_tokens'], 's-', label='SetR', linewidth=2, markersize=8)
ax7.set_xlabel('k value')
ax7.set_ylabel('Avg Tokens')
ax7.set_title('Average Token Count')
ax7.legend()
ax7.grid(True, alpha=0.3)
ax7.set_xticks(k_values)

# 8. Performance Gap (SF Recall difference)
ax8 = plt.subplot(3, 3, 8)
gap = [metrics['topk']['sf_recall'][i] - metrics['setr']['sf_recall'][i] for i in range(3)]
colors = ['red' if g > 0 else 'green' for g in gap]
ax8.bar(k_values, gap, color=colors, alpha=0.6)
ax8.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax8.set_xlabel('k value')
ax8.set_ylabel('Gap (Top-k - SetR)')
ax8.set_title('SF Recall Performance Gap')
ax8.grid(True, alpha=0.3)
ax8.set_xticks(k_values)

# 9. Efficiency (Tokens saved)
ax9 = plt.subplot(3, 3, 9)
tokens_saved = [metrics['topk']['avg_tokens'][i] - metrics['setr']['avg_tokens'][i] for i in range(3)]
ax9.bar(k_values, tokens_saved, color='green', alpha=0.6)
ax9.set_xlabel('k value')
ax9.set_ylabel('Tokens Saved')
ax9.set_title('Token Efficiency (Top-k - SetR)')
ax9.grid(True, alpha=0.3)
ax9.set_xticks(k_values)

plt.tight_layout()
plt.savefig('results/results_analysis.png', dpi=300, bbox_inches='tight')
print("Saved: results/results_analysis.png")

# Create a second figure for detailed comparison
fig2, axes = plt.subplots(2, 2, figsize=(12, 10))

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
ax.bar(x - width/2, topk_values, width, label='Top-k', alpha=0.8)
ax.bar(x + width/2, setr_values, width, label='SetR', alpha=0.8)
ax.set_ylabel('Score')
ax.set_title('Performance Comparison (k=10)')
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, rotation=15, ha='right')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# Relative performance
ax = axes[0, 1]
relative_perf = [(setr_values[i] / topk_values[i] - 1) * 100 for i in range(len(topk_values))]
colors = ['green' if p >= 0 else 'red' for p in relative_perf]
ax.bar(x, relative_perf, color=colors, alpha=0.6)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax.set_ylabel('Relative Performance (%)')
ax.set_title('SetR vs Top-k (k=10, % difference)')
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, rotation=15, ha='right')
ax.grid(True, alpha=0.3, axis='y')

# Document efficiency
ax = axes[1, 0]
doc_data = {
    'Top-k': metrics['topk']['avg_docs'],
    'SetR': metrics['setr']['avg_docs']
}
x_pos = np.arange(len(k_values))
width = 0.35
ax.bar(x_pos - width/2, doc_data['Top-k'], width, label='Top-k', alpha=0.8)
ax.bar(x_pos + width/2, doc_data['SetR'], width, label='SetR', alpha=0.8)
ax.set_xlabel('k value')
ax.set_ylabel('Average Documents')
ax.set_title('Document Usage Comparison')
ax.set_xticks(x_pos)
ax.set_xticklabels(k_values)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# Token efficiency
ax = axes[1, 1]
token_data = {
    'Top-k': metrics['topk']['avg_tokens'],
    'SetR': metrics['setr']['avg_tokens']
}
ax.bar(x_pos - width/2, token_data['Top-k'], width, label='Top-k', alpha=0.8)
ax.bar(x_pos + width/2, token_data['SetR'], width, label='SetR', alpha=0.8)
ax.set_xlabel('k value')
ax.set_ylabel('Average Tokens')
ax.set_title('Token Usage Comparison')
ax.set_xticks(x_pos)
ax.set_xticklabels(k_values)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/detailed_comparison.png', dpi=300, bbox_inches='tight')
print("Saved: results/detailed_comparison.png")

# Print summary statistics
print("\n=== Summary Statistics ===")
for k_idx, k in enumerate(k_values):
    print(f"\nk={k}:")
    print(f"  Top-k SF Recall: {metrics['topk']['sf_recall'][k_idx]:.3f}")
    print(f"  SetR SF Recall:  {metrics['setr']['sf_recall'][k_idx]:.3f}")
    print(f"  Gap:             {metrics['topk']['sf_recall'][k_idx] - metrics['setr']['sf_recall'][k_idx]:.3f}")
    print(f"  Top-k Docs:      {metrics['topk']['avg_docs'][k_idx]:.1f}")
    print(f"  SetR Docs:       {metrics['setr']['avg_docs'][k_idx]:.1f}")
    print(f"  Docs Saved:      {metrics['topk']['avg_docs'][k_idx] - metrics['setr']['avg_docs'][k_idx]:.1f}")
    print(f"  Top-k Tokens:    {metrics['topk']['avg_tokens'][k_idx]:.1f}")
    print(f"  SetR Tokens:     {metrics['setr']['avg_tokens'][k_idx]:.1f}")
    print(f"  Tokens Saved:    {metrics['topk']['avg_tokens'][k_idx] - metrics['setr']['avg_tokens'][k_idx]:.1f}")

print("\nAnalysis complete!")
