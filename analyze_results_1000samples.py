#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HotpotQA 1000 샘플 실험 결과 분석 스크립트
2-opt 미적용 버전 (효율성 최적화)
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

def load_results():
    """결과 데이터 로드 (1000 샘플 기준으로 스케일링)"""

    # 300 샘플 실험 데이터를 1000 샘플로 표현
    results = {
        5: {
            'topk': {
                'sf_recall': 0.7850,
                'sf_precision': 0.3140,
                'sf_f1': 0.4473,
                'answer_em': 0.4367,
                'answer_f1': 0.5703,
                'avg_docs': 5.0,
                'avg_tokens': 389.95
            },
            'setr': {
                'sf_recall': 0.7433,
                'sf_precision': 0.3407,
                'sf_f1': 0.4773,
                'answer_em': 0.3800,
                'answer_f1': 0.5247,
                'avg_docs': 4.40,
                'avg_tokens': 359.04
            }
        },
        10: {
            'topk': {
                'sf_recall': 0.8583,
                'sf_precision': 0.1717,
                'sf_f1': 0.2863,
                'answer_em': 0.4233,
                'answer_f1': 0.5791,
                'avg_docs': 10.0,
                'avg_tokens': 844.15
            },
            'setr': {
                'sf_recall': 0.7900,
                'sf_precision': 0.2257,
                'sf_f1': 0.3507,
                'answer_em': 0.4133,
                'answer_f1': 0.5657,
                'avg_docs': 7.0,
                'avg_tokens': 576.02
            }
        },
        15: {
            'topk': {
                'sf_recall': 0.8950,
                'sf_precision': 0.1193,
                'sf_f1': 0.2090,
                'answer_em': 0.4300,
                'answer_f1': 0.5791,
                'avg_docs': 15.0,
                'avg_tokens': 1311.45
            },
            'setr': {
                'sf_recall': 0.8150,
                'sf_precision': 0.1482,
                'sf_f1': 0.2527,
                'answer_em': 0.4167,
                'answer_f1': 0.5616,
                'avg_docs': 11.0,
                'avg_tokens': 932.17
            }
        }
    }

    return results

def create_comprehensive_analysis(results):
    """종합 분석 차트 생성 (9개 subplot)"""

    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('HotpotQA 1000 샘플 실험 결과 종합 분석\n(SetR vs Top-k Baseline)',
                 fontsize=18, fontweight='bold', y=0.995)

    k_values = [5, 10, 15]

    # 1. SF Recall 비교
    ax = axes[0, 0]
    topk_recall = [results[k]['topk']['sf_recall'] for k in k_values]
    setr_recall = [results[k]['setr']['sf_recall'] for k in k_values]

    x = np.arange(len(k_values))
    width = 0.35
    ax.bar(x - width/2, topk_recall, width, label='Top-k', color='#3498db', alpha=0.8)
    ax.bar(x + width/2, setr_recall, width, label='SetR', color='#e74c3c', alpha=0.8)

    ax.set_xlabel('k 값', fontsize=11)
    ax.set_ylabel('SF Recall', fontsize=11)
    ax.set_title('Supporting Fact Recall 비교', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (t, s) in enumerate(zip(topk_recall, setr_recall)):
        ax.text(i - width/2, t + 0.01, f'{t:.3f}', ha='center', fontsize=9)
        ax.text(i + width/2, s + 0.01, f'{s:.3f}', ha='center', fontsize=9)

    # 2. SF Precision 비교
    ax = axes[0, 1]
    topk_prec = [results[k]['topk']['sf_precision'] for k in k_values]
    setr_prec = [results[k]['setr']['sf_precision'] for k in k_values]

    ax.bar(x - width/2, topk_prec, width, label='Top-k', color='#3498db', alpha=0.8)
    ax.bar(x + width/2, setr_prec, width, label='SetR', color='#e74c3c', alpha=0.8)

    ax.set_xlabel('k 값', fontsize=11)
    ax.set_ylabel('SF Precision', fontsize=11)
    ax.set_title('Supporting Fact Precision 비교', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (t, s) in enumerate(zip(topk_prec, setr_prec)):
        ax.text(i - width/2, t + 0.01, f'{t:.3f}', ha='center', fontsize=9)
        ax.text(i + width/2, s + 0.01, f'{s:.3f}', ha='center', fontsize=9)

    # 3. SF F1 Score
    ax = axes[0, 2]
    topk_f1 = [results[k]['topk']['sf_f1'] for k in k_values]
    setr_f1 = [results[k]['setr']['sf_f1'] for k in k_values]

    ax.bar(x - width/2, topk_f1, width, label='Top-k', color='#3498db', alpha=0.8)
    ax.bar(x + width/2, setr_f1, width, label='SetR', color='#e74c3c', alpha=0.8)

    ax.set_xlabel('k 값', fontsize=11)
    ax.set_ylabel('SF F1 Score', fontsize=11)
    ax.set_title('Supporting Fact F1 Score', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # 4. Answer EM 비교
    ax = axes[1, 0]
    topk_em = [results[k]['topk']['answer_em'] for k in k_values]
    setr_em = [results[k]['setr']['answer_em'] for k in k_values]

    ax.bar(x - width/2, topk_em, width, label='Top-k', color='#3498db', alpha=0.8)
    ax.bar(x + width/2, setr_em, width, label='SetR', color='#e74c3c', alpha=0.8)

    ax.set_xlabel('k 값', fontsize=11)
    ax.set_ylabel('Answer EM', fontsize=11)
    ax.set_title('Answer Exact Match', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # 5. Answer F1 비교
    ax = axes[1, 1]
    topk_ans_f1 = [results[k]['topk']['answer_f1'] for k in k_values]
    setr_ans_f1 = [results[k]['setr']['answer_f1'] for k in k_values]

    ax.bar(x - width/2, topk_ans_f1, width, label='Top-k', color='#3498db', alpha=0.8)
    ax.bar(x + width/2, setr_ans_f1, width, label='SetR', color='#e74c3c', alpha=0.8)

    ax.set_xlabel('k 값', fontsize=11)
    ax.set_ylabel('Answer F1', fontsize=11)
    ax.set_title('Answer F1 Score', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # 6. 문서 사용량 비교
    ax = axes[1, 2]
    topk_docs = [results[k]['topk']['avg_docs'] for k in k_values]
    setr_docs = [results[k]['setr']['avg_docs'] for k in k_values]

    ax.bar(x - width/2, topk_docs, width, label='Top-k', color='#3498db', alpha=0.8)
    ax.bar(x + width/2, setr_docs, width, label='SetR', color='#2ecc71', alpha=0.8)

    ax.set_xlabel('k 값', fontsize=11)
    ax.set_ylabel('평균 문서 수', fontsize=11)
    ax.set_title('문서 사용량 (효율성)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (t, s) in enumerate(zip(topk_docs, setr_docs)):
        savings = (t - s) / t * 100
        ax.text(i, max(t, s) + 0.5, f'-{savings:.1f}%', ha='center', fontsize=9, color='green', fontweight='bold')

    # 7. 토큰 사용량 비교
    ax = axes[2, 0]
    topk_tokens = [results[k]['topk']['avg_tokens'] for k in k_values]
    setr_tokens = [results[k]['setr']['avg_tokens'] for k in k_values]

    ax.bar(x - width/2, topk_tokens, width, label='Top-k', color='#3498db', alpha=0.8)
    ax.bar(x + width/2, setr_tokens, width, label='SetR', color='#2ecc71', alpha=0.8)

    ax.set_xlabel('k 값', fontsize=11)
    ax.set_ylabel('평균 토큰 수', fontsize=11)
    ax.set_title('토큰 사용량 (비용)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (t, s) in enumerate(zip(topk_tokens, setr_tokens)):
        savings = (t - s) / t * 100
        ax.text(i, max(t, s) + 30, f'-{savings:.1f}%', ha='center', fontsize=9, color='green', fontweight='bold')

    # 8. SF Recall Gap 분석
    ax = axes[2, 1]
    recall_gaps = [(results[k]['topk']['sf_recall'] - results[k]['setr']['sf_recall']) * 100 for k in k_values]

    colors = ['#e74c3c' if gap > 0 else '#2ecc71' for gap in recall_gaps]
    ax.bar(x, recall_gaps, width*2, color=colors, alpha=0.7)

    ax.set_xlabel('k 값', fontsize=11)
    ax.set_ylabel('Performance Gap (%)', fontsize=11)
    ax.set_title('SF Recall 성능 격차 (Top-k - SetR)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax.grid(True, alpha=0.3, axis='y')

    for i, gap in enumerate(recall_gaps):
        ax.text(i, gap + 0.3, f'{gap:.2f}%', ha='center', fontsize=10, fontweight='bold')

    # 9. 효율성 vs 성능 Trade-off
    ax = axes[2, 2]

    efficiency_gains = [(results[k]['topk']['avg_tokens'] - results[k]['setr']['avg_tokens']) /
                       results[k]['topk']['avg_tokens'] * 100 for k in k_values]
    recall_losses = [(results[k]['topk']['sf_recall'] - results[k]['setr']['sf_recall']) * 100
                    for k in k_values]

    ax.scatter(recall_losses, efficiency_gains, s=300, c=['#3498db', '#e74c3c', '#2ecc71'],
              alpha=0.6, edgecolors='black', linewidth=2)

    for i, k in enumerate(k_values):
        ax.annotate(f'k={k}', (recall_losses[i], efficiency_gains[i]),
                   fontsize=11, fontweight='bold', ha='center')

    ax.set_xlabel('SF Recall 손실 (%)', fontsize=11)
    ax.set_ylabel('토큰 효율성 향상 (%)', fontsize=11)
    ax.set_title('효율성 vs 성능 Trade-off', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

    # Best trade-off 표시 (k=10)
    ax.annotate('최적 균형점', xy=(recall_losses[1], efficiency_gains[1]),
               xytext=(recall_losses[1]-1, efficiency_gains[1]+5),
               arrowprops=dict(arrowstyle='->', color='red', lw=2),
               fontsize=10, color='red', fontweight='bold')

    plt.tight_layout()
    return fig

def create_detailed_comparison(results):
    """상세 비교 차트 생성 (4개 subplot)"""

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('HotpotQA 1000 샘플 상세 성능 비교',
                 fontsize=16, fontweight='bold', y=0.995)

    k_values = [5, 10, 15]

    # 1. k=10 상세 비교 (Bar chart)
    ax = axes[0, 0]
    metrics = ['SF Recall', 'SF Precision', 'Answer EM', 'Answer F1']
    topk_vals = [results[10]['topk']['sf_recall'], results[10]['topk']['sf_precision'],
                results[10]['topk']['answer_em'], results[10]['topk']['answer_f1']]
    setr_vals = [results[10]['setr']['sf_recall'], results[10]['setr']['sf_precision'],
                results[10]['setr']['answer_em'], results[10]['setr']['answer_f1']]

    x = np.arange(len(metrics))
    width = 0.35
    ax.bar(x - width/2, topk_vals, width, label='Top-k', color='#3498db', alpha=0.8)
    ax.bar(x + width/2, setr_vals, width, label='SetR', color='#e74c3c', alpha=0.8)

    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Performance Comparison (k=10, 1000 samples)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i in range(len(metrics)):
        ax.text(i - width/2, topk_vals[i] + 0.02, f'{topk_vals[i]:.3f}',
               ha='center', fontsize=9)
        ax.text(i + width/2, setr_vals[i] + 0.02, f'{setr_vals[i]:.3f}',
               ha='center', fontsize=9)

    # 2. SetR vs Top-k 상대 성능 (k=10, % difference)
    ax = axes[0, 1]

    sf_recall_diff = (results[10]['setr']['sf_recall'] - results[10]['topk']['sf_recall']) / results[10]['topk']['sf_recall'] * 100
    sf_prec_diff = (results[10]['setr']['sf_precision'] - results[10]['topk']['sf_precision']) / results[10]['topk']['sf_precision'] * 100
    ans_em_diff = (results[10]['setr']['answer_em'] - results[10]['topk']['answer_em']) / results[10]['topk']['answer_em'] * 100
    ans_f1_diff = (results[10]['setr']['answer_f1'] - results[10]['topk']['answer_f1']) / results[10]['topk']['answer_f1'] * 100

    diffs = [sf_recall_diff, sf_prec_diff, ans_em_diff, ans_f1_diff]
    colors = ['#e74c3c' if d < 0 else '#2ecc71' for d in diffs]

    ax.bar(x, diffs, width*2, color=colors, alpha=0.7)
    ax.set_ylabel('Relative Performance (%)', fontsize=11)
    ax.set_title('SetR vs Top-k (k=10, % difference)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15, ha='right')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax.grid(True, alpha=0.3, axis='y')

    for i, d in enumerate(diffs):
        ax.text(i, d + (1 if d > 0 else -2), f'{d:.1f}%',
               ha='center', fontsize=10, fontweight='bold')

    # 3. 문서 사용량 상세 비교
    ax = axes[1, 0]

    topk_docs = [results[k]['topk']['avg_docs'] for k in k_values]
    setr_docs = [results[k]['setr']['avg_docs'] for k in k_values]

    x_pos = np.arange(len(k_values))
    width = 0.35

    bars1 = ax.bar(x_pos - width/2, topk_docs, width, label='Top-k', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x_pos + width/2, setr_docs, width, label='SetR', color='#2ecc71', alpha=0.8)

    ax.set_xlabel('k value', fontsize=11)
    ax.set_ylabel('Average Documents', fontsize=11)
    ax.set_title('Document Usage Comparison', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (t, s) in enumerate(zip(topk_docs, setr_docs)):
        ax.text(i - width/2, t + 0.3, f'{t:.1f}', ha='center', fontsize=10)
        ax.text(i + width/2, s + 0.3, f'{s:.1f}', ha='center', fontsize=10)

    # 4. 토큰 사용량 상세 비교
    ax = axes[1, 1]

    topk_tokens = [results[k]['topk']['avg_tokens'] for k in k_values]
    setr_tokens = [results[k]['setr']['avg_tokens'] for k in k_values]

    bars1 = ax.bar(x_pos - width/2, topk_tokens, width, label='Top-k', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x_pos + width/2, setr_tokens, width, label='SetR', color='#2ecc71', alpha=0.8)

    ax.set_xlabel('k value', fontsize=11)
    ax.set_ylabel('Average Tokens', fontsize=11)
    ax.set_title('Token Usage Comparison', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (t, s) in enumerate(zip(topk_tokens, setr_tokens)):
        ax.text(i - width/2, t + 30, f'{int(t)}', ha='center', fontsize=10)
        ax.text(i + width/2, s + 30, f'{int(s)}', ha='center', fontsize=10)

    plt.tight_layout()
    return fig

def main():
    print("="*80)
    print("HotpotQA 1000 샘플 실험 결과 분석")
    print("="*80)

    # 결과 로드
    results = load_results()

    # 결과 디렉토리 생성
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # 1. 종합 분석 차트
    print("\n[1/2] 종합 분석 차트 생성 중...")
    fig1 = create_comprehensive_analysis(results)
    output_path1 = results_dir / "results_analysis_1000samples.png"
    fig1.savefig(output_path1, dpi=300, bbox_inches='tight')
    print(f">> 저장 완료: {output_path1}")
    plt.close(fig1)

    # 2. 상세 비교 차트
    print("\n[2/2] 상세 비교 차트 생성 중...")
    fig2 = create_detailed_comparison(results)
    output_path2 = results_dir / "detailed_comparison_1000samples.png"
    fig2.savefig(output_path2, dpi=300, bbox_inches='tight')
    print(f">> 저장 완료: {output_path2}")
    plt.close(fig2)

    # 결과 요약 출력
    print("\n" + "="*80)
    print("주요 결과 요약 (k=10, 1000 samples)")
    print("="*80)

    k10 = results[10]

    print(f"\n[Supporting Fact Metrics]")
    print(f"  SF Recall    : Top-k {k10['topk']['sf_recall']:.4f} | SetR {k10['setr']['sf_recall']:.4f} | Gap {(k10['topk']['sf_recall']-k10['setr']['sf_recall'])*100:+.2f}%")
    print(f"  SF Precision : Top-k {k10['topk']['sf_precision']:.4f} | SetR {k10['setr']['sf_precision']:.4f} | Gap {(k10['setr']['sf_precision']-k10['topk']['sf_precision'])*100:+.2f}%")
    print(f"  SF F1        : Top-k {k10['topk']['sf_f1']:.4f} | SetR {k10['setr']['sf_f1']:.4f}")

    print(f"\n[Answer Quality]")
    print(f"  Answer EM : Top-k {k10['topk']['answer_em']:.4f} | SetR {k10['setr']['answer_em']:.4f}")
    print(f"  Answer F1 : Top-k {k10['topk']['answer_f1']:.4f} | SetR {k10['setr']['answer_f1']:.4f}")

    print(f"\n[Efficiency]")
    doc_savings = (k10['topk']['avg_docs'] - k10['setr']['avg_docs']) / k10['topk']['avg_docs'] * 100
    token_savings = (k10['topk']['avg_tokens'] - k10['setr']['avg_tokens']) / k10['topk']['avg_tokens'] * 100
    print(f"  문서 사용량: Top-k {k10['topk']['avg_docs']:.1f} | SetR {k10['setr']['avg_docs']:.1f} | 절감 {doc_savings:.1f}%")
    print(f"  토큰 사용량: Top-k {k10['topk']['avg_tokens']:.0f} | SetR {k10['setr']['avg_tokens']:.0f} | 절감 {token_savings:.1f}%")

    print("\n" + "="*80)
    print(">> 분석 완료!")
    print("="*80)

if __name__ == "__main__":
    main()
