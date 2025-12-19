#!/usr/bin/env python3
"""
2-opt 최적화 효과 분석 스크립트
실험 로그에서 2-opt 개선도와 최종 답변 품질의 상관관계를 분석합니다.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns


def parse_experiment_logs(log_file: str) -> Dict:
    """실험 로그 파싱"""
    results = {
        'with_2opt': [],
        'without_2opt': [],
        'gains': [],
        'swap_counts': [],
        'answer_quality': []
    }

    # 로그에서 2-opt 관련 정보 추출
    # TODO: 실제 로그 파일 형식에 맞게 구현

    return results


def analyze_2opt_effectiveness(
    results_with_2opt: str,
    results_without_2opt: str = None
) -> Dict:
    """
    2-opt 최적화의 효과성을 분석합니다.

    Args:
        results_with_2opt: 2-opt 적용한 결과 파일
        results_without_2opt: 2-opt 미적용 결과 파일 (optional)

    Returns:
        분석 결과 딕셔너리
    """

    analysis = {
        'improvement_rate': 0.0,
        'avg_gain': 0.0,
        'median_gain': 0.0,
        'max_gain': 0.0,
        'min_gain': 0.0,
        'time_overhead': 0.0,
        'quality_correlation': 0.0
    }

    # 2-opt 적용 결과 로드
    with open(results_with_2opt, 'r') as f:
        data_with = json.load(f)

    # 개선도 통계
    gains = []
    swap_counts = []

    for sample in data_with.get('samples', []):
        if 'optimization' in sample and '2opt' in sample['optimization']:
            opt_info = sample['optimization']['2opt']
            if opt_info.get('improved', False):
                gains.append(opt_info.get('gain', 0.0))
                swap_counts.append(opt_info.get('num_swaps', 0))

    if gains:
        analysis['improvement_rate'] = len(gains) / len(data_with.get('samples', []))
        analysis['avg_gain'] = np.mean(gains)
        analysis['median_gain'] = np.median(gains)
        analysis['max_gain'] = np.max(gains)
        analysis['min_gain'] = np.min(gains)
        analysis['avg_swaps'] = np.mean(swap_counts) if swap_counts else 0

    # 2-opt 미적용 결과와 비교 (있는 경우)
    if results_without_2opt:
        with open(results_without_2opt, 'r') as f:
            data_without = json.load(f)

        # 답변 품질 비교 (F1, EM 등)
        f1_with = [s.get('f1', 0) for s in data_with.get('samples', [])]
        f1_without = [s.get('f1', 0) for s in data_without.get('samples', [])]

        if f1_with and f1_without:
            analysis['f1_improvement'] = np.mean(f1_with) - np.mean(f1_without)
            analysis['f1_improvement_pct'] = (
                analysis['f1_improvement'] / np.mean(f1_without) * 100
            )

        # 시간 오버헤드
        time_with = [s.get('optimization_time', 0) for s in data_with.get('samples', [])]
        time_without = [s.get('optimization_time', 0) for s in data_without.get('samples', [])]

        if time_with and time_without:
            analysis['time_overhead'] = np.mean(time_with) - np.mean(time_without)
            analysis['time_overhead_pct'] = (
                analysis['time_overhead'] / np.mean(time_without) * 100
            )

    return analysis


def visualize_2opt_impact(analysis: Dict, output_dir: str = "docs/analysis"):
    """2-opt 효과 시각화"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. 개선도 분포
    if 'gains_distribution' in analysis:
        axes[0, 0].hist(analysis['gains_distribution'], bins=30, edgecolor='black')
        axes[0, 0].set_title('2-opt Gain Distribution')
        axes[0, 0].set_xlabel('Gain')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(analysis['avg_gain'], color='red',
                          linestyle='--', label=f'Mean: {analysis["avg_gain"]:.4f}')
        axes[0, 0].legend()

    # 2. 스왑 횟수 분포
    if 'swap_counts_distribution' in analysis:
        axes[0, 1].bar(*np.unique(analysis['swap_counts_distribution'], return_counts=True))
        axes[0, 1].set_title('Number of Swaps Distribution')
        axes[0, 1].set_xlabel('Number of Swaps')
        axes[0, 1].set_ylabel('Frequency')

    # 3. 개선도 vs 답변 품질
    if 'gains' in analysis and 'f1_scores' in analysis:
        axes[1, 0].scatter(analysis['gains'], analysis['f1_scores'], alpha=0.5)
        axes[1, 0].set_title('2-opt Gain vs F1 Score')
        axes[1, 0].set_xlabel('2-opt Gain')
        axes[1, 0].set_ylabel('F1 Score')

        # 상관관계 표시
        correlation = np.corrcoef(analysis['gains'], analysis['f1_scores'])[0, 1]
        axes[1, 0].text(0.05, 0.95, f'Correlation: {correlation:.3f}',
                       transform=axes[1, 0].transAxes, verticalalignment='top')

    # 4. 시간 오버헤드
    if 'time_with_2opt' in analysis and 'time_without_2opt' in analysis:
        methods = ['Without 2-opt', 'With 2-opt']
        times = [analysis['time_without_2opt'], analysis['time_with_2opt']]
        axes[1, 1].bar(methods, times)
        axes[1, 1].set_title('Optimization Time Comparison')
        axes[1, 1].set_ylabel('Time (seconds)')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/2opt_analysis.png', dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {output_dir}/2opt_analysis.png")


def generate_recommendation(analysis: Dict) -> str:
    """분석 결과 기반 권장사항 생성"""

    recommendation = "## 2-opt 최적화 권장사항\n\n"

    # 개선 효과
    if analysis.get('avg_gain', 0) > 0.01:  # 1% 이상
        recommendation += "✅ **개선 효과**: 평균 {:.2%}의 의미있는 개선을 보입니다.\n".format(
            analysis['avg_gain']
        )
    else:
        recommendation += "⚠️ **개선 효과**: 평균 {:.2%}의 제한적인 개선입니다.\n".format(
            analysis['avg_gain']
        )

    # 답변 품질 개선
    if 'f1_improvement_pct' in analysis:
        if analysis['f1_improvement_pct'] > 1.0:  # 1% 이상
            recommendation += "✅ **답변 품질**: F1 score가 {:.2f}% 향상되었습니다.\n".format(
                analysis['f1_improvement_pct']
            )
        else:
            recommendation += "⚠️ **답변 품질**: F1 score가 {:.2f}% 향상 (미미).\n".format(
                analysis['f1_improvement_pct']
            )

    # 시간 오버헤드
    if 'time_overhead_pct' in analysis:
        if analysis['time_overhead_pct'] < 10:
            recommendation += "✅ **시간 비용**: {:.1f}%의 낮은 오버헤드입니다.\n".format(
                analysis['time_overhead_pct']
            )
        elif analysis['time_overhead_pct'] < 50:
            recommendation += "⚠️ **시간 비용**: {:.1f}%의 중간 오버헤드입니다.\n".format(
                analysis['time_overhead_pct']
            )
        else:
            recommendation += "❌ **시간 비용**: {:.1f}%의 높은 오버헤드입니다.\n".format(
                analysis['time_overhead_pct']
            )

    # 최종 권장사항
    recommendation += "\n### 최종 결론\n\n"

    score = 0
    if analysis.get('avg_gain', 0) > 0.01:
        score += 1
    if analysis.get('f1_improvement_pct', 0) > 1.0:
        score += 1
    if analysis.get('time_overhead_pct', 100) < 30:
        score += 1

    if score >= 2:
        recommendation += "**권장**: 2-opt 최적화를 계속 사용하세요.\n"
    elif score == 1:
        recommendation += "**조건부 권장**: 정확도가 중요한 경우에만 사용하세요.\n"
    else:
        recommendation += "**비권장**: 2-opt를 비활성화하는 것을 고려하세요.\n"

    return recommendation


def main():
    """메인 분석 실행"""
    import argparse

    parser = argparse.ArgumentParser(description='2-opt 최적화 효과 분석')
    parser.add_argument('--with-2opt', required=True,
                       help='2-opt 적용 결과 파일')
    parser.add_argument('--without-2opt',
                       help='2-opt 미적용 결과 파일 (비교용)')
    parser.add_argument('--output-dir', default='docs/analysis',
                       help='출력 디렉토리')

    args = parser.parse_args()

    # 분석 실행
    print("🔍 2-opt 최적화 효과 분석 중...")
    analysis = analyze_2opt_effectiveness(
        args.with_2opt,
        args.without_2opt
    )

    # 결과 출력
    print("\n" + "="*60)
    print("📊 분석 결과")
    print("="*60)
    print(f"개선 비율: {analysis['improvement_rate']:.1%}")
    print(f"평균 개선도: {analysis['avg_gain']:.4f} ({analysis['avg_gain']*100:.2f}%)")
    print(f"중간값: {analysis['median_gain']:.4f}")
    print(f"최대: {analysis['max_gain']:.4f} / 최소: {analysis['min_gain']:.4f}")
    print(f"평균 스왑 횟수: {analysis.get('avg_swaps', 0):.1f}")

    if 'f1_improvement_pct' in analysis:
        print(f"\nF1 Score 개선: {analysis['f1_improvement_pct']:+.2f}%")

    if 'time_overhead_pct' in analysis:
        print(f"시간 오버헤드: {analysis['time_overhead_pct']:+.1f}%")

    # 권장사항 생성 및 저장
    recommendation = generate_recommendation(analysis)
    print("\n" + recommendation)

    output_path = Path(args.output_dir) / '2opt_recommendation.md'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(recommendation)
    print(f"\n권장사항이 {output_path}에 저장되었습니다.")

    # 시각화 생성
    if args.without_2opt:
        visualize_2opt_impact(analysis, args.output_dir)


if __name__ == '__main__':
    main()
