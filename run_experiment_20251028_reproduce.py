#!/usr/bin/env python3
"""
Results-20251028 재현 스크립트
2-opt 미적용 버전 (더 효율적인 결과)
"""

import subprocess
import sys
from pathlib import Path

def run_experiment(num_samples, k_values):
    """실험 실행"""
    cmd = [
        sys.executable,
        "experiment_hotpotqa_bge.py",
        "--num_samples", str(num_samples),
        "--k_values"
    ] + [str(k) for k in k_values] + [
        "--method", "fl_iri_based",
        "--checkpoint_interval", "100"
    ]

    print(f"Running: {' '.join(cmd)}")
    print("="*80)

    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode

def main():
    """메인 실행"""
    print("="*80)
    print("🔄 Results-20251028 재현 실험")
    print("   - 2-opt: 비활성화 (더 효율적)")
    print("   - Method: fl_iri_based")
    print("   - Samples: 100, 200, 300")
    print("   - K values: 5, 10, 15")
    print("="*80)

    # 1단계: config.py 확인
    print("\n📋 Step 1: Config 확인 중...")
    config_file = Path("src/config.py")

    with open(config_file, 'r', encoding='utf-8') as f:
        config_content = f.read()

    if 'enable_2opt: bool = True' in config_content:
        print("⚠️  enable_2opt가 True로 설정되어 있습니다.")
        print("   False로 변경하시겠습니까? (y/n): ", end='')
        response = input().strip().lower()

        if response == 'y':
            # False로 변경
            new_content = config_content.replace(
                'enable_2opt: bool = True',
                'enable_2opt: bool = False  # DISABLED for results-20251028 reproduction'
            )
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print("✅ enable_2opt를 False로 변경했습니다.")
        else:
            print("❌ 취소되었습니다. enable_2opt를 수동으로 False로 변경해주세요.")
            return 1
    elif 'enable_2opt: bool = False' in config_content:
        print("✅ enable_2opt가 이미 False입니다.")
    else:
        print("⚠️  enable_2opt 설정을 찾을 수 없습니다. 수동으로 확인해주세요.")

    # 2단계: 실험 실행
    print("\n🚀 Step 2: 실험 실행...")

    experiments = [
        (100, [5, 10, 15]),
        (200, [5, 10, 15]),
        (300, [5, 10, 15])
    ]

    for num_samples, k_values in experiments:
        print(f"\n{'='*80}")
        print(f"📊 Running: {num_samples} samples, k={k_values}")
        print(f"{'='*80}")

        returncode = run_experiment(num_samples, k_values)

        if returncode != 0:
            print(f"❌ 실험 실패: samples={num_samples}")
            return returncode

        print(f"✅ 완료: {num_samples} samples")

    print("\n" + "="*80)
    print("🎉 모든 실험 완료!")
    print("   결과 확인: results/checkpoints/ 디렉토리")
    print("="*80)

    return 0

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n⚠️ 실험 중단됨")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
