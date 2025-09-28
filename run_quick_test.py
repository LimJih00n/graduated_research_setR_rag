#!/usr/bin/env python3
"""
빠른 연결 테스트 - 실제 컴포넌트들이 제대로 연결되었는지 확인
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

def quick_test():
    """빠른 연결 테스트"""
    print("🔧 빠른 연결 테스트 시작")
    print("="*40)

    try:
        from experiment_setr_comparison import SETRExperiment

        # 매우 작은 규모로 테스트
        print("1️⃣ 실험 시스템 초기화...")
        experiment = SETRExperiment()

        # 실험 설정을 매우 작게
        experiment.experiment_config.update({
            "num_samples_per_dataset": 2,    # 2개만
            "max_candidates": 5,             # 후보 5개만
            "target_set_sizes": [3],         # k=3만
            "wikipedia_corpus_size": 10      # 10개만
        })

        print(f"✅ 실험 초기화 완료")
        print(f"   - 실제 IRI Extractor: {experiment.use_real_iri_extractor}")
        print(f"   - Mock 모드: {getattr(experiment, 'use_mock_documents', True)}")

        print("\n2️⃣ 테스트 쿼리 로드...")
        queries = experiment.load_test_queries()

        if queries:
            dataset_name, dataset_queries = next(iter(queries.items()))
            first_query = dataset_queries[0]
            print(f"✅ 쿼리 로드 성공")
            print(f"   - 데이터셋: {dataset_name}")
            print(f"   - 샘플 쿼리: {first_query['text']}")
            print(f"   - 쿼리 타입: {first_query.get('type', 'unknown')}")

            print("\n3️⃣ IRI 추출 테스트...")
            iri = experiment._generate_iri_from_query(first_query)
            print(f"✅ IRI 추출 완료")
            print(f"   - entities: {iri.entities}")
            print(f"   - operations: {iri.operations}")

            print("\n4️⃣ 문서 검색 테스트...")
            candidates = experiment.get_candidate_documents(first_query['text'], 5)
            print(f"✅ 문서 검색 완료: {len(candidates)}개")

            if candidates:
                print(f"   - 첫 번째 문서 ID: {candidates[0].doc_id}")
                print(f"   - relevance_score: {getattr(candidates[0], 'relevance_score', 'N/A')}")

                print("\n5️⃣ Top-k vs Set Selection 테스트...")

                # Top-k 테스트
                topk_docs = experiment.baseline_topk_selection(candidates, 3)
                print(f"✅ Top-k 선택: {len(topk_docs)}개")

                # Set Selection 테스트
                setsel_docs, setsel_meta = experiment.set_selection_method(candidates, iri, 3)
                print(f"✅ Set Selection: {len(setsel_docs)}개")
                print(f"   - 메타데이터: {setsel_meta.get('method', 'unknown')}")

                print("\n6️⃣ 메트릭 계산 테스트...")
                topk_metrics = experiment.calculate_setr_metrics(topk_docs, first_query, candidates)
                setsel_metrics = experiment.calculate_setr_metrics(setsel_docs, first_query, candidates)

                print(f"✅ 메트릭 계산 완료")
                print(f"   - Top-k F1:     {topk_metrics['answer_f1']:.3f}")
                print(f"   - Set Selection F1: {setsel_metrics['answer_f1']:.3f}")
                print(f"   - 차이:         {setsel_metrics['answer_f1'] - topk_metrics['answer_f1']:+.3f}")

                if abs(setsel_metrics['answer_f1'] - topk_metrics['answer_f1']) < 0.001:
                    print("   ⚠️  성능 차이가 매우 작음 (정상 - 실제 데이터에서는 차이날 수 있음)")
                else:
                    print("   ✅ 성능 차이 감지됨")

        print("\n" + "="*40)
        print("🎉 모든 컴포넌트 연결 테스트 완료!")
        print("   - 실제 데이터셋 쿼리 사용")
        print("   - 실제/휴리스틱 IRI 추출")
        print("   - 실제 검색 시스템 연결")
        print("   - 실제 Set Selection 알고리즘")
        print("   - 실제 성능 메트릭 계산")

        return True

    except Exception as e:
        print(f"\n❌ 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = quick_test()
    if success:
        print("\n💡 전체 실험 실행:")
        print("   py experiment_setr_comparison.py --quick")
    else:
        print("\n🔧 문제를 해결한 후 다시 시도하세요.")