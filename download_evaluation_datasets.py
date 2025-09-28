#!/usr/bin/env python3
"""
SETR 논문 평가 데이터셋 다운로더
HotpotQA, 2WikiMultiHopQA, MuSiQue, MultiHopRAG 다운로드
"""

import os
import json
import urllib.request
from pathlib import Path

def download_file(url, filepath):
    """파일 다운로드"""
    def format_bytes(bytes):
        for unit in ['B', 'KB', 'MB', 'GB']:
            if bytes < 1024.0:
                return f"{bytes:.1f}{unit}"
            bytes /= 1024.0
        return f"{bytes:.1f}TB"

    print(f"📥 다운로드: {url}")
    print(f"💾 저장: {filepath}")

    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        req = urllib.request.Request(url, headers=headers)

        with urllib.request.urlopen(req) as response:
            total_size = int(response.headers.get('Content-Length', 0))
            if total_size > 0:
                print(f"📊 크기: {format_bytes(total_size)}")

            downloaded = 0
            with open(filepath, 'wb') as f:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)

                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\r진행률: {percent:.1f}%", end='')

            print("\n✅ 다운로드 완료!")
            return True

    except Exception as e:
        print(f"\n❌ 실패: {e}")
        return False

def main():
    print("="*60)
    print("   SETR 평가 데이터셋 다운로더")
    print("="*60)

    # 데이터셋 디렉토리 생성
    datasets_dir = Path("datasets") / "evaluation"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    # 평가 데이터셋 목록
    datasets = [
        {
            'name': 'HotpotQA Dev',
            'url': 'http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json',
            'filename': 'hotpot_dev.json'
        },
        {
            'name': '2WikiMultiHopQA Dev',
            'url': 'https://github.com/Alab-NII/2wikimultihop/raw/master/dataset/dev.json',
            'filename': '2wiki_dev.json'
        },
        {
            'name': 'MuSiQue Dev',
            'url': 'https://raw.githubusercontent.com/StonyBrookNLP/musique/main/dataset/musique_ans_v1.0_dev.jsonl',
            'filename': 'musique_dev.jsonl'
        },
        {
            'name': 'MultiHopRAG',
            'url': 'https://github.com/yixuantt/MultiHop-RAG/raw/main/MultiHopRAG.json',
            'filename': 'multihop_rag.json'
        }
    ]

    success_count = 0

    for dataset in datasets:
        print(f"\n{'='*50}")
        print(f"📚 {dataset['name']} 다운로드 중...")
        print(f"{'='*50}")

        filepath = datasets_dir / dataset['filename']

        if filepath.exists():
            print(f"✅ 이미 존재: {filepath}")
            success_count += 1
            continue

        if download_file(dataset['url'], str(filepath)):
            success_count += 1
            print(f"📁 저장 위치: {filepath}")

    print(f"\n{'='*60}")
    print("📊 다운로드 결과")
    print(f"{'='*60}")
    print(f"✅ 성공: {success_count}/{len(datasets)} 데이터셋")

    if success_count == len(datasets):
        print("\n🎉 모든 평가 데이터셋 준비 완료!")
        print("\n📝 다음 단계:")
        print("1. 데이터 전처리 및 포맷 확인")
        print("2. SETR 실험 실행:")
        print("   python3 run_setr_experiment.py")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ 다운로드 취소됨")
    except Exception as e:
        print(f"\n❌ 오류: {e}")