#!/usr/bin/env python3
"""
Wikipedia 사전 임베딩 다운로드 스크립트
DPR에서 제공하는 Wikipedia 코퍼스 + 사전 계산된 임베딩을 다운로드
"""

import os
import sys
import gzip
import requests
from pathlib import Path
from typing import Dict, Any

def download_file(url: str, filename: Path, description: str = "") -> bool:
    """큰 파일을 청크 단위로 다운로드"""
    print(f"📥 다운로드 시작: {description or filename.name}")

    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))

        with open(filename, 'wb') as f:
            downloaded = 0
            chunk_size = 8192

            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)

                    # 진행률 표시
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        mb_downloaded = downloaded / (1024 * 1024)
                        mb_total = total_size / (1024 * 1024)
                        print(f"\r  진행률: {percent:.1f}% ({mb_downloaded:.1f}MB / {mb_total:.1f}MB)",
                              end='', flush=True)
                    else:
                        mb_downloaded = downloaded / (1024 * 1024)
                        print(f"\r  다운로드: {mb_downloaded:.1f}MB", end='', flush=True)

        print(f"\n✅ 다운로드 완료: {filename.name}")
        return True

    except Exception as e:
        print(f"\n❌ 다운로드 실패: {e}")
        # 실패한 파일 삭제
        if filename.exists():
            filename.unlink()
        return False

def extract_gzip(gz_file: Path) -> bool:
    """gzip 파일 압축 해제"""
    try:
        output_file = gz_file.with_suffix('')  # .gz 확장자 제거

        if output_file.exists():
            print(f"✅ 이미 압축 해제됨: {output_file.name}")
            return True

        print(f"📦 압축 해제 중: {gz_file.name}")

        with gzip.open(gz_file, 'rb') as f_in:
            with open(output_file, 'wb') as f_out:
                chunk_size = 8192
                while True:
                    chunk = f_in.read(chunk_size)
                    if not chunk:
                        break
                    f_out.write(chunk)

        print(f"✅ 압축 해제 완료: {output_file.name}")

        # 원본 .gz 파일 삭제 (공간 절약)
        gz_file.unlink()
        print(f"🗑️  압축 파일 삭제: {gz_file.name}")

        return True

    except Exception as e:
        print(f"❌ 압축 해제 실패: {e}")
        return False

def check_file_size(file_path: Path) -> str:
    """파일 크기를 사람이 읽기 쉬운 형태로 반환"""
    if not file_path.exists():
        return "존재하지 않음"

    size = file_path.stat().st_size

    if size < 1024:
        return f"{size} bytes"
    elif size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    elif size < 1024 * 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    else:
        return f"{size / (1024 * 1024 * 1024):.1f} GB"

def main():
    """메인 다운로드 함수"""
    print("=" * 60)
    print("🔥 Wikipedia 사전 임베딩 다운로드")
    print("=" * 60)

    # 디렉토리 생성
    corpus_dir = Path("corpus/wikipedia")
    corpus_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 작업 디렉토리: {corpus_dir.absolute()}")

    # 다운로드할 파일들 정의
    files_to_download = [
        {
            "url": "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz",
            "filename": corpus_dir / "psgs_w100.tsv.gz",
            "description": "Wikipedia 텍스트 코퍼스 (압축, ~11GB)",
            "extract": True
        },
        {
            "url": "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/single/wikipedia_passages_full.pkl",
            "filename": corpus_dir / "wikipedia_passages_full.pkl",
            "description": "Wikipedia 전체 패시지 (pickle, ~3GB)",
            "extract": False
        },
        {
            "url": "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/single/wikipedia_passages_embeddings.pkl",
            "filename": corpus_dir / "wikipedia_passages_embeddings.pkl",
            "description": "사전 계산된 임베딩 (pickle, ~15GB)",
            "extract": False
        }
    ]

    print(f"\n📋 다운로드 예정 파일: {len(files_to_download)}개")
    for i, file_info in enumerate(files_to_download, 1):
        status = "✅ 존재" if file_info["filename"].exists() else "⏳ 대기"
        size = check_file_size(file_info["filename"])
        print(f"  {i}. {file_info['description']} - {status} ({size})")

    # 사용자 확인
    print(f"\n⚠️  총 다운로드 크기: ~29GB (압축 해제 후)")
    print(f"📂 저장 위치: {corpus_dir.absolute()}")

    user_input = input("\n계속하시겠습니까? (y/N): ").strip().lower()
    if user_input not in ['y', 'yes']:
        print("❌ 다운로드 취소")
        return

    print("\n🚀 다운로드 시작!")
    print("-" * 60)

    success_count = 0

    for i, file_info in enumerate(files_to_download, 1):
        print(f"\n[{i}/{len(files_to_download)}] {file_info['description']}")

        filename = file_info["filename"]

        # 이미 존재하는 파일 확인
        final_file = filename.with_suffix('') if file_info.get('extract') else filename

        if final_file.exists():
            size = check_file_size(final_file)
            print(f"✅ 이미 존재: {final_file.name} ({size})")
            success_count += 1
            continue

        # 다운로드 실행
        success = download_file(file_info["url"], filename, file_info["description"])

        if success:
            # gzip 파일인 경우 압축 해제
            if file_info.get('extract') and filename.suffix == '.gz':
                extract_success = extract_gzip(filename)
                if extract_success:
                    success_count += 1
                else:
                    print(f"⚠️  압축 해제 실패, 원본 파일은 유지됨: {filename}")
            else:
                success_count += 1
        else:
            print(f"❌ 다운로드 실패: {filename.name}")

    # 결과 요약
    print("\n" + "=" * 60)
    print("📊 다운로드 결과")
    print("=" * 60)
    print(f"✅ 성공: {success_count}/{len(files_to_download)}")
    print(f"❌ 실패: {len(files_to_download) - success_count}")

    # 최종 파일 목록
    print(f"\n📁 {corpus_dir} 디렉토리 내용:")
    if corpus_dir.exists():
        for file_path in sorted(corpus_dir.iterdir()):
            if file_path.is_file():
                size = check_file_size(file_path)
                print(f"  📄 {file_path.name} ({size})")

    if success_count == len(files_to_download):
        print(f"\n🎉 모든 파일 다운로드 완료!")
        print(f"💡 이제 experiment_setr_comparison.py를 실행할 수 있습니다.")
    else:
        print(f"\n⚠️  일부 파일 다운로드 실패. 다시 실행하여 재시도하세요.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\n⚠️  사용자가 중단했습니다.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 예외 발생: {e}")
        sys.exit(1)