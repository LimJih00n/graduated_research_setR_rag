#!/usr/bin/env python3
"""
Wikipedia Full Corpus 다운로더 - SETR 논문 실험용
DPR Wikipedia corpus (21M passages) 다운로드
"""

import os
import sys
import urllib.request
from pathlib import Path

def download_file(url, filepath, chunk_size=8192):
    """파일 다운로드 with 진행률"""

    def format_bytes(bytes):
        for unit in ['B', 'KB', 'MB', 'GB']:
            if bytes < 1024.0:
                return f"{bytes:.1f}{unit}"
            bytes /= 1024.0
        return f"{bytes:.1f}TB"

    print(f"📥 다운로드 시작: {url}")
    print(f"💾 저장 위치: {filepath}")

    try:
        # User-Agent 헤더 추가 (일부 서버에서 필요)
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        req = urllib.request.Request(url, headers=headers)

        with urllib.request.urlopen(req) as response:
            total_size = int(response.headers.get('Content-Length', 0))

            if total_size > 0:
                print(f"📊 파일 크기: {format_bytes(total_size)}")
            else:
                print("📊 파일 크기: 알 수 없음")

            downloaded = 0
            with open(filepath, 'wb') as f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break

                    f.write(chunk)
                    downloaded += len(chunk)

                    # 진행률 표시
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\r진행률: {percent:.1f}% ({format_bytes(downloaded)} / {format_bytes(total_size)})", end='')
                    else:
                        print(f"\r다운로드 중: {format_bytes(downloaded)}", end='')

            print("\n✅ 다운로드 완료!")
            return True

    except urllib.error.HTTPError as e:
        print(f"\n❌ HTTP 에러: {e.code} - {e.reason}")
        return False
    except Exception as e:
        print(f"\n❌ 다운로드 실패: {e}")
        return False

def main():
    print("="*60)
    print("   Wikipedia Full Corpus 다운로더 (SETR 실험용)")
    print("="*60)
    print()
    print("📚 이 스크립트는 DPR Wikipedia corpus를 다운로드합니다.")
    print("   - 21M passages (100 words per passage)")
    print("   - 압축 크기: ~13GB")
    print("   - 압축 해제 후: ~30GB")
    print()

    # 저장 디렉토리 생성
    corpus_dir = Path("corpus") / "wikipedia"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    # DPR Wikipedia 다운로드 URL
    url = "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz"
    filename = "psgs_w100.tsv.gz"
    filepath = corpus_dir / filename

    # 이미 존재하는지 확인
    if filepath.exists():
        file_size = filepath.stat().st_size / (1024**3)  # GB 단위
        print(f"✅ 파일이 이미 존재합니다: {filepath}")
        print(f"   현재 크기: {file_size:.1f}GB")
        print("\n다시 다운로드하시겠습니까? (y/n): ", end='')

        try:
            response = input().strip().lower()
            if response != 'y':
                print("\n💡 팁: 압축 해제하려면:")
                print(f"   gunzip {filepath}")
                print("   또는")
                print(f"   python3 extract_wikipedia_corpus.py")
                return
        except EOFError:
            print("\n자동으로 기존 파일을 사용합니다.")
            return

    print("\n⚠️  주의사항:")
    print("   1. 13GB 다운로드가 필요합니다")
    print("   2. 안정적인 인터넷 연결이 필요합니다")
    print("   3. 충분한 디스크 공간을 확보하세요")
    print("\n계속하시겠습니까? (y/n): ", end='')

    try:
        response = input().strip().lower()
        if response != 'y':
            print("다운로드를 취소합니다.")
            return
    except EOFError:
        print("\n자동 다운로드 모드로 진행합니다.")

    print(f"\n📥 Wikipedia corpus 다운로드를 시작합니다...")
    print("⏱️  시간이 오래 걸릴 수 있습니다...\n")

    # 다운로드 실행
    success = download_file(url, str(filepath))

    if success:
        file_size = filepath.stat().st_size / (1024**3)  # GB 단위
        print(f"\n✅ 다운로드 완료!")
        print(f"📁 파일 위치: {filepath}")
        print(f"📊 파일 크기: {file_size:.1f}GB")
        print("\n📝 다음 단계:")
        print("1. 압축 해제:")
        print(f"   gunzip {filepath}")
        print("2. 데이터 전처리:")
        print("   python3 preprocess_wikipedia.py")
        print("3. SETR 실험 시작:")
        print("   python3 setup_setr_experiment.py")
    else:
        print("\n💡 다운로드 실패 시 대안:")
        print("\n1. wget 사용 (Linux/WSL):")
        print(f"   wget -c {url} -P {corpus_dir}")
        print("\n2. curl 사용:")
        print(f"   curl -L -C - -o {filepath} {url}")
        print("\n3. 브라우저에서 직접 다운로드:")
        print(f"   {url}")
        print(f"   저장 위치: {corpus_dir}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ 다운로드가 취소되었습니다.")
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")