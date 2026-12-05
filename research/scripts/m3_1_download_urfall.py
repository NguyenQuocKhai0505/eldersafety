"""
Milestone 3.1 — Tải video Camera 0 và file nhãn chính thức của UR Fall Detection Dataset.

Chỉ tải video .mp4 (nhẹ) và 2 file nhãn. KHÔNG tải ảnh PNG gốc (~4 GB) ở bước này.
File đã có thì bỏ qua, nên chạy lại bao nhiêu lần cũng được.

Cách chạy (từ thư mục research, đã kích hoạt .venv):
    python scripts/m3_1_download_urfall.py                      # toàn bộ: 30 ngã + 40 ADL
    python scripts/m3_1_download_urfall.py --falls 1-5 --adls 1-5
"""

import argparse
import shutil
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://fenix.ur.edu.pl/~mkepski/ds/data"
LABEL_FILES = ["urfall-cam0-falls.csv", "urfall-cam0-adls.csv"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M3.1: tải video cam0 và nhãn UR Fall")
    parser.add_argument("--falls", default="1-30", help="Khoảng số thứ tự chuỗi ngã, vd 1-30")
    parser.add_argument("--adls", default="1-40", help="Khoảng số thứ tự chuỗi sinh hoạt, vd 1-40")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "public" / "urfall" / "raw"),help="Thư mục dữ liệu gốc")
    return parser.parse_args()

def parse_range(text:str) -> range:
    """`1-30 -> range(1,31). Viết "0" để không tải hàng loạt"""
    if text == "0":
        return range(0)
    start, end = (int(part) for part in text.split("-"))
    return range(start, end + 1)


def download(url: str, dest: Path) -> str:
    """Tải một file. Ghi ra file .part trước, đủ dung lượng mới đổi tên, để file dở dang không bị coi là xong."""
    if dest.exists() and dest.stat().st_size > 0:
        return "đã có, bỏ qua"
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research download script)"})
    with urllib.request.urlopen(request, timeout=60) as response, open(temp, "wb") as file:
        expected = int(response.headers.get("Content-Length", 0))
        shutil.copyfileobj(response, file)          # chép dần từng khối, không đọc cả file vào RAM
    size = temp.stat().st_size
    if expected and size != expected:
        temp.unlink()
        raise IOError(f"tải thiếu: {size} / {expected} byte")
    temp.replace(dest)
    return f"{size / 1e6:.1f} MB"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    out_dir = Path(args.out_dir)

    # Danh sách việc cần làm: (url, nơi lưu). Tên file giữ nguyên như trên server.
    jobs: list[tuple[str, Path]] = []
    for i in parse_range(args.falls):
        name = f"fall-{i:02d}-cam0.mp4"             # :02d = số nguyên, đủ 2 chữ số, thêm 0 ở trước
        jobs.append((f"{BASE_URL}/{name}", out_dir / "videos" / "falls" / name))
    for i in parse_range(args.adls):
        name = f"adl-{i:02d}-cam0.mp4"
        jobs.append((f"{BASE_URL}/{name}", out_dir / "videos" / "adls" / name))
    for name in LABEL_FILES:
        jobs.append((f"{BASE_URL}/{name}", out_dir / "labels" / name))

    failed: list[str] = []
    for n, (url, dest) in enumerate(jobs, start=1):
        try:
            status = download(url, dest)
        except Exception as error:                   # lỗi mạng, 404...: ghi lại rồi tải tiếp file khác
            status = f"LỖI: {error}"
            failed.append(dest.name)
        print(f"[{n:3d}/{len(jobs)}] {dest.name:<28} {status}")
        time.sleep(0.3)                              # nghỉ một chút để không dồn dập server của nhóm tác giả

    print(f"\nXong: {len(jobs) - len(failed)}/{len(jobs)} file.")
    if failed:
        print("Tải lỗi (chạy lại script để thử lại):", ", ".join(failed))


if __name__ == "__main__":
    main()