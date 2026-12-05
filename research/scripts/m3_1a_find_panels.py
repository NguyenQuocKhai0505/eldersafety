"""
Milestone 3.1a (phần 2) — Tìm vị trí ảnh RGB trong video ghép (độ sâu | RGB, viền đen).

Video Camera 0 của UR Fall là 2 ảnh dán cạnh nhau: bên trái ảnh độ sâu (xám),
bên phải ảnh RGB, ở giữa có vài cột pixel đen. Pose model chỉ nên thấy phần RGB,
nên trước khi chạy pipeline M2 ta phải biết chính xác cột nào là RGB.

Ý tưởng (chưa dùng AI, chỉ NumPy):
    1. Lấy mẫu vài frame, đổi sang ảnh xám  -> mảng (cao, rộng), kiểu uint8 (0..255).
    2. Lấy độ sáng LỚN NHẤT của mỗi cột, qua mọi hàng và mọi frame mẫu.
    3. Cột nào sáng nhất vẫn < ngưỡng thì luôn đen -> là viền.
    4. Dải cột đen gần giữa ảnh nhất là vạch ngăn; bên phải nó là RGB.

Cách chạy (từ thư mục research, đã kích hoạt .venv):
    python scripts/m3_1a_find_panels.py --source ../data/public/urfall/raw/videos/falls/fall-01-cam0.mp4
    python scripts/m3_1a_find_panels.py --source ../data/public/urfall/raw/videos      # cả thư mục
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M3.1a: tìm vùng RGB trong video ghép UR Fall")
    parser.add_argument("--source", required=True, help="File .mp4, hoặc thư mục chứa .mp4 (tìm cả thư mục con)")
    parser.add_argument("--step", type=int, default=10, help="Lấy 1 frame mẫu trong mỗi N frame")
    parser.add_argument("--threshold", type=int, default=30,
                        help="Cột có độ sáng lớn nhất < ngưỡng này thì coi là đen (thang 0..255)")
    parser.add_argument("--out-dir", default="../data/public/urfall/inspect",
                        help="Nơi lưu ảnh kiểm tra (chỉ lưu khi --source là 1 file)")
    return parser.parse_args()


def column_max_brightness(video_path: Path, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (độ sáng lớn nhất của từng cột, frame đầu tiên để vẽ kiểm tra)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"không mở được video: {video_path}")

    col_max = None
    first_frame = None
    index = 0
    while True:
        ok, frame = cap.read()                       # frame: mảng (240, 640, 3) uint8, thứ tự màu BGR
        if not ok:
            break
        if index % step == 0:
            if first_frame is None:
                first_frame = frame
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)   # (240, 640): mỗi pixel 1 số 0..255
            frame_col_max = gray.max(axis=0)                 # axis=0: gộp theo hàng -> còn (640,)
            col_max = frame_col_max if col_max is None else np.maximum(col_max, frame_col_max)
        index += 1
    cap.release()

    if col_max is None:
        raise IOError(f"video không có frame nào: {video_path}")
    return col_max, first_frame


def dark_runs(is_dark: np.ndarray) -> list[tuple[int, int]]:
    """Gom các cột đen liền nhau thành dải [đầu, cuối] (tính cả 2 đầu)."""
    runs: list[tuple[int, int]] = []
    start = None
    for x, dark in enumerate(is_dark):
        if dark and start is None:
            start = x                                # bắt đầu một dải đen
        elif not dark and start is not None:
            runs.append((start, x - 1))              # dải đen vừa kết thúc ở cột trước
            start = None
    if start is not None:
        runs.append((start, len(is_dark) - 1))       # dải đen chạm mép phải
    return runs


def find_panels(col_max: np.ndarray, threshold: int) -> dict:
    """Từ độ sáng từng cột, suy ra vạch ngăn và 2 vùng ảnh (x_đầu, x_cuối)."""
    width = len(col_max)
    runs = dark_runs(col_max < threshold)
    if not runs:
        raise ValueError("không thấy cột đen nào, thử tăng --threshold")

    middle = width / 2
    sep = min(runs, key=lambda run: abs((run[0] + run[1]) / 2 - middle))   # dải gần giữa nhất

    return {
        "width": width,
        "separator": sep,
        "depth": (0, sep[0] - 1),
        "rgb": (sep[1] + 1, width - 1),
        "all_dark_runs": runs,
    }


def save_preview(frame: np.ndarray, panels: dict, out_path: Path) -> None:
    """Lưu frame gốc có khung xanh quanh vùng RGB, kèm ảnh đã cắt ở dưới."""
    height = frame.shape[0]
    x0, x1 = panels["rgb"]
    boxed = frame.copy()
    cv2.rectangle(boxed, (x0, 0), (x1, height - 1), (0, 255, 0), 2)

    crop = frame[:, x0:x1 + 1]                        # cắt mảng: mọi hàng, cột x0..x1
    canvas = np.zeros((height * 2, frame.shape[1], 3), dtype=np.uint8)
    canvas[:height] = boxed
    canvas[height:, :crop.shape[1]] = crop

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    source = Path(args.source)
    videos = sorted(source.rglob("*.mp4")) if source.is_dir() else [source]
    if not videos:
        raise SystemExit(f"không có file .mp4 nào trong {source}")

    print(f"{'video':<22} {'vạch đen':>10} {'độ sâu':>10} {'RGB':>10} {'cỡ RGB':>8}")
    rgb_boxes = set()
    for path in videos:
        col_max, first_frame = column_max_brightness(path, args.step)
        panels = find_panels(col_max, args.threshold)
        (s0, s1), (d0, d1), (r0, r1) = panels["separator"], panels["depth"], panels["rgb"]
        size = f"{r1 - r0 + 1}x{first_frame.shape[0]}"
        print(f"{path.stem:<22} {f'{s0}-{s1}':>10} {f'{d0}-{d1}':>10} {f'{r0}-{r1}':>10} {size:>8}")
        rgb_boxes.add((r0, r1))

        if len(videos) == 1:
            if len(panels["all_dark_runs"]) > 1:
                print("Các dải cột đen khác:", panels["all_dark_runs"])
            out_path = Path(args.out_dir) / f"{path.stem}_panels.png"
            save_preview(first_frame, panels, out_path)
            print(f"Ảnh kiểm tra: {out_path}")

    if len(videos) > 1:
        if len(rgb_boxes) == 1:
            r0, r1 = rgb_boxes.pop()
            print(f"\nMọi video ({len(videos)}) cùng vùng RGB: cột {r0}..{r1}  ->  frame[:, {r0}:{r1 + 1}]")
        else:
            print(f"\nCẢNH BÁO: vùng RGB khác nhau giữa các video: {sorted(rgb_boxes)}")


if __name__ == "__main__":
    main()
