"""
Milestone 2.3 — Tính đặc trưng theo thời gian từ chuỗi keypoint đã làm sạch của M2.2.
 
Đầu vào : <stem>_smooth.csv + <stem>_smooth.meta.json (M2.2) và configs/features.json.
Đầu ra  : <stem>_features.csv, <stem>_features.meta.json và biểu đồ 4 đặc trưng.
 
Bốn đặc trưng (mỗi frame một giá trị):
- hip_drop_speed_norm : tốc độ hạ của tâm hông, đơn vị "chiều dài thân mỗi giây". Dương = đang hạ xuống.
- torso_angle_deg     : góc giữa thân (hông -> vai) và phương thẳng đứng. 0 = đứng thẳng, 90 = nằm ngang.
- box_aspect          : chiều rộng / chiều cao của khung bao (đặc trưng của Method A).
- motion_energy       : tốc độ di chuyển trung bình của các keypoint, đơn vị "chiều dài thân mỗi giây".
 
Cách chạy (từ thư mục research, đã kích hoạt .venv):
    python scripts/m2_3_features.py --csv ../data/keypoints/dung_yen_smooth.csv
    python scripts/m2_3_features.py --csv ../data/keypoints/ngoi_dung_smooth.csv
"""



import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
KEYPOINT_NAMES: list[str] = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
FEATURES: list[str] = ["hip_drop_speed_norm", "torso_angle_deg", "box_aspect", "motion_energy"]
FEATURE_LABELS: dict[str, str] = {
    "hip_drop_speed_norm": "Tốc độ hạ hông (thân/giây, dương = hạ xuống)",
    "torso_angle_deg": "Góc thân so với phương đứng (độ)",
    "box_aspect": "Khung bao: rộng / cao",
    "motion_energy": "Năng lượng chuyển động (thân/giây)",
}
 
 
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M2.3: tính đặc trưng từ keypoint đã làm sạch")
    parser.add_argument("--csv", required=True, help="CSV *_smooth.csv từ M2.2")
    parser.add_argument("--config", default="configs/features.json", help="File tham số đặc trưng")
    # Đặc trưng vẫn là dữ liệu về người tham gia nên lưu trong data/ (không commit).
    parser.add_argument("--out-dir", default="../data/features", help="Thư mục lưu CSV và metadata")
    parser.add_argument("--plot-dir", default="runs/m2_3", help="Thư mục lưu biểu đồ")
    parser.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè file đầu ra đã có")
    return parser.parse_args()
 
def git_commit() -> str:
    """Mã commit hiện tại, để biết kết quả sinh ra từ phiên bản code nào."""
    try:
        # subprocess.run ≈ child_process.execSync trong Node: chạy một lệnh và lấy output.
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
 
def midpoint(df: pd.DataFrame, left: str, right: str, axis: str) -> pd.Series:
    """Điểm giữa của hai keypoint trái/phải theo một trục (x hoặc y)."""
    return (df[f"{left}_{axis}"] + df[f"{right}_{axis}"]) / 2
 

def torso_geometry(df: pd.DataFrame) -> pd.DataFrame:
    """Vị trí tâm vai, tâm hông và chiều dài thân (pixel) ở mỗi frame."""
    geometry = pd.DataFrame(index=df.index)
    geometry["shoulder_x"] = midpoint(df, "left_shoulder", "right_shoulder", "x")
    geometry["shoulder_y"] = midpoint(df, "left_shoulder", "right_shoulder", "y")
    geometry["hip_x"] = midpoint(df, "left_hip", "right_hip", "x")
    geometry["hip_y"] = midpoint(df, "left_hip", "right_hip", "y")
    # np.hypot(a, b) = căn bậc hai của a^2 + b^2
    geometry["torso_len_px"] = np.hypot(
        geometry["shoulder_x"] - geometry["hip_x"],
        geometry["shoulder_y"] - geometry["hip_y"],
    )
    return geometry

def body_scale(torso_len: pd.Series, window: int, quantile: float) -> pd.Series:
    """Thước đo cơ thể (pixel) để chuẩn hóa: chiều dài thân "khi nhìn rõ nhất" trong vài giây gần đây.
 
    Không dùng chiều dài thân tức thời: khi người gập về phía camera, thân trên ảnh ngắn lại
    và tốc độ chuẩn hóa sẽ bị thổi phồng. Lấy phân vị cao trong một cửa sổ dài thì ổn định hơn.
    Chỉ nhìn về quá khứ, nên edge chạy trực tiếp cũng tính được.
    """
    return torso_len.rolling(window, min_periods=1).quantile(quantile)
 

def hip_drop_speed(hip_y: pd.Series, scale: pd.Series, step: int, fps: float) -> pd.Series:
    """Tốc độ hạ hông chuẩn hóa. y của ảnh hướng xuống, nên y tăng = người hạ xuống = giá trị dương."""
    pixels_per_second = (hip_y - hip_y.shift(step)) * fps / step   # shift(step): giá trị của `step` frame trước
    return pixels_per_second / scale
 
def torso_angle(geometry: pd.DataFrame) -> pd.Series:
    """Góc giữa vector hông -> vai và phương thẳng đứng (độ). 0 = thẳng đứng, 90 = nằm ngang."""
    sideways = (geometry["shoulder_x"] - geometry["hip_x"]).abs()
    upward = geometry["hip_y"] - geometry["shoulder_y"]      # dương khi vai ở phía trên hông
    return np.degrees(np.arctan2(sideways, upward))

def box_aspect(df: pd.DataFrame) -> pd.Series:
    """Tỷ lệ rộng / cao của khung bao. Người đứng: nhỏ hơn 1. Người nằm ngang: lớn hơn 1."""
    width = df["box_x2"] - df["box_x1"]
    height = df["box_y2"] - df["box_y1"]
    return width / height

def motion_energy(df: pd.DataFrame, scale: pd.Series, step: int, fps: float, min_keypoints: int) -> tuple[pd.Series, pd.Series]:
    """Tốc độ di chuyển trung bình của các keypoint đang có dữ liệu, chia cho thước đo cơ thể.
 
    Trả về (năng lượng, số keypoint đã dùng). Frame có ít hơn min_keypoints điểm thì để NaN.
    """


    speeds = pd.DataFrame(index= df.index)
    for name in KEYPOINT_NAMES:
        dx = df[f"{name}_x"] - df[f"{name}_x"].shift(step)
        dy = df[f"{name}_y"] - df[f"{name}_y"].shift(step)
        speeds[name] = np.hypot(dx, dy) * fps / step

    used = speeds.notna().sum(axis=1)
    energy = speeds.mean(axis=1) / scale
    return energy.where(used >= min_keypoints), used


def describe(series: pd.Series) -> dict:
    """Tóm tắt một cột: phần trăm thiếu, min, trung vị, P95, max."""
    missing_pct = round(float(series.isna().mean() * 100), 1)
    values = series.dropna()
    if values.empty:
        return {"missing_pct": missing_pct}
    return {
        "missing_pct": missing_pct,
        "min": round(float(values.min()), 3),
        "median": round(float(values.median()), 3),
        "p95": round(float(values.quantile(0.95)), 3),
        "max": round(float(values.max()), 3),
    }


def plot_features(features: pd.DataFrame, title: str, path: Path) -> None:
    """Bốn ô xếp dọc chung trục thời gian, mỗi ô một đặc trưng với trục y riêng."""
    fig, axes = plt.subplots(len(FEATURES), 1, figsize=(11, 9), sharex=True)
    for ax, name in zip(axes, FEATURES):        # zip: ghép từng ô với từng đặc trưng theo thứ tự
        ax.plot(features["time_s"], features[name], color="#2a78d6", linewidth=1.6)
        if name == "hip_drop_speed_norm":
            ax.axhline(0, color="#52514e", linewidth=0.8)        # mốc 0: không lên không xuống
        ax.set_title(FEATURE_LABELS[name], loc="left", fontsize=10)
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("Thời gian (giây)")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
 
 
def main() -> None:
    # Cửa sổ lệnh Windows mặc định không in được tiếng Việt.
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
 
    csv_path = Path(args.csv)
    source_meta_path = csv_path.with_suffix(".meta.json")
    config_path = Path(args.config)
    for path in (csv_path, source_meta_path, config_path):
        if not path.exists():
            raise SystemExit(f"Không thấy file: {path}")
 
    stem = csv_path.stem.removesuffix("_smooth")              # "ngoi_dung_smooth" -> "ngoi_dung"
    out_csv = Path(args.out_dir) / f"{stem}_features.csv"
    out_meta = Path(args.out_dir) / f"{stem}_features.meta.json"
    out_plot = Path(args.plot_dir) / f"{stem}_features.png"
    existing = [str(p) for p in (out_csv, out_meta, out_plot) if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Đã tồn tại: {existing}. Thêm --overwrite nếu chắc chắn muốn ghi đè.")
 
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_meta = json.loads(source_meta_path.read_text(encoding="utf-8"))
    fps = source_meta["fps"]
    step = max(1, round(config["speed_window_s"] * fps))             # đổi giây -> số frame
    scale_window = max(1, round(config["scale_window_s"] * fps))
 
    df = pd.read_csv(csv_path)
    geometry = torso_geometry(df)
    scale = body_scale(geometry["torso_len_px"], scale_window, config["scale_quantile"])
    energy, keypoints_used = motion_energy(df, scale, step, fps, config["min_keypoints_for_motion"])
 
    features = pd.DataFrame({
        "frame": df["frame"],
        "time_s": df["time_s"],
        "track_id": df["track_id"],
        "hip_y_px": geometry["hip_y"],
        "torso_len_px": geometry["torso_len_px"],
        "body_scale_px": scale,
        "hip_drop_speed_norm": hip_drop_speed(geometry["hip_y"], scale, step, fps),
        "torso_angle_deg": torso_angle(geometry),
        "box_aspect": box_aspect(df),
        "motion_energy": energy,
        "motion_kp_count": keypoints_used,
    })
 
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(out_csv, index=False, float_format="%.4f")
    plot_features(features, f"M2.3 — {stem}: đặc trưng theo thời gian", out_plot)
 
    stats = {name: describe(features[name]) for name in FEATURES}
    scale_stats = describe(features["body_scale_px"])
    meta = {
        "source_csv": str(csv_path),
        "config_file": str(config_path),
        "config": config,                       # lưu luôn nội dung config cùng với kết quả
        "smoothing": {key: source_meta.get(key) for key in ("method", "window_s", "max_gap_s")},
        "fps": fps,
        "speed_step_frames": step,
        "scale_window_frames": scale_window,
        "frames": len(features),
        "body_scale_px": scale_stats,
        "features": stats,
        "git_commit": git_commit(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
 
    # ---- Tổng kết ----
    print("\n=== KẾT QUẢ ===")
    print(f"{len(features)} frame, FPS {fps:.1f} -> tốc độ đo qua {step} frame, "
          f"thước đo cơ thể lấy trong {scale_window} frame")
    print(f"Thước đo cơ thể (pixel): trung vị {scale_stats.get('median')}, "
          f"min {scale_stats.get('min')}, max {scale_stats.get('max')}")
    print(f"  {'đặc trưng':<22}{'thiếu %':>9}{'min':>10}{'trung vị':>10}{'P95':>10}{'max':>10}")
    for name, s in stats.items():
        if "median" not in s:
            print(f"  {name:<22}{s['missing_pct']:>9.1f}   (không có giá trị nào)")
            continue
        print(f"  {name:<22}{s['missing_pct']:>9.1f}{s['min']:>10.3f}"
              f"{s['median']:>10.3f}{s['p95']:>10.3f}{s['max']:>10.3f}")
    print(f"Đã lưu: {out_csv}")
    print(f"Đã lưu: {out_meta}")
    print(f"Đã lưu: {out_plot}")
 
 
if __name__ == "__main__":
    main()
 