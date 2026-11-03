
"""
Milestone 2.4 — So sánh đặc trưng giữa các hoạt động.
 
Đầu vào : configs/m2_4_segments.csv (mỗi dòng = một đoạn thời gian của một clip + tên hoạt động)
          và các file <clip>_features.csv của M2.3.
Đầu ra  : runs/m2_4/segments_summary.csv, segments_summary.meta.json và một biểu đồ so sánh.
 
Mỗi đoạn được tóm tắt thành vài con số (đỉnh tốc độ hạ hông, năng lượng chuyển động điển hình...).
Sau đó xếp các đoạn theo hoạt động để xem đặc trưng nào tách được hoạt động nào.
 
Script chỉ đọc CSV, không chạy model. Thêm clip mới = thêm dòng vào file segments rồi chạy lại.
 
Cách chạy (từ thư mục research, đã kích hoạt .venv):
    python scripts/m2_4_compare.py
"""
 
  
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
 
import matplotlib.pyplot as plt
import pandas as pd
 
 # Tên cột tóm tắt -> (đặc trưng của M2.3, cách tóm tắt trong một đoạn)
SUMMARIES: dict[str, tuple[str, str]] = {
    "hip_drop_peak": ("hip_drop_speed_norm", "max"),         # cú hạ nhanh nhất trong đoạn
    "motion_median": ("motion_energy", "median"),            # mức cử động điển hình
    "torso_angle_median": ("torso_angle_deg", "median"),
    "torso_angle_max": ("torso_angle_deg", "max"),
    "box_aspect_median": ("box_aspect", "median"),
    "box_aspect_max": ("box_aspect", "max"),
    "body_scale_median": ("body_scale_px", "median"),        # để kiểm tra thước đo cơ thể có ổn định không
}
# Bốn cột được vẽ, mỗi cột một ô.
PLOT_COLUMNS: dict[str, str] = {
    "hip_drop_peak": "Đỉnh tốc độ hạ hông (thân/giây)",
    "motion_median": "Năng lượng chuyển động, trung vị (thân/giây)",
    "torso_angle_median": "Góc thân, trung vị (độ)",
    "box_aspect_median": "Khung bao rộng / cao, trung vị",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M2.4: so sánh đặc trưng giữa các hoạt động")
    parser.add_argument("--segments", default="configs/m2_4_segments.csv",
                        help="CSV liệt kê các đoạn: clip,start_s,end_s,activity")
    parser.add_argument("--features-dir", default="../data/features", help="Thư mục chứa *_features.csv")
    parser.add_argument("--out-dir", default="runs/m2_4", help="Thư mục lưu bảng tóm tắt và biểu đồ")
    return parser.parse_args()
 
 
def git_commit() -> str:
    """Mã commit hiện tại, để biết kết quả sinh ra từ phiên bản code nào."""
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
 
 
def load_clip(features_dir: Path, clip: str) -> tuple[pd.DataFrame, dict] | None:
    """Đọc đặc trưng và metadata của một clip. Trả về None nếu clip chưa được chạy qua M2.3."""
    csv_path = features_dir / f"{clip}_features.csv"
    meta_path = features_dir / f"{clip}_features.meta.json"
    if not csv_path.exists() or not meta_path.exists():
        return None
    return pd.read_csv(csv_path), json.loads(meta_path.read_text(encoding="utf-8"))
 
def summarize_segment(features: pd.DataFrame, start_s: float, end_s: float) -> dict | None:
    """Tóm tắt các đặc trưng trong khoảng start_s <= thời gian < end_s."""
    part = features[(features["time_s"] >= start_s) & (features["time_s"] < end_s)]
    if part.empty:
        return None
    summary = {"frames": len(part)}
    for column, (feature, how) in SUMMARIES.items():
        # agg("max") tương đương gọi .max(); viết thế này để cách tóm tắt nằm gọn trong bảng SUMMARIES.
        summary[column] = round(float(part[feature].agg(how)), 3)
    return summary

def check_same_config(metas: dict[str, dict]) -> list[str]:
    """So sánh chỉ có nghĩa khi mọi clip được tính với CÙNG tham số. Trả về danh sách cảnh báo."""
    warnings = []
    for key in ("config", "smoothing"):
        # json.dumps biến dict thành chuỗi để so sánh; sort_keys để thứ tự khóa không ảnh hưởng.
        variants = {json.dumps(meta.get(key), sort_keys=True) for meta in metas.values()}
        if len(variants) > 1:
            details = ", ".join(f"{clip}: {meta.get(key)}" for clip, meta in metas.items())
            warnings.append(f"Các clip dùng '{key}' khác nhau -> {details}")
    return warnings
 
def plot_comparison(summary: pd.DataFrame, path: Path) -> None:
    """Mỗi ô một đặc trưng, mỗi hàng một hoạt động, mỗi chấm là MỘT đoạn."""
    activities = list(dict.fromkeys(summary["activity"]))       # giữ thứ tự xuất hiện, bỏ trùng
    row_of = {activity: i for i, activity in enumerate(activities)}
    rows = summary["activity"].map(row_of)
 
    fig, axes = plt.subplots(2, 2, figsize=(12, 1.5 + 0.9 * len(activities)), sharey=True)
    for ax, (column, label) in zip(axes.flat, PLOT_COLUMNS.items()):
        ax.scatter(summary[column], rows, s=80, color="#2a78d6",
                   edgecolor="white", linewidth=1.5, zorder=3)
        low, high = ax.get_xlim()
        ax.set_xlim(min(low, 0), high)      # trục luôn chứa mốc 0, để chênh lệch nhỏ không bị phóng to
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_yticks(range(len(activities)), activities)
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylim(len(activities) - 0.5, -0.5)            # hoạt động đầu tiên nằm trên cùng
    fig.suptitle("M2.4 — Đặc trưng theo hoạt động (mỗi chấm là một đoạn)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
 
 
def main() -> None:
    # Cửa sổ lệnh Windows mặc định không in được tiếng Việt.
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    segments_path = Path(args.segments)
    if not segments_path.exists():
        raise SystemExit(f"Không thấy file: {segments_path}")
    segments = pd.read_csv(segments_path)
 
    features_dir = Path(args.features_dir)
    clips: dict[str, pd.DataFrame] = {}
    metas: dict[str, dict] = {}
    for clip in segments["clip"].unique():
        loaded = load_clip(features_dir, clip)
        if loaded is None:
            print(f"BỎ QUA clip '{clip}': chưa có {clip}_features.csv (chạy M2.1 -> M2.2 -> M2.3 trước).")
            continue
        clips[clip], metas[clip] = loaded
    if not clips:
        raise SystemExit("Không có clip nào dùng được.")
 
    rows = []
    for segment in segments.itertuples():          # itertuples: duyệt từng dòng, đọc cột bằng segment.clip
        if segment.clip not in clips:
            continue
        summary = summarize_segment(clips[segment.clip], segment.start_s, segment.end_s)
        if summary is None:
            print(f"BỎ QUA đoạn {segment.clip} {segment.start_s}-{segment.end_s}s: không có frame nào.")
            continue
        rows.append({"clip": segment.clip, "activity": segment.activity,
                     "start_s": segment.start_s, "end_s": segment.end_s, **summary})
    if not rows:
        raise SystemExit("Không có đoạn nào dùng được.")
    summary_table = pd.DataFrame(rows)
 
    warnings = check_same_config(metas)
 
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "segments_summary.csv"
    out_meta = out_dir / "segments_summary.meta.json"
    out_plot = out_dir / "activities_comparison.png"
    summary_table.to_csv(out_csv, index=False)
    plot_comparison(summary_table, out_plot)
    meta = {
        "segments_file": str(segments_path),
        "clips": {clip: {"config": m.get("config"), "smoothing": m.get("smoothing")}
                  for clip, m in metas.items()},
        "segments_used": len(summary_table),
        "warnings": warnings,
        "git_commit": git_commit(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
 
    # ---- Tổng kết ----
    print("\n=== KẾT QUẢ ===")
    print(f"{len(summary_table)} đoạn từ {len(clips)} clip, {summary_table['activity'].nunique()} hoạt động")
    for warning in warnings:
        print(f"CẢNH BÁO: {warning}")
    header = (f"  {'hoạt động':<20}{'clip':<12}{'giây':>11}{'đỉnh hạ':>9}{'cử động':>9}"
              f"{'góc tv':>8}{'góc max':>9}{'box tv':>8}{'box max':>9}{'thước':>8}")
    print(header)
    for row in summary_table.sort_values("activity").itertuples():
        span = f"{row.start_s:g}-{row.end_s:g}"
        print(f"  {row.activity:<20}{row.clip:<12}{span:>11}{row.hip_drop_peak:>9.2f}"
              f"{row.motion_median:>9.2f}{row.torso_angle_median:>8.1f}{row.torso_angle_max:>9.1f}"
              f"{row.box_aspect_median:>8.2f}{row.box_aspect_max:>9.2f}{row.body_scale_median:>8.0f}")
    print(f"Đã lưu: {out_csv}")
    print(f"Đã lưu: {out_meta}")
    print(f"Đã lưu: {out_plot}")
 
 
if __name__ == "__main__":
    main()