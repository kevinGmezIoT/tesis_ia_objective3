import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def align_silhouette_frame(img: np.ndarray, out_h: int = 64, out_w: int = 44) -> np.ndarray:
    """
    Align a raw silhouette crop to GaitGL/OpenGait standard (out_h x out_w)
    preserving aspect ratio and centering horizontally on the foreground centroid.
    """
    if img is None or img.size == 0:
        return np.zeros((out_h, out_w), dtype=np.uint8)

    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ys, xs = np.where(img > 127)
    if len(ys) == 0:
        return np.zeros((out_h, out_w), dtype=np.uint8)

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    crop = img[y0 : y1 + 1, x0 : x1 + 1]
    crop_h, crop_w = crop.shape

    scale = out_h / float(crop_h)
    w_new = max(1, int(round(crop_w * scale)))
    interp = cv2.INTER_AREA if out_h < crop_h else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (w_new, out_h), interpolation=interp)

    # Horizontal center of mass weighted by silhouette foreground pixels
    col_mass = resized.astype(np.float64).sum(axis=0)
    total_mass = col_mass.sum()
    if total_mass > 0:
        x_center = float((np.arange(w_new, dtype=np.float64) * col_mass).sum() / total_mass)
    else:
        x_center = (w_new - 1) / 2.0

    # Place centered on target canvas without warping aspect ratio
    canvas = np.zeros((out_h, out_w), dtype=np.uint8)
    dest_x0 = int(round((out_w / 2.0) - x_center))
    dest_x1 = dest_x0 + w_new

    src_x0 = max(0, -dest_x0)
    src_x1 = w_new - max(0, dest_x1 - out_w)
    dst_x0 = max(0, dest_x0)
    dst_x1 = min(out_w, dest_x1)

    if dst_x1 > dst_x0 and src_x1 > src_x0:
        canvas[:, dst_x0:dst_x1] = resized[:, src_x0:src_x1]

    return canvas


def list_silhouette_files(seq_path: Path) -> list[Path]:
    if not seq_path.is_dir():
        return []
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp"}
    files = [p for p in seq_path.iterdir() if p.is_file() and p.suffix.lower() in valid_exts]
    files.sort(key=lambda p: p.name)
    return files


def align_sequence_from_dir(seq_path: Path, out_h: int = 64, out_w: int = 44) -> tuple[np.ndarray, int]:
    files = list_silhouette_files(seq_path)
    if not files:
        raise FileNotFoundError(f"No silhouette frames found in {seq_path}")

    aligned_frames = []
    empty_count = 0
    for fpath in files:
        img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
        aligned = align_silhouette_frame(img, out_h=out_h, out_w=out_w)
        if not np.any(aligned > 127):
            empty_count += 1
        aligned_frames.append(aligned)

    return np.stack(aligned_frames, axis=0).astype(np.uint8), empty_count


def _process_one(args_tuple):
    seq_id, rel_sil_dir, data_root, out_dir, out_h, out_w, force = args_tuple
    out_file = out_dir / f"{seq_id}.npy"
    if out_file.exists() and not force:
        arr = np.load(out_file)
        empty_cnt = int(np.sum((arr > 127).sum(axis=(1, 2)) == 0))
        fg_ratio = float((arr > 127).mean())
        return seq_id, int(arr.shape[0]), empty_cnt, fg_ratio, True

    rel_norm = str(rel_sil_dir).replace("\\", "/")
    seq_path = data_root / rel_norm
    arr, empty_cnt = align_sequence_from_dir(seq_path, out_h=out_h, out_w=out_w)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_file, arr)
    fg_ratio = float((arr > 127).mean())
    return seq_id, int(arr.shape[0]), empty_cnt, fg_ratio, False


def main():
    parser = argparse.ArgumentParser(
        description="Align SGREID raw silhouette crops to GaitGL (64x44) cached .npy sequences."
    )
    parser.add_argument(
        "--index-csv",
        type=str,
        default="processed/splits_5fold/fold_0.csv",
        help="CSV listing all sequences (fold_0.csv already includes all 10,672 segments).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="D:/tesis_dev/result1/dataset/output",
        help="Dataset root containing silhouette/ subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="processed/silhouettes_64x44",
        help="Destination folder for aligned (T, 64, 44) uint8 .npy files.",
    )
    parser.add_argument("--out-h", type=int, default=64)
    parser.add_argument("--out-w", type=int, default=44)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick validation.")
    parser.add_argument("--force", action="store_true", help="Recompute existing .npy cache files.")
    args = parser.parse_args()

    df = pd.read_csv(args.index_csv)
    if "silhouette_dir" not in df.columns:
        raise ValueError(f"'silhouette_dir' column not found in {args.index_csv}")

    df = df.drop_duplicates(subset=["sequence_id"]).reset_index(drop=True)
    if args.limit is not None:
        df = df.iloc[: args.limit].reset_index(drop=True)

    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            str(row["sequence_id"]),
            str(row["silhouette_dir"]),
            data_root,
            out_dir,
            args.out_h,
            args.out_w,
            args.force,
        )
        for _, row in df.iterrows()
    ]

    total_frames = 0
    total_empty = 0
    fg_ratios = []
    skipped_cached = 0
    sequences_with_empty = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(_process_one, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Aligning silhouettes"):
            _, n_frames, n_empty, fg_ratio, was_cached = fut.result()
            total_frames += n_frames
            total_empty += n_empty
            fg_ratios.append(fg_ratio)
            if n_empty > 0:
                sequences_with_empty += 1
            if was_cached:
                skipped_cached += 1

    summary = {
        "index_csv": str(args.index_csv),
        "data_root": str(data_root).replace("\\", "/"),
        "output_dir": str(out_dir).replace("\\", "/"),
        "target_shape": [args.out_h, args.out_w],
        "num_sequences": len(tasks),
        "skipped_cached": skipped_cached,
        "total_frames": int(total_frames),
        "empty_frames": int(total_empty),
        "sequences_with_empty_frames": int(sequences_with_empty),
        "mean_foreground_ratio": float(np.mean(fg_ratios)) if fg_ratios else 0.0,
    }
    summary_path = out_dir / "alignment_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
