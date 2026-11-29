import os
from pathlib import Path
import random
import re

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocess.align_silhouettes import align_sequence_from_dir


def parse_frame_number_from_name(path: str | Path) -> int:
    """Parse integer frame index from filenames such as 'c001_000225_True.jpg'."""
    name = Path(path).name
    m = re.search(r"_(\d+)(?:_[^/\\]*)?\.[^.]+$", name)
    if m:
        return int(m.group(1))
    digits = re.findall(r"\d+", Path(path).stem)
    if not digits:
        raise ValueError(f"Could not parse frame number from filename: {name}")
    return int(digits[-1])


def sample_temporal_indices(num_frames: int, seq_len: int, is_train: bool = False) -> np.ndarray:
    """
    Safe ordered temporal sampling for any clip length (including clips shorter than seq_len).
    Avoids replace=False crashes on short gait cycles (12-30 frames).
    """
    if num_frames <= 0:
        raise ValueError(f"Sequence has {num_frames} frames.")
    if num_frames == seq_len:
        return np.arange(num_frames, dtype=int)
    if is_train and num_frames > seq_len:
        edges = np.linspace(0, num_frames, seq_len + 1, dtype=int)
        indices = []
        for i in range(seq_len):
            lo, hi = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
            indices.append(np.random.randint(lo, hi))
        return np.asarray(indices, dtype=int)
    return np.linspace(0, num_frames - 1, seq_len).round().astype(int)


def sample_contiguous_window_indices(
    num_frames: int,
    seq_len: int,
    is_train: bool = False,
    max_eval_frames: int = 180,
) -> np.ndarray:
    """
    Sample a strictly contiguous window of length `seq_len` when training on longer runs,
    or return the full run (bounded by `max_eval_frames`) when `seq_len <= 0`.
    """
    if num_frames <= 0:
        raise ValueError(f"Sequence has {num_frames} frames.")
    if seq_len <= 0:
        if num_frames <= max_eval_frames:
            return np.arange(num_frames, dtype=int)
        return np.linspace(0, num_frames - 1, max_eval_frames).round().astype(int)
    if is_train and num_frames > seq_len:
        start = random.randint(0, num_frames - seq_len)
        return np.arange(start, start + seq_len, dtype=int)
    return sample_temporal_indices(num_frames, seq_len, is_train=False)


def augment_silhouette_sequence(
    seq: np.ndarray,
    do_flip: bool | None = None,
    flip_prob: float = 0.5,
    affine_prob: float = 0.5,
    max_shift_px: float = 3.0,
    erase_prob: float = 0.3,
) -> np.ndarray:
    """
    Clip-consistent spatial augmentations on silhouette sequence (T, H, W) uint8.
    If do_flip is explicitly provided, uses that exact decision (for RGB-silhouette sync).
    """
    out = seq.copy()
    _, h, w = out.shape

    if do_flip is None:
        do_flip = random.random() < flip_prob
    if do_flip:
        out = out[:, :, ::-1].copy()

    if random.random() < affine_prob:
        dx = random.uniform(-max_shift_px, max_shift_px)
        dy = random.uniform(-max_shift_px, max_shift_px)
        scale = random.uniform(0.95, 1.05)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
        mat[0, 2] += dx
        mat[1, 2] += dy
        for t in range(out.shape[0]):
            out[t] = cv2.warpAffine(
                out[t],
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

    if random.random() < erase_prob:
        # Occlude a consistent rectangular patch across the sequence to simulate static obstacle
        eh = random.randint(max(4, h // 10), max(5, h // 4))
        ew = random.randint(max(4, w // 8), max(5, w // 3))
        y0 = random.randint(0, max(0, h - eh))
        x0 = random.randint(0, max(0, w - ew))
        out[:, y0 : y0 + eh, x0 : x0 + ew] = 0

    return out


def normalize_sgreid_dataframe(df: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    df = df.copy()
    rename_dict = {}
    if "person_global_id" in df.columns and "person_id" not in df.columns:
        rename_dict["person_global_id"] = "person_id"
    if "rgb_dir" in df.columns and "frames_dir" not in df.columns:
        rename_dict["rgb_dir"] = "frames_dir"
    if "scene_id" in df.columns and "scene" not in df.columns:
        rename_dict["scene_id"] = "scene"
    if rename_dict:
        df = df.rename(columns=rename_dict)

    if split is not None:
        if "split" in df.columns:
            df = df[df["split"] == split].reset_index(drop=True)
        else:
            print(f"Warning: 'split' column not found. Using all {len(df)} rows.")

    for col in ("frames_dir", "silhouette_dir"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace("\\", "/", regex=False)

    return df


def _majority_label(rows: list[pd.Series], col: str, default: str = "unknown") -> str:
    weights: dict[str, int] = {}
    for r in rows:
        val = str(r.get(col, default))
        w = int(r.get("num_frames", 1) or 1)
        weights[val] = weights.get(val, 0) + w
    if not weights:
        return default
    return max(weights.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _make_run_record(rows: list[pd.Series], run_idx: int) -> dict:
    first = rows[0]
    last = rows[-1]
    pid = int(first["person_id"])
    scene = str(first.get("scene", ""))
    cam_id = str(first.get("cam_id", ""))
    trk_idx = int(first.get("tracklet_index", 0))
    total_frames = int(sum(int(r["num_frames"]) for r in rows))

    unrel_frames = sum(
        int(r["num_frames"])
        for r in rows
        if str(r.get("sil_quality_label", "unknown")) == "no_confiable"
    )
    if total_frames > 0 and (unrel_frames / float(total_frames)) >= 0.5:
        sil_q = "no_confiable"
    elif any("sil_quality_label" in r for r in rows):
        sil_q = _majority_label(rows, "sil_quality_label", "confiable")
    else:
        sil_q = "unknown"

    rgb_dirs = [str(r["frames_dir"]).replace("\\", "/") for r in rows] if "frames_dir" in first else []
    sil_dirs = [str(r["silhouette_dir"]).replace("\\", "/") for r in rows]
    seq_ids = [str(r["sequence_id"]) for r in rows]

    return {
        "sequence_id": f"{scene}_{cam_id}_ID{pid:04d}_t{trk_idx}_run{run_idx:03d}",
        "tracklet_key": f"{pid}_{scene}_{cam_id}_t{trk_idx}",
        "person_id": pid,
        "scene": scene,
        "cam_id": cam_id,
        "tracklet_index": trk_idx,
        "run_index": int(run_idx),
        "frame_start": int(first["frame_start"]),
        "frame_end": int(last["frame_end"]),
        "num_frames": total_frames,
        "num_segments": len(rows),
        "constituent_sequence_ids": seq_ids,
        "constituent_frames_dirs": rgb_dirs,
        "constituent_silhouette_dirs": sil_dirs,
        "frames_dir": rgb_dirs[0] if rgb_dirs else "",
        "silhouette_dir": sil_dirs[0],
        "illum_label": _majority_label(rows, "illum_label", "unknown"),
        "occlusion_label": _majority_label(rows, "occlusion_label", "unknown"),
        "sil_quality_label": sil_q,
    }


def build_contiguous_runs_dataframe(df: pd.DataFrame, max_frame_gap: int = 1) -> pd.DataFrame:
    """
    Concatenate consecutive gait sub-segments sharing (person_id, scene, cam_id, tracklet_index)
    ONLY when frame numbering is strictly consecutive (next frame_start - prev frame_end <= max_frame_gap).
    Never merges across temporal gaps.
    """
    if df.empty:
        return df.copy()
    required = {"sequence_id", "person_id", "scene", "cam_id", "tracklet_index", "frame_start", "frame_end", "num_frames", "silhouette_dir"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cannot build contiguous runs; missing CSV columns: {sorted(missing)}")

    work = df.copy()
    sort_cols = ["frame_start", "cycle_index"] if "cycle_index" in work.columns else ["frame_start", "sequence_id"]
    records = []
    group_cols = ["person_id", "scene", "cam_id", "tracklet_index"]
    for _, grp in work.groupby(group_cols, sort=True):
        grp_s = grp.sort_values(sort_cols).reset_index(drop=True)
        run_idx = 1
        cur_rows: list[pd.Series] = []
        prev_end: int | None = None
        for _, r in grp_s.iterrows():
            f_start = int(r["frame_start"])
            f_end = int(r["frame_end"])
            if prev_end is not None:
                gap = f_start - prev_end
                if gap < 1 or gap > int(max_frame_gap):
                    records.append(_make_run_record(cur_rows, run_idx))
                    run_idx += 1
                    cur_rows = []
            cur_rows.append(r)
            prev_end = f_end
        if cur_rows:
            records.append(_make_run_record(cur_rows, run_idx))

    return pd.DataFrame(records)


def load_aligned_silhouette_sequence(
    sequence_id: str,
    silhouette_rel_dir: str,
    data_root: str | Path,
    sil_cache_dir: str | Path | None = None,
    out_h: int = 64,
    out_w: int = 44,
) -> np.ndarray:
    if sil_cache_dir is not None:
        cache_path = Path(sil_cache_dir) / f"{sequence_id}.npy"
        if cache_path.is_file():
            return np.load(cache_path)

    rel_norm = str(silhouette_rel_dir).replace("\\", "/")
    seq_dir = Path(data_root) / rel_norm
    arr, _ = align_sequence_from_dir(seq_dir, out_h=out_h, out_w=out_w)
    return arr


class SGREIDGaitDataset(Dataset):
    """
    SGREID silhouette sequence dataset for GaitGL training & open-set evaluation.
    Supports both individual 'cycle' rows and concatenated 'contiguous_run' sequences.
    """

    def __init__(
        self,
        index_csv: str,
        data_root: str,
        sil_cache_dir: str | None = None,
        split: str | None = "train",
        sequence_len: int = 16,
        is_train: bool = True,
        exclude_unreliable: bool = False,
        return_metadata: bool = False,
        out_h: int = 64,
        out_w: int = 44,
        grouping_mode: str = "cycle",
        max_frame_gap: int = 1,
        eval_full_run: bool = False,
        max_eval_frames: int = 180,
    ):
        df = pd.read_csv(index_csv)
        df = normalize_sgreid_dataframe(df, split=split)

        if exclude_unreliable and "sil_quality_label" in df.columns:
            before = len(df)
            df = df[df["sil_quality_label"] != "no_confiable"].reset_index(drop=True)
            print(
                f"[SGREIDGaitDataset split={split}] Excluded {before - len(df)} 'no_confiable' "
                f"segments -> remaining={len(df)}"
            )

        self.grouping_mode = str(grouping_mode)
        if self.grouping_mode not in ("cycle", "contiguous_run"):
            raise ValueError(f"Unsupported grouping_mode: {self.grouping_mode}")
        if self.grouping_mode == "contiguous_run":
            raw_n = len(df)
            df = build_contiguous_runs_dataframe(df, max_frame_gap=max_frame_gap)
            print(
                f"[SGREIDGaitDataset split={split}] Grouped {raw_n} segments -> "
                f"{len(df)} contiguous runs (max_frame_gap={max_frame_gap})"
            )

        self.df = df
        self.data_root = Path(data_root)
        self.sil_cache_dir = Path(sil_cache_dir) if sil_cache_dir else None
        self.sequence_len = int(sequence_len)
        self.is_train = bool(is_train)
        self.return_metadata = bool(return_metadata)
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.eval_full_run = bool(eval_full_run)
        self.max_eval_frames = int(max_eval_frames)

        self.pids_per_item = [int(p) for p in self.df["person_id"].tolist()]
        self.pids = sorted(set(self.pids_per_item))
        self.pid2label = {pid: i for i, pid in enumerate(self.pids)}
        self.num_classes = len(self.pids)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq_id = str(row["sequence_id"])
        pid = int(row["person_id"])
        label = self.pid2label[pid]

        if self.grouping_mode == "contiguous_run":
            sil_parts = [
                load_aligned_silhouette_sequence(
                    sequence_id=sub_sid,
                    silhouette_rel_dir=sub_dir,
                    data_root=self.data_root,
                    sil_cache_dir=self.sil_cache_dir,
                    out_h=self.out_h,
                    out_w=self.out_w,
                )
                for sub_sid, sub_dir in zip(row["constituent_sequence_ids"], row["constituent_silhouette_dirs"])
            ]
            sil_seq = np.concatenate(sil_parts, axis=0)
            target_len = 0 if (not self.is_train and self.eval_full_run) else self.sequence_len
            indices = sample_contiguous_window_indices(
                sil_seq.shape[0],
                target_len,
                is_train=self.is_train,
                max_eval_frames=self.max_eval_frames,
            )
            tracklet_key = str(row["tracklet_key"])
        else:
            sil_seq = load_aligned_silhouette_sequence(
                sequence_id=seq_id,
                silhouette_rel_dir=str(row["silhouette_dir"]),
                data_root=self.data_root,
                sil_cache_dir=self.sil_cache_dir,
                out_h=self.out_h,
                out_w=self.out_w,
            )
            indices = sample_temporal_indices(sil_seq.shape[0], self.sequence_len, is_train=self.is_train)
            trk_idx = row.get("tracklet_index", "")
            tracklet_key = (
                f"{pid}_{row.get('scene', '')}_{row.get('cam_id', '')}_t{int(trk_idx)}"
                if trk_idx != "" and not pd.isna(trk_idx)
                else ""
            )

        clip = sil_seq[indices]

        if self.is_train:
            clip = augment_silhouette_sequence(clip)

        tensor = torch.from_numpy(clip.astype(np.float32) / 255.0)

        if self.return_metadata:
            metadata = {
                "sequence_id": seq_id,
                "tracklet_key": tracklet_key,
                "person_id": pid,
                "cam_id": str(row.get("cam_id", "")),
                "scene": str(row.get("scene", "")),
                "illum_label": str(row.get("illum_label", "unknown")),
                "occlusion_label": str(row.get("occlusion_label", "unknown")),
                "sil_quality_label": str(row.get("sil_quality_label", "unknown")),
            }
            return tensor, label, metadata

        return tensor, label
