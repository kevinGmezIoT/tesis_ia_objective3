import os
from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocess.align_silhouettes import align_sequence_from_dir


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

        self.df = df
        self.data_root = Path(data_root)
        self.sil_cache_dir = Path(sil_cache_dir) if sil_cache_dir else None
        self.sequence_len = int(sequence_len)
        self.is_train = bool(is_train)
        self.return_metadata = bool(return_metadata)
        self.out_h = int(out_h)
        self.out_w = int(out_w)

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

        sil_seq = load_aligned_silhouette_sequence(
            sequence_id=seq_id,
            silhouette_rel_dir=str(row["silhouette_dir"]),
            data_root=self.data_root,
            sil_cache_dir=self.sil_cache_dir,
            out_h=self.out_h,
            out_w=self.out_w,
        )

        indices = sample_temporal_indices(sil_seq.shape[0], self.sequence_len, is_train=self.is_train)
        clip = sil_seq[indices]

        if self.is_train:
            clip = augment_silhouette_sequence(clip)

        tensor = torch.from_numpy(clip.astype(np.float32) / 255.0)

        if self.return_metadata:
            metadata = {
                "sequence_id": seq_id,
                "person_id": pid,
                "cam_id": str(row.get("cam_id", "")),
                "scene": str(row.get("scene", "")),
                "illum_label": str(row.get("illum_label", "unknown")),
                "occlusion_label": str(row.get("occlusion_label", "unknown")),
                "sil_quality_label": str(row.get("sil_quality_label", "unknown")),
            }
            return tensor, label, metadata

        return tensor, label
