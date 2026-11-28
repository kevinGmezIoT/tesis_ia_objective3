import glob
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from data.gait_dataset import (
    augment_silhouette_sequence,
    load_aligned_silhouette_sequence,
    normalize_sgreid_dataframe,
    sample_temporal_indices,
)


def _map_normalized_indices(num_src: int, num_dst: int, src_indices: np.ndarray) -> np.ndarray:
    if num_src == num_dst:
        return src_indices
    if num_src <= 1 or num_dst <= 1:
        return np.zeros(len(src_indices), dtype=int)
    pos = src_indices.astype(np.float64) / float(num_src - 1)
    mapped = np.round(pos * float(num_dst - 1)).astype(int)
    return np.clip(mapped, 0, num_dst - 1)


class MultimodalSGREIDDataset(Dataset):
    """
    Strictly paired RGB + aligned Silhouette dataset for SGREID multimodal fusion.
    Synchronizes temporal frame indices and horizontal flip between both modalities,
    matching OE2 RGB preprocessing (256x128 BICUBIC + ColorJitter + RandomErasing).
    """

    def __init__(
        self,
        index_csv: str,
        data_root: str,
        sil_cache_dir: str | None = None,
        split: str | None = "train",
        sequence_len: int = 16,
        image_size: tuple[int, int] = (256, 128),
        is_train: bool = True,
        color_jitter: bool = True,
        return_metadata: bool = False,
        out_h: int = 64,
        out_w: int = 44,
    ):
        df = pd.read_csv(index_csv)
        self.df = normalize_sgreid_dataframe(df, split=split)
        self.data_root = Path(data_root)
        self.sil_cache_dir = Path(sil_cache_dir) if sil_cache_dir else None
        self.sequence_len = int(sequence_len)
        self.image_size = tuple(image_size)
        self.is_train = bool(is_train)
        self.color_jitter = bool(color_jitter)
        self.return_metadata = bool(return_metadata)
        self.out_h = int(out_h)
        self.out_w = int(out_w)

        self.pids_per_item = [int(p) for p in self.df["person_id"].tolist()]
        self.pids = sorted(set(self.pids_per_item))
        self.pid2label = {pid: i for i, pid in enumerate(self.pids)}
        self.num_classes = len(self.pids)

        if self.is_train:
            rgb_ops = [
                T.Resize(self.image_size, interpolation=T.InterpolationMode.BICUBIC),
                T.Pad(10),
                T.RandomCrop(self.image_size),
            ]
            if self.color_jitter:
                rgb_ops.append(T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05))
            rgb_ops.extend(
                [
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    T.RandomErasing(p=0.5),
                ]
            )
            self.rgb_transform = T.Compose(rgb_ops)
        else:
            self.rgb_transform = T.Compose(
                [
                    T.Resize(self.image_size, interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq_id = str(row["sequence_id"])
        pid = int(row["person_id"])
        label = self.pid2label[pid]

        rgb_rel = str(row["frames_dir"]).replace("\\", "/")
        rgb_dir = self.data_root / rgb_rel
        frame_paths = sorted(glob.glob(os.path.join(str(rgb_dir), "*.jpg")))
        if not frame_paths:
            raise ValueError(f"No RGB frames found in {rgb_dir}")

        sil_seq = load_aligned_silhouette_sequence(
            sequence_id=seq_id,
            silhouette_rel_dir=str(row["silhouette_dir"]),
            data_root=self.data_root,
            sil_cache_dir=self.sil_cache_dir,
            out_h=self.out_h,
            out_w=self.out_w,
        )

        n_rgb = len(frame_paths)
        n_sil = sil_seq.shape[0]
        rgb_indices = sample_temporal_indices(n_rgb, self.sequence_len, is_train=self.is_train)
        sil_indices = _map_normalized_indices(n_rgb, n_sil, rgb_indices)

        do_flip = (random.random() < 0.5) if self.is_train else False

        rgb_frames = []
        for i in rgb_indices:
            with Image.open(frame_paths[int(i)]) as im:
                img = im.convert("RGB")
            if do_flip:
                img = TF.hflip(img)
            img_t = self.rgb_transform(img)
            rgb_frames.append(img_t)
        rgb_tensor = torch.stack(rgb_frames, dim=0)

        sil_clip = sil_seq[sil_indices]
        if self.is_train:
            sil_clip = augment_silhouette_sequence(sil_clip, do_flip=do_flip, erase_prob=0.3)
        elif do_flip:
            sil_clip = sil_clip[:, :, ::-1].copy()

        sil_tensor = torch.from_numpy(sil_clip.astype(np.float32) / 255.0)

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
            return rgb_tensor, sil_tensor, label, metadata

        return rgb_tensor, sil_tensor, label
