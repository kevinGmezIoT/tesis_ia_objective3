import json
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from data.gait_dataset import augment_silhouette_sequence, sample_temporal_indices


def resolve_gait3d_sils_root(pkl_root: str | Path) -> Path:
    root = Path(pkl_root)
    candidate = root / "Gait3D-sils-64-44-pkl"
    if candidate.is_dir():
        return candidate
    nested = root / "Gait3D-pkls" / "Gait3D-sils-64-44-pkl"
    if nested.is_dir():
        return nested
    return root


class Gait3DPklDataset(Dataset):
    """
    Official open-set loader for Gait3D-sils-64-44-pkl using Gait3D.json partitions
    (TRAIN_SET: 3,000 IDs, TEST_SET: 1,000 IDs split into PROBE_SET vs Gallery).
    """

    def __init__(
        self,
        pkl_root: str,
        split_json: str,
        subset: str = "train",
        sequence_len: int = 24,
        is_train: bool = True,
        return_metadata: bool = False,
    ):
        if subset not in ("train", "probe", "gallery"):
            raise ValueError(f"Unknown Gait3D subset: {subset}")

        self.sils_root = resolve_gait3d_sils_root(pkl_root)
        if not self.sils_root.is_dir():
            raise FileNotFoundError(f"Gait3D pkl directory not found: {self.sils_root}")

        with open(split_json, "r", encoding="utf-8") as f:
            splits = json.load(f)

        train_set = set(str(x).zfill(4) for x in splits["TRAIN_SET"])
        test_set = set(str(x).zfill(4) for x in splits["TEST_SET"])
        probe_set = set(str(x) for x in splits["PROBE_SET"])

        self.subset = subset
        self.sequence_len = int(sequence_len)
        self.is_train = bool(is_train)
        self.return_metadata = bool(return_metadata)

        self.samples: list[dict] = []
        for pkl_path in sorted(self.sils_root.rglob("*.pkl")):
            rel_parts = pkl_path.relative_to(self.sils_root).parts
            if len(rel_parts) < 4:
                continue
            pid_str, cam_video, seq_name = rel_parts[0], rel_parts[1], rel_parts[2]
            key = f"{pid_str}-{cam_video}-{seq_name}"

            keep = False
            if subset == "train" and pid_str in train_set:
                keep = True
            elif subset == "probe" and key in probe_set:
                keep = True
            elif subset == "gallery" and (pid_str in test_set) and (key not in probe_set):
                keep = True

            if keep:
                self.samples.append(
                    {
                        "path": pkl_path,
                        "pid_str": pid_str,
                        "person_id": int(pid_str),
                        "cam_video": cam_video,
                        "seq_name": seq_name,
                        "sequence_id": key,
                    }
                )

        if not self.samples:
            raise RuntimeError(
                f"No Gait3D .pkl sequences found for subset='{subset}' under {self.sils_root}"
            )

        self.pids_per_item = [s["person_id"] for s in self.samples]
        self.pids = sorted(set(self.pids_per_item))
        self.pid2label = {pid: i for i, pid in enumerate(self.pids)}
        self.num_classes = len(self.pids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        with open(item["path"], "rb") as f:
            arr = pickle.load(f)

        arr = np.asarray(arr)
        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]
        if arr.shape[0] == 0:
            raise ValueError(f"Empty silhouette array in {item['path']}")

        indices = sample_temporal_indices(arr.shape[0], self.sequence_len, is_train=self.is_train)
        clip = arr[indices]
        if clip.dtype != np.uint8:
            clip = np.clip(clip, 0, 255).astype(np.uint8)

        if self.is_train:
            clip = augment_silhouette_sequence(clip, erase_prob=0.25)

        tensor = torch.from_numpy(clip.astype(np.float32) / 255.0)
        label = self.pid2label[item["person_id"]]

        if self.return_metadata:
            return tensor, label, {
                "sequence_id": item["sequence_id"],
                "person_id": item["person_id"],
                "cam_video": item["cam_video"],
            }

        return tensor, label
