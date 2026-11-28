import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.gait3d_dataset import Gait3DPklDataset
from data.gait_dataset import SGREIDGaitDataset, sample_temporal_indices
from data.multimodal_dataset import MultimodalSGREIDDataset
from data.sampler import BalancedPKSampler
from preprocess.align_silhouettes import align_silhouette_frame


class TestPreprocessingAndData(unittest.TestCase):
    def test_align_silhouette_frame_aspect_and_centering(self):
        # Empty mask -> clean zero canvas (64, 44)
        empty = np.zeros((120, 60), dtype=np.uint8)
        out_empty = align_silhouette_frame(empty, 64, 44)
        self.assertEqual(out_empty.shape, (64, 44))
        self.assertEqual(out_empty.dtype, np.uint8)
        self.assertEqual(int(out_empty.max()), 0)

        # Tall off-center silhouette in BGR 3-channel image
        tall = np.zeros((200, 120, 3), dtype=np.uint8)
        tall[20:180, 10:40, :] = 255
        out_tall = align_silhouette_frame(tall, 64, 44)
        self.assertEqual(out_tall.shape, (64, 44))
        self.assertEqual(out_tall.dtype, np.uint8)
        cols = np.arange(44, dtype=np.float64)
        mass = out_tall.astype(np.float64).sum(axis=0)
        x_center = float((cols * mass).sum() / mass.sum())
        self.assertAlmostEqual(x_center, 22.0, delta=1.5)

        # Very wide horizontal silhouette crop -> safe clipping without crash
        wide = np.zeros((40, 200), dtype=np.uint8)
        wide[5:35, 10:190] = 255
        out_wide = align_silhouette_frame(wide, 64, 44)
        self.assertEqual(out_wide.shape, (64, 44))
        self.assertGreater(int((out_wide > 127).sum()), 0)

    def test_sample_temporal_indices_all_lengths(self):
        for n_frames in (1, 2, 5, 12, 15, 16, 25, 30, 120):
            for seq_len in (16, 24):
                for is_train in (False, True):
                    idx = sample_temporal_indices(n_frames, seq_len, is_train=is_train)
                    self.assertEqual(len(idx), seq_len)
                    self.assertTrue(np.all(idx >= 0))
                    self.assertTrue(np.all(idx < n_frames))
                    self.assertTrue(np.all(np.diff(idx) >= 0))

    def test_balanced_pk_sampler_properties(self):
        class DummyDS:
            def __init__(self):
                # PID 0 has 60 seqs (capped by max_instances=12), PID 1 has 2 seqs (< K=4), PID 2-5 have 6 seqs
                pids = [0] * 60 + [1] * 2 + [2] * 6 + [3] * 6 + [4] * 6 + [5] * 6
                self.pids_per_item = pids

        ds = DummyDS()
        sampler = BalancedPKSampler(ds, batch_size=12, num_instances=4, max_instances_per_pid=12)
        indices = list(iter(sampler))
        self.assertEqual(len(indices) % 12, 0)
        self.assertGreater(len(indices), 0)

        # Check every full batch has P=3 distinct PIDs x K=4 instances
        for b_start in range(0, len(indices), 12):
            batch_pids = [ds.pids_per_item[i] for i in indices[b_start : b_start + 12]]
            counts = {p: batch_pids.count(p) for p in set(batch_pids)}
            self.assertEqual(len(counts), 3)
            self.assertTrue(all(c == 4 for c in counts.values()))

    def test_sgreid_gait_dataset_paths_cache_and_unreliable_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            cache_dir = root / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)

            rows = []
            for pid, seq_idx, n_frames, qual in [(10, 1, 13, "confiable"), (10, 2, 14, "no_confiable"), (11, 1, 18, "confiable")]:
                seq_id = f"S01_c001_ID{pid:04d}_cyc{seq_idx:04d}"
                rel_sil = f"silhouette\\ID{pid:04d}\\S01\\c001\\cycle{seq_idx:04d}"
                sil_dir = data_root / rel_sil.replace("\\", "/")
                sil_dir.mkdir(parents=True, exist_ok=True)
                for f in range(n_frames):
                    img = np.zeros((100, 50), dtype=np.uint8)
                    img[10:90, 15:35] = 255
                    cv2.imwrite(str(sil_dir / f"c001_{f:06d}_True.png"), img)
                rows.append(
                    {
                        "sequence_id": seq_id,
                        "person_global_id": pid,
                        "scene_id": "S01",
                        "cam_id": "c001",
                        "rgb_dir": rel_sil.replace("silhouette", "rgb"),
                        "silhouette_dir": rel_sil,
                        "illum_label": "baja",
                        "occlusion_label": "baja",
                        "sil_quality_label": qual,
                        "split": "train",
                    }
                )

            csv_path = root / "fold.csv"
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            ds_all = SGREIDGaitDataset(
                index_csv=str(csv_path),
                data_root=str(data_root),
                sil_cache_dir=None,
                split="train",
                sequence_len=16,
                is_train=False,
                exclude_unreliable=False,
                return_metadata=True,
            )
            self.assertEqual(len(ds_all), 3)

            ds_clean = SGREIDGaitDataset(
                index_csv=str(csv_path),
                data_root=str(data_root),
                sil_cache_dir=None,
                split="train",
                sequence_len=16,
                is_train=False,
                exclude_unreliable=True,
                return_metadata=True,
            )
            self.assertEqual(len(ds_clean), 2)

            # Save aligned array to cache and verify parity between PNG and cache loading
            from preprocess.align_silhouettes import align_sequence_from_dir

            seq_id0 = rows[0]["sequence_id"]
            arr0, _ = align_sequence_from_dir(data_root / rows[0]["silhouette_dir"].replace("\\", "/"))
            np.save(cache_dir / f"{seq_id0}.npy", arr0)

            ds_cached = SGREIDGaitDataset(
                index_csv=str(csv_path),
                data_root=str(data_root),
                sil_cache_dir=str(cache_dir),
                split="train",
                sequence_len=16,
                is_train=False,
                exclude_unreliable=True,
                return_metadata=True,
            )
            t_png, lbl_png, _ = ds_clean[0]
            t_npy, lbl_npy, _ = ds_cached[0]
            self.assertEqual(lbl_png, lbl_npy)
            self.assertEqual(t_png.shape, (16, 64, 44))
            self.assertTrue(np.allclose(t_png.numpy(), t_npy.numpy()))

    def test_multimodal_dataset_shapes_and_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            rgb_dir = data_root / "rgb/ID0001/S01/c001/cycle0001"
            sil_dir = data_root / "silhouette/ID0001/S01/c001/cycle0001"
            rgb_dir.mkdir(parents=True, exist_ok=True)
            sil_dir.mkdir(parents=True, exist_ok=True)

            # Intentionally slightly different counts (14 RGB vs 13 Sil) to verify index mapping
            for i in range(14):
                Image.fromarray(np.full((120, 60, 3), 120, dtype=np.uint8)).save(rgb_dir / f"f_{i:04d}.jpg")
            for i in range(13):
                sil = np.zeros((120, 60), dtype=np.uint8)
                sil[15:105, 18:42] = 255
                cv2.imwrite(str(sil_dir / f"f_{i:04d}.png"), sil)

            csv_path = root / "fold.csv"
            pd.DataFrame(
                [
                    {
                        "sequence_id": "S01_c001_ID0001_cyc0001",
                        "person_id": 1,
                        "scene": "S01",
                        "cam_id": "c001",
                        "frames_dir": "rgb\\ID0001\\S01\\c001\\cycle0001",
                        "silhouette_dir": "silhouette\\ID0001\\S01\\c001\\cycle0001",
                        "illum_label": "media_baja",
                        "occlusion_label": "parcial",
                        "sil_quality_label": "confiable",
                        "split": "test",
                    }
                ]
            ).to_csv(csv_path, index=False)

            ds = MultimodalSGREIDDataset(
                index_csv=str(csv_path),
                data_root=str(data_root),
                split="test",
                sequence_len=16,
                image_size=(256, 128),
                is_train=False,
                return_metadata=True,
            )
            rgb_t, sil_t, lbl, meta = ds[0]
            self.assertEqual(rgb_t.shape, (16, 3, 256, 128))
            self.assertEqual(sil_t.shape, (16, 64, 44))
            self.assertEqual(lbl, 0)
            self.assertEqual(meta["sil_quality_label"], "confiable")

    def test_gait3d_pkl_dataset_open_set_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkl_base = root / "Gait3D-sils-64-44-pkl"
            split_json = root / "Gait3D.json"

            # 2 train IDs, 1 test ID (1 probe + 2 gallery seqs)
            entries = [
                ("0001", "camid0_videoid0", "seq0"),
                ("0001", "camid1_videoid0", "seq1"),
                ("0002", "camid0_videoid1", "seq0"),
                ("0003", "camid2_videoid1", "seq0"),  # PROBE
                ("0003", "camid3_videoid1", "seq0"),  # GALLERY
                ("0003", "camid4_videoid1", "seq1"),  # GALLERY
            ]
            for pid, cvid, seq in entries:
                d = pkl_base / pid / cvid / seq
                d.mkdir(parents=True, exist_ok=True)
                arr = np.full((28, 64, 44), 255, dtype=np.uint8)
                with open(d / f"{seq}.pkl", "wb") as f:
                    pickle.dump(arr, f)

            with open(split_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "TRAIN_SET": ["0001", "0002"],
                        "TEST_SET": ["0003"],
                        "PROBE_SET": ["0003-camid2_videoid1-seq0"],
                    },
                    f,
                )

            ds_tr = Gait3DPklDataset(str(root), str(split_json), subset="train", sequence_len=24, is_train=True)
            ds_pr = Gait3DPklDataset(str(root), str(split_json), subset="probe", sequence_len=24, is_train=False)
            ds_ga = Gait3DPklDataset(str(root), str(split_json), subset="gallery", sequence_len=24, is_train=False)

            self.assertEqual(len(ds_tr), 3)
            self.assertEqual(len(ds_pr), 1)
            self.assertEqual(len(ds_ga), 2)
            self.assertTrue(set(ds_tr.pids).isdisjoint(set(ds_pr.pids) | set(ds_ga.pids)))
            t, lbl = ds_tr[0]
            self.assertEqual(t.shape, (24, 64, 44))
            self.assertIn(lbl, (0, 1))


if __name__ == "__main__":
    unittest.main()
