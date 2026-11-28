import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.visual_adapter import ViTVisualAdapter
from utils.reid_metrics import (
    calculate_inter_intra_ratio,
    calculate_probe_gallery_metrics,
    calculate_reid_metrics,
)


def _write_synthetic_clip(rgb_dir: Path, sil_dir: Path, n_frames: int, pid: int, seed_offset: int = 0):
    rgb_dir.mkdir(parents=True, exist_ok=True)
    sil_dir.mkdir(parents=True, exist_ok=True)
    color = ((pid * 53 + 40) % 200, (pid * 97 + 70) % 200, (pid * 131 + 90) % 200)
    for t in range(n_frames):
        rgb = np.full((96, 48, 3), 20, dtype=np.uint8)
        x_shift = (t + seed_offset) % 6
        rgb[15:80, 12 + x_shift : 30 + x_shift] = color
        Image.fromarray(rgb).save(rgb_dir / f"f_{t:04d}.jpg")

        sil = np.zeros((96, 48), dtype=np.uint8)
        sil[15:80, 12 + x_shift : 30 + x_shift] = 255
        cv2.imwrite(str(sil_dir / f"f_{t:04d}.png"), sil)


class TestMetricsAndEndToEnd(unittest.TestCase):
    def test_reid_metrics_cross_camera_and_probe_gallery(self):
        # 2 PIDs x 2 cameras = 4 sequences clustered cleanly
        feats = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.98, 0.05, 0.0],
                [0.0, 1.0, 0.0],
                [0.05, 0.98, 0.0],
            ],
            dtype=torch.float32,
        )
        pids = [10, 10, 20, 20]
        camids = [1, 2, 1, 2]

        reid = calculate_reid_metrics(feats, pids, camids, feats, pids, camids, ranks=(1, 5), return_per_query=True)
        self.assertAlmostEqual(reid["mAP"], 1.0, places=5)
        self.assertAlmostEqual(reid["rank1"], 1.0, places=5)
        self.assertEqual(reid["num_valid_queries"], 4)

        pg = calculate_probe_gallery_metrics(feats[[0, 2]], [10, 20], feats[[1, 3]], [10, 20], ranks=(1, 5))
        self.assertAlmostEqual(pg["mAP"], 1.0, places=5)
        self.assertAlmostEqual(pg["rank1"], 1.0, places=5)

        riic, inter_d, intra_d = calculate_inter_intra_ratio(feats, torch.tensor([0, 0, 1, 1]))
        self.assertGreater(riic, 5.0)
        self.assertGreater(inter_d, intra_d)

    def test_end_to_end_cli_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "sgreid_data"
            sil_cache = root / "sil_cache"
            gait3d_root = root / "gait3d"
            gait3d_pkls = gait3d_root / "Gait3D-sils-64-44-pkl"
            gait3d_json = gait3d_root / "Gait3D.json"
            amb_csv = root / "ambiguous_pairs.csv"
            oe2_root = root / "oe2_outputs"
            oe3_root = root / "oe3_outputs"
            cfg_dir = root / "configs"
            cfg_dir.mkdir(parents=True, exist_ok=True)

            # 1. Build mini open-set Gait3D (4 train IDs x 2 seqs, 2 test IDs probe/gallery)
            g3d_entries = [
                ("0001", "c0_v0", "seq0"),
                ("0001", "c1_v0", "seq0"),
                ("0002", "c0_v0", "seq0"),
                ("0002", "c1_v0", "seq0"),
                ("0003", "c0_v0", "seq0"),
                ("0003", "c1_v0", "seq0"),
                ("0004", "c0_v0", "seq0"),
                ("0004", "c1_v0", "seq0"),
                ("0005", "c0_v0", "seq0"),  # probe
                ("0005", "c1_v0", "seq0"),  # gallery
                ("0006", "c0_v0", "seq0"),  # probe
                ("0006", "c1_v0", "seq0"),  # gallery
            ]
            for pid, cvid, seq in g3d_entries:
                d = gait3d_pkls / pid / cvid / seq
                d.mkdir(parents=True, exist_ok=True)
                arr = np.zeros((16, 64, 44), dtype=np.uint8)
                arr[:, 8:56, 14:30] = 255
                with open(d / f"{seq}.pkl", "wb") as f:
                    pickle.dump(arr, f)
            with open(gait3d_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "TRAIN_SET": ["0001", "0002", "0003", "0004"],
                        "TEST_SET": ["0005", "0006"],
                        "PROBE_SET": ["0005-c0_v0-seq0", "0006-c0_v0-seq0"],
                    },
                    f,
                )

            # 2. Build mini 2-fold open-set SGREID corpus (PIDs 0..7, 2 cams x 2 cycles = 32 seqs)
            all_rows = []
            for pid in range(8):
                for cam_idx, cam in enumerate(("c001", "c002")):
                    for cyc in (1, 2):
                        seq_id = f"S01_{cam}_ID{pid:04d}_cyc{cyc:04d}"
                        rgb_rel = f"rgb\\ID{pid:04d}\\S01\\{cam}\\cycle{cyc:04d}"
                        sil_rel = f"silhouette\\ID{pid:04d}\\S01\\{cam}\\cycle{cyc:04d}"
                        _write_synthetic_clip(
                            data_root / rgb_rel.replace("\\", "/"),
                            data_root / sil_rel.replace("\\", "/"),
                            n_frames=14,
                            pid=pid,
                            seed_offset=cam_idx + cyc,
                        )
                        all_rows.append(
                            {
                                "sequence_id": seq_id,
                                "person_global_id": pid,
                                "scene_id": "S01",
                                "cam_id": cam,
                                "rgb_dir": rgb_rel,
                                "silhouette_dir": sil_rel,
                                "illum_label": "baja" if cam == "c001" else "alta",
                                "occlusion_label": "baja" if cyc == 1 else "parcial",
                                "sil_quality_label": "no_confiable" if (pid == 0 and cyc == 2) else "confiable",
                            }
                        )

            fold_defs = {
                0: {"train": {0, 1, 2, 3}, "val": {4, 5}, "test": {6, 7}},
                1: {"train": {0, 1, 2, 3}, "val": {6, 7}, "test": {4, 5}},
            }
            splits_dir = root / "splits"
            splits_dir.mkdir(parents=True, exist_ok=True)
            for k, mapping in fold_defs.items():
                f_rows = []
                for r in all_rows:
                    pid = r["person_global_id"]
                    sp = "train" if pid in mapping["train"] else ("val" if pid in mapping["val"] else "test")
                    f_rows.append({**r, "split": sp})
                pd.DataFrame(f_rows).to_csv(splits_dir / f"fold_{k}.csv", index=False)

            pd.DataFrame(
                [
                    {"person_global_id_x": 6, "person_global_id_y": 7},
                    {"person_global_id_x": 4, "person_global_id_y": 5},
                ]
            ).to_csv(amb_csv, index=False)

            # 3. Create synthetic OE2 checkpoints & categorized_eval_vit.json for folds 0 and 1
            oe2_vis = ViTVisualAdapter("vit_small_patch16_224", pretrained=False, embed_dim=512, num_classes=4, img_size=(256, 128))
            for k, mapping in fold_defs.items():
                exp_dir = oe2_root / f"fold_{k}" / "vit_small_sgreid"
                ckpt_dir = exp_dir / "checkpoints"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state_dict": oe2_vis.state_dict()}, ckpt_dir / "best.pth")

                test_pids = sorted(mapping["test"])
                test_rows_k = [r for r in all_rows if r["person_global_id"] in mapping["test"]]
                oe2_eval = {
                    "experiment_name": "vit_small_sgreid",
                    "arch": "vit",
                    "backbone": "vit_small_patch16_224",
                    "split": "test",
                    "embed_dim": 512,
                    "num_params": 21860000,
                    "avg_latency_ms_per_seq": 5.8,
                    "illumination": {
                        "OVERALL": {"mAP": 0.75, "macro_mAP": 0.75, "rank1": 0.80, "rank5": 0.90, "rank10": 1.0, "ratio_inter_intra": 1.5},
                        "baja": {"mAP": 0.78},
                        "alta": {"mAP": 0.72},
                    },
                    "occlusion": {
                        "OVERALL": {"mAP": 0.75},
                        "baja": {"mAP": 0.77},
                        "parcial": {"mAP": 0.73},
                    },
                    "per_pid_ap": {str(p): {"ap": 0.75, "n_queries": 4} for p in test_pids},
                    "ambiguous_pairs": {
                        "subset_both_in_test_vs_full_gallery": {"mAP": 0.65, "rank1": 0.70},
                        "subset_both_in_test_only": {"mAP": 0.65, "rank1": 0.70},
                        "ambiguous_partner_rank1_confusion": {"partner_confusion_rate_over_queries": 0.25, "partner_confusion_share_of_errors": 0.5},
                    },
                }
                with open(exp_dir / "categorized_eval_vit.json", "w", encoding="utf-8") as f:
                    json.dump(oe2_eval, f)
                np.savez(
                    exp_dir / "per_query_ap_vit.npz",
                    sequence_id=np.array([r["sequence_id"] for r in test_rows_k]),
                    person_id=np.array([r["person_global_id"] for r in test_rows_k], dtype=np.int64),
                    ap=np.full(len(test_rows_k), 0.75, dtype=np.float64),
                )

            # 4. Write minimal configs (num_workers=0, P=2, K=2, 1-2 epochs)
            with open(cfg_dir / "g3d.yaml", "w") as f:
                yaml.safe_dump(
                    {
                        "experiment": {"name": "g3d_mini", "output_root": str(root / "g3d_out"), "seed": 42},
                        "data": {"pkl_root": str(gait3d_pkls), "split_json": str(gait3d_json), "sequence_len": 16, "num_workers": 0},
                        "model": {"part_dim": 256, "embed_dim": 512, "use_bn3d": True, "dropout": 0.1},
                        "train": {"epochs": 1, "val_freq": 1, "warmup_epochs": 1, "batch": {"P": 2, "K": 2}, "optimizer": {"lr": 0.001, "weight_decay": 0.0005}},
                        "loss": {"ce": {"label_smoothing": 0.1}, "triplet": {"margin": 0.2}, "part_ce_weight": 0.5, "part_tri_weight": 0.5, "global_tri_weight": 1.0},
                    },
                    f,
                )
            with open(cfg_dir / "gaitgl.yaml", "w") as f:
                yaml.safe_dump(
                    {
                        "experiment": {"name": "gaitgl_mini", "output_root": str(oe3_root), "seed": 42},
                        "data": {"root": str(data_root), "sil_cache_dir": str(sil_cache), "index_csv": str(splits_dir / "fold_0.csv"), "sequence_len": 16, "num_workers": 0, "max_instances_per_pid": 32, "exclude_unreliable_train": True},
                        "model": {"part_dim": 256, "embed_dim": 512, "use_bn3d": True, "dropout": 0.1, "pretrained_ckpt": None},
                        "train": {"epochs": 1, "val_freq": 1, "warmup_epochs": 1, "batch": {"P": 2, "K": 2}, "optimizer": {"lr": 0.001, "weight_decay": 0.0005, "backbone_lr_mult": 0.5}, "progressive_finetune": {"enabled": True, "freeze_epochs": 0, "partial_unfreeze_epochs": 1}},
                        "loss": {"ce": {"label_smoothing": 0.1}, "triplet": {"margin": 0.2}, "part_ce_weight": 0.5, "part_tri_weight": 0.5, "global_tri_weight": 1.0},
                    },
                    f,
                )
            for ftype in ("concat_mlp", "cross_attention"):
                with open(cfg_dir / f"mm_{ftype}.yaml", "w") as f:
                    yaml.safe_dump(
                        {
                            "experiment": {"name": f"mm_{ftype}", "output_root": str(oe3_root), "seed": 42},
                            "data": {"root": str(data_root), "sil_cache_dir": str(sil_cache), "index_csv": str(splits_dir / "fold_0.csv"), "image_size": [256, 128], "sequence_len": 8, "num_workers": 0, "color_jitter": False, "max_instances_per_pid": 32},
                            "model": {"fusion_type": ftype, "vit_backbone": "vit_small_patch16_224", "vit_dropout": 0.1, "gait_part_dim": 256, "gait_use_bn3d": True, "gait_dropout": 0.1, "fusion_dropout": 0.1, "embed_dim": 512},
                            "train": {"epochs": 2, "stage1_fusion_only_epochs": 1, "val_freq": 1, "warmup_epochs": 1, "p_drop_rgb": 0.15, "p_drop_gait": 0.10, "batch": {"P": 2, "K": 2}, "optimizer": {"fusion_lr": 0.0003, "backbone_lr": 0.00001, "weight_decay": 0.05}},
                            "loss": {"ce": {"label_smoothing": 0.1, "weight": 1.0}, "triplet": {"margin": 0.25, "weight": 1.0}, "aux_gait_ce_weight": 0.2},
                        },
                        f,
                    )

            env = os.environ.copy()
            env["PYTHONPATH"] = str(SRC_DIR)
            # Guard against incompatible local GPU arch (e.g., RTX 5060 Ti sm_120 on torch 2.0.1)
            cuda_ok = False
            if torch.cuda.is_available():
                try:
                    major, minor = torch.cuda.get_device_capability(0)
                    if f"sm_{major}{minor}" in torch.cuda.get_arch_list():
                        _ = (torch.zeros(1, device="cuda") + 1).item()
                        cuda_ok = True
                except Exception:
                    cuda_ok = False
            if not cuda_ok:
                env["CUDA_VISIBLE_DEVICES"] = "-1"
                device_flags = ["--device", "cpu"]
            else:
                device_flags = []
            py = sys.executable

            # Execute full pipeline step by step
            subprocess.run(
                [py, str(SRC_DIR / "preprocess/align_silhouettes.py"), "--index-csv", str(splits_dir / "fold_0.csv"), "--data-root", str(data_root), "--output-dir", str(sil_cache), "--workers", "2"],
                env=env,
                check=True,
            )
            self.assertTrue((sil_cache / "alignment_summary.json").is_file())

            subprocess.run([py, str(SRC_DIR / "train_gait3d.py"), "--config", str(cfg_dir / "g3d.yaml"), *device_flags], env=env, check=True)
            g3d_ckpt = root / "g3d_out/g3d_mini/checkpoints/best.pth"
            self.assertTrue(g3d_ckpt.is_file())

            for k in (0, 1):
                fold_csv = splits_dir / f"fold_{k}.csv"
                fold_out = oe3_root / f"fold_{k}"
                # GaitGL scratch & FT
                subprocess.run([py, str(SRC_DIR / "train_gaitgl.py"), "--config", str(cfg_dir / "gaitgl.yaml"), "--index-csv", str(fold_csv), "--output-root", str(fold_out), "--exp-name", "gaitgl_scratch", *device_flags], env=env, check=True)
                subprocess.run([py, str(SRC_DIR / "train_gaitgl.py"), "--config", str(cfg_dir / "gaitgl.yaml"), "--index-csv", str(fold_csv), "--output-root", str(fold_out), "--exp-name", "gaitgl_gait3d_ft", "--pretrained-ckpt", str(g3d_ckpt), *device_flags], env=env, check=True)

                for gname in ("gaitgl_scratch", "gaitgl_gait3d_ft"):
                    subprocess.run([py, str(SRC_DIR / "evaluate_oe3.py"), "--config", str(cfg_dir / "gaitgl.yaml"), "--checkpoint", str(fold_out / gname / "checkpoints/best.pth"), "--mode", "gaitgl", "--input-csv", str(fold_csv), "--exp-name", gname, "--output-dir", str(fold_out / gname), "--ambiguous-pairs-csv", str(amb_csv), "--save-embeddings", *device_flags], env=env, check=True)
                    self.assertTrue((fold_out / gname / "categorized_eval_gaitgl.json").is_file())
                    self.assertTrue((fold_out / gname / "embeddings_test.npz").is_file())

                gait_best = fold_out / "gaitgl_gait3d_ft/checkpoints/best.pth"
                oe2_best = oe2_root / f"fold_{k}/vit_small_sgreid/checkpoints/best.pth"
                for ftype in ("concat_mlp", "cross_attention"):
                    mname = f"multimodal_{ftype}"
                    subprocess.run([py, str(SRC_DIR / "train_multimodal.py"), "--config", str(cfg_dir / f"mm_{ftype}.yaml"), "--index-csv", str(fold_csv), "--oe2-ckpt", str(oe2_best), "--gait-ckpt", str(gait_best), "--output-root", str(fold_out), "--exp-name", mname, *device_flags], env=env, check=True)
                    subprocess.run([py, str(SRC_DIR / "evaluate_oe3.py"), "--config", str(cfg_dir / f"mm_{ftype}.yaml"), "--checkpoint", str(fold_out / mname / "checkpoints/best.pth"), "--mode", "multimodal", "--input-csv", str(fold_csv), "--exp-name", mname, "--output-dir", str(fold_out / mname), "--ambiguous-pairs-csv", str(amb_csv), *device_flags], env=env, check=True)
                    self.assertTrue((fold_out / mname / "categorized_eval_multimodal.json").is_file())

            subprocess.run([py, str(SRC_DIR / "aggregate_5fold.py"), "--exp-root", str(oe3_root), "--oe2-root", str(oe2_root)], env=env, check=True)
            for fname in ("summary_5fold.json", "summary_5fold_table.csv", "per_pid_oof_5fold.csv", "comparison_5fold_metrics.png", "comparison_5fold_ambiguous.png"):
                self.assertTrue((oe3_root / fname).is_file(), f"Missing {fname}")

            with open(oe3_root / "summary_5fold.json", "r", encoding="utf-8") as f:
                summary = json.load(f)
            self.assertIn("oe2_vit_small_sgreid", summary["models"])
            self.assertIn("multimodal_cross_attention", summary["models"])
            self.assertEqual(summary["models"]["multimodal_cross_attention"]["oof_num_pids"], 4)
            self.assertGreater(len(summary["paired_tests_oof_identity"]), 0)


if __name__ == "__main__":
    unittest.main()
