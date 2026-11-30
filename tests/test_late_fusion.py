import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate_late_fusion_5fold import (
    calibrate_weight_on_val,
    fuse_product_embeddings,
)


def _norm_rows(x: np.ndarray) -> np.ndarray:
    return (x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


class TestLateFusion5Fold(unittest.TestCase):
    def test_product_embedding_exact_cosine_identity_and_unit_norm(self):
        rng = np.random.default_rng(7)
        ev = _norm_rows(rng.standard_normal((12, 64)))
        eg = _norm_rows(rng.standard_normal((12, 64)))
        sim_v = ev @ ev.T
        sim_g = eg @ eg.T

        for w in (0.0, 0.2, 0.35, 0.5, 1.0):
            ef = fuse_product_embeddings(ev, eg, w)
            self.assertEqual(tuple(ef.shape), (12, 128))
            norms = ef.norm(p=2, dim=-1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

            sim_f = (ef @ ef.T).numpy()
            expected = (1.0 - w) * sim_v + w * sim_g
            self.assertTrue(np.allclose(sim_f, expected, atol=1e-5))

    def test_val_calibration_selects_positive_gait_weight_for_ambiguous_ids(self):
        # 4 PIDs x 2 cams = 8 samples.
        # RGB confuses PID 0 with PID 1, while Gait cleanly separates all 4 PIDs.
        ev = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],  # pid 0, cam 1
                [0.98, 0.05, 0.0, 0.0],  # pid 0, cam 2
                [0.99, 0.02, 0.0, 0.0],  # pid 1, cam 1 (visually ambiguous with pid 0!)
                [0.97, 0.04, 0.0, 0.0],  # pid 1, cam 2
                [0.0, 0.0, 1.0, 0.0],  # pid 2, cam 1
                [0.0, 0.0, 0.99, 0.05],  # pid 2, cam 2
                [0.0, 0.0, 0.0, 1.0],  # pid 3, cam 1
                [0.0, 0.0, 0.05, 0.99],  # pid 3, cam 2
            ],
            dtype=np.float32,
        )
        eg = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.98, 0.05, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.05, 0.98, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.98, 0.05],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.05, 0.98],
            ],
            dtype=np.float32,
        )
        pids = [0, 0, 1, 1, 2, 2, 3, 3]
        cams = [1, 2, 1, 2, 1, 2, 1, 2]

        w_star, grid = calibrate_weight_on_val(
            ev, eg, pids, cams, w_grid=[0.0, 0.1, 0.25, 0.5], calib_metric="mAP_micro"
        )
        self.assertGreater(w_star, 0.0)
        map_w0 = next(r["mAP_micro"] for r in grid if r["w_gait"] == 0.0)
        map_best = next(r["mAP_micro"] for r in grid if abs(r["w_gait"] - w_star) < 1e-6)
        self.assertGreater(map_best, map_w0)
        self.assertAlmostEqual(map_best, 1.0, places=5)

    def test_end_to_end_cli_calibration_and_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp_root = root / "oe3_exp"
            splits_dir = root / "splits"
            splits_dir.mkdir(parents=True, exist_ok=True)
            amb_csv = root / "ambig.csv"

            pd.DataFrame(
                [
                    {"person_global_id_x": 0, "person_global_id_y": 1},
                    {"person_global_id_x": 10, "person_global_id_y": 11},
                ]
            ).to_csv(amb_csv, index=False)

            rng = np.random.default_rng(123)
            for k in (0, 1):
                base_pid = k * 10
                val_pids = [base_pid + 4, base_pid + 4, base_pid + 5, base_pid + 5]
                test_pids = [base_pid + 0, base_pid + 0, base_pid + 1, base_pid + 1, base_pid + 2, base_pid + 2]
                val_cams = [1, 2, 1, 2]
                test_cams = [1, 2, 1, 2, 1, 2]

                rows = []
                for idx, (p, c) in enumerate(zip(val_pids, val_cams)):
                    rows.append(
                        {
                            "sequence_id": f"f{k}_val_{idx}",
                            "person_id": p,
                            "cam_id": f"c00{c}",
                            "scene": "S1",
                            "tracklet_index": 0,
                            "split": "val",
                            "illum_label": "media_baja",
                            "occlusion_label": "baja",
                            "sil_quality_label": "confiable",
                            "frames_dir": f"rgb/v_{idx}",
                            "silhouette_dir": f"sil/v_{idx}",
                            "num_frames": 16,
                        }
                    )
                for idx, (p, c) in enumerate(zip(test_pids, test_cams)):
                    rows.append(
                        {
                            "sequence_id": f"f{k}_test_{idx}",
                            "person_id": p,
                            "cam_id": f"c00{c}",
                            "scene": "S1",
                            "tracklet_index": 0,
                            "split": "test",
                            "illum_label": "media_baja" if idx % 2 == 0 else "baja",
                            "occlusion_label": "baja" if idx % 2 == 0 else "parcial",
                            "sil_quality_label": "confiable",
                            "frames_dir": f"rgb/t_{idx}",
                            "silhouette_dir": f"sil/t_{idx}",
                            "num_frames": 16,
                        }
                    )
                pd.DataFrame(rows).to_csv(splits_dir / f"fold_{k}.csv", index=False)

                vis_dir = exp_root / f"fold_{k}" / "oe2_vit_small_sgreid"
                gait_dir = exp_root / f"fold_{k}" / "deepgaitv2_gait3d_ft_sgreid"
                vis_dir.mkdir(parents=True, exist_ok=True)
                gait_dir.mkdir(parents=True, exist_ok=True)

                # Save synthetic val & test embeddings (gait helps disambiguate)
                def _make_embs(pids_list, sep_vis=True):
                    out = []
                    for p in pids_list:
                        v = np.zeros(16, dtype=np.float32)
                        slot = (p % 10) if sep_vis else ((p % 10) // 2)
                        v[slot] = 1.0
                        v += 0.05 * rng.standard_normal(16).astype(np.float32)
                        out.append(v)
                    return _norm_rows(np.stack(out))

                for split_name, p_list, c_list, prefix in [
                    ("val", val_pids, val_cams, f"f{k}_val_"),
                    ("test", test_pids, test_cams, f"f{k}_test_"),
                ]:
                    sids = np.array([f"{prefix}{i}" for i in range(len(p_list))])
                    trks = np.array([f"{p}_S1_c00{c}_t0" for p, c in zip(p_list, c_list)])
                    ev_arr = _make_embs(p_list, sep_vis=False)
                    eg_arr = _make_embs(p_list, sep_vis=True)
                    np.savez(
                        vis_dir / f"embeddings_{split_name}.npz",
                        embeddings=ev_arr,
                        person_id=np.asarray(p_list, dtype=np.int64),
                        cam_id=np.asarray(c_list, dtype=np.int64),
                        sequence_id=sids,
                        tracklet_key=trks,
                    )
                    np.savez(
                        gait_dir / f"embeddings_{split_name}.npz",
                        embeddings=eg_arr,
                        person_id=np.asarray(p_list, dtype=np.int64),
                        cam_id=np.asarray(c_list, dtype=np.int64),
                        sequence_id=sids,
                        tracklet_key=trks,
                    )

                # Minimal categorized_eval metadata for param/latency sum
                with open(vis_dir / "categorized_eval_oe2_visual.json", "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "experiment_name": "oe2_vit_small_sgreid",
                            "arch": "oe2_visual",
                            "backbone": "vit_small_patch16_224 (cycle)",
                            "num_params": 21000000,
                            "avg_latency_ms_per_seq": 6.0,
                            "illumination": {"OVERALL": {"mAP": 0.5, "macro_mAP": 0.5, "rank1": 0.5, "rank5": 1.0, "rank10": 1.0, "ratio_inter_intra": 1.2}},
                            "occlusion": {},
                            "sil_quality": {},
                            "per_pid_ap": {str(p): {"ap": 0.5, "n_queries": 2} for p in sorted(set(test_pids))},
                            "ambiguous_pairs": {},
                        },
                        f,
                    )
                with open(gait_dir / "categorized_eval_gaitgl.json", "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "experiment_name": "deepgaitv2_gait3d_ft_sgreid",
                            "arch": "deepgaitv2_p3d",
                            "backbone": "DeepGaitV2_P3D (cycle)",
                            "num_params": 17000000,
                            "avg_latency_ms_per_seq": 2.5,
                            "illumination": {"OVERALL": {"mAP": 1.0, "macro_mAP": 1.0, "rank1": 1.0, "rank5": 1.0, "rank10": 1.0, "ratio_inter_intra": 3.0}},
                            "occlusion": {},
                            "sil_quality": {},
                            "per_pid_ap": {str(p): {"ap": 1.0, "n_queries": 2} for p in sorted(set(test_pids))},
                            "ambiguous_pairs": {},
                        },
                        f,
                    )

            env = os.environ.copy()
            env["PYTHONPATH"] = str(SRC_DIR)
            res = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIR / "evaluate_late_fusion_5fold.py"),
                    "--exp-root",
                    str(exp_root),
                    "--splits-dir",
                    str(splits_dir),
                    "--ambiguous-pairs-csv",
                    str(amb_csv),
                    "--folds",
                    "0",
                    "1",
                    "--w-grid",
                    "0.0",
                    "0.25",
                    "0.5",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

            calib_file = exp_root / "multimodal_late_fusion_deepgaitv2_calibration_5fold.json"
            self.assertTrue(calib_file.is_file())
            calib = json.loads(calib_file.read_text(encoding="utf-8"))
            self.assertGreater(calib["w_star_mean"], 0.0)

            for k in (0, 1):
                mdir = exp_root / f"fold_{k}" / "multimodal_late_fusion_deepgaitv2"
                self.assertTrue((mdir / "categorized_eval_multimodal.json").is_file())
                self.assertTrue((mdir / "per_query_ap_multimodal.npz").is_file())
                self.assertTrue((mdir / "embeddings_test.npz").is_file())
                ev_json = json.loads((mdir / "categorized_eval_multimodal.json").read_text(encoding="utf-8"))
                self.assertEqual(ev_json["num_params"], 38000000)
                self.assertAlmostEqual(ev_json["avg_latency_ms_per_seq"], 8.5, places=3)
                self.assertIn("shuffled_gait", ev_json["causal_ablation"])

            # Verify both aggregate_5fold.py and evaluate_tracklet_5fold.py included the new model
            sum_df = pd.read_csv(exp_root / "summary_5fold_table.csv")
            self.assertIn("multimodal_late_fusion_deepgaitv2", sum_df["model"].tolist())
            trk_df = pd.read_csv(exp_root / "summary_tracklet_5fold_table.csv")
            self.assertIn("multimodal_late_fusion_deepgaitv2", trk_df["model"].tolist())


if __name__ == "__main__":
    unittest.main()
