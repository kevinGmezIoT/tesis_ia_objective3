from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.gait_dataset import (  # noqa: E402
    SGREIDGaitDataset,
    build_contiguous_runs_dataframe,
    normalize_sgreid_dataframe,
    parse_frame_number_from_name,
    sample_contiguous_window_indices,
)
from data.multimodal_dataset import MultimodalSGREIDDataset  # noqa: E402
from data.sampler import HardVisualPKSampler  # noqa: E402
from evaluate_tracklet_5fold import evaluate_tracklet_fold  # noqa: E402
from models.fusion import MultimodalTeacher  # noqa: E402
from models.gaitgl import GaitGLNet  # noqa: E402
from models.visual_adapter import ViTVisualAdapter  # noqa: E402


class TestContiguousRunsPipeline(unittest.TestCase):
    def test_parse_frame_number_from_name(self):
        self.assertEqual(parse_frame_number_from_name("c001_000225_True.jpg"), 225)
        self.assertEqual(parse_frame_number_from_name("c006_001049_True.png"), 1049)
        self.assertEqual(parse_frame_number_from_name("dir/frame_0042.png"), 42)

    def test_build_contiguous_runs_synthetic_gaps_and_unreliable_split(self):
        rows = [
            {
                "sequence_id": "S01_c001_ID0001_cyc0001",
                "person_id": 1,
                "scene": "S01",
                "cam_id": "c001",
                "tracklet_index": 3,
                "cycle_index": 1,
                "frame_start": 100,
                "frame_end": 114,
                "num_frames": 15,
                "frames_dir": "rgb/cyc1",
                "silhouette_dir": "sil/cyc1",
                "sil_quality_label": "confiable",
            },
            {
                "sequence_id": "S01_c001_ID0001_cyc0002",
                "person_id": 1,
                "scene": "S01",
                "cam_id": "c001",
                "tracklet_index": 3,
                "cycle_index": 2,
                "frame_start": 115,
                "frame_end": 129,
                "num_frames": 15,
                "frames_dir": "rgb/cyc2",
                "silhouette_dir": "sil/cyc2",
                "sil_quality_label": "confiable",
            },
            {
                "sequence_id": "S01_c001_ID0001_cyc0003",
                "person_id": 1,
                "scene": "S01",
                "cam_id": "c001",
                "tracklet_index": 3,
                "cycle_index": 3,
                "frame_start": 140,
                "frame_end": 154,
                "num_frames": 15,
                "frames_dir": "rgb/cyc3",
                "silhouette_dir": "sil/cyc3",
                "sil_quality_label": "no_confiable",
            },
            {
                "sequence_id": "S01_c001_ID0001_cyc0004",
                "person_id": 1,
                "scene": "S01",
                "cam_id": "c001",
                "tracklet_index": 3,
                "cycle_index": 4,
                "frame_start": 155,
                "frame_end": 170,
                "num_frames": 16,
                "frames_dir": "rgb/cyc4",
                "silhouette_dir": "sil/cyc4",
                "sil_quality_label": "confiable",
            },
        ]
        df = pd.DataFrame(rows)
        runs_all = build_contiguous_runs_dataframe(df, max_frame_gap=1)
        self.assertEqual(len(runs_all), 2)
        self.assertEqual(int(runs_all.iloc[0]["num_frames"]), 30)
        self.assertEqual(int(runs_all.iloc[0]["frame_start"]), 100)
        self.assertEqual(int(runs_all.iloc[0]["frame_end"]), 129)
        self.assertEqual(int(runs_all.iloc[1]["num_frames"]), 31)
        self.assertEqual(runs_all.iloc[1]["sil_quality_label"], "confiable")

        df_rel = df[df["sil_quality_label"] != "no_confiable"].reset_index(drop=True)
        runs_rel = build_contiguous_runs_dataframe(df_rel, max_frame_gap=1)
        self.assertEqual(len(runs_rel), 2)
        self.assertEqual(int(runs_rel.iloc[1]["num_frames"]), 16)
        self.assertEqual(runs_rel.iloc[1]["constituent_sequence_ids"], ["S01_c001_ID0001_cyc0004"])

    def test_sample_contiguous_window_indices(self):
        idx_train = sample_contiguous_window_indices(75, 30, is_train=True)
        self.assertEqual(len(idx_train), 30)
        self.assertTrue(np.all(np.diff(idx_train) == 1))

        idx_eval = sample_contiguous_window_indices(75, 0, is_train=False, max_eval_frames=180)
        self.assertTrue(np.array_equal(idx_eval, np.arange(75)))

        idx_eval_capped = sample_contiguous_window_indices(240, 0, is_train=False, max_eval_frames=180)
        self.assertEqual(len(idx_eval_capped), 180)
        self.assertEqual(int(idx_eval_capped[0]), 0)
        self.assertEqual(int(idx_eval_capped[-1]), 239)

    def test_real_fold0_contiguous_runs_and_datasets(self):
        fold0 = REPO_ROOT / "processed" / "splits_5fold" / "fold_0.csv"
        data_root = REPO_ROOT.parent / "result1" / "dataset" / "output"
        if not fold0.is_file() or not data_root.is_dir():
            self.skipTest("Real fold_0.csv or dataset/output not present")

        raw_test = normalize_sgreid_dataframe(pd.read_csv(fold0), split="test")
        runs_test = build_contiguous_runs_dataframe(raw_test, max_frame_gap=1)
        self.assertEqual(len(runs_test), 894)
        self.assertEqual(int(runs_test["num_frames"].sum()), int(raw_test["num_frames"].sum()))
        self.assertGreaterEqual(int(runs_test.groupby("person_id")["cam_id"].nunique().min()), 2)

        gait_train = SGREIDGaitDataset(
            index_csv=str(fold0),
            data_root=str(data_root),
            sil_cache_dir=None,
            split="train",
            sequence_len=30,
            is_train=True,
            exclude_unreliable=True,
            grouping_mode="contiguous_run",
            max_frame_gap=1,
        )
        sil_tr, _ = gait_train[0]
        self.assertEqual(tuple(sil_tr.shape), (30, 64, 44))

        mm_eval = MultimodalSGREIDDataset(
            index_csv=str(fold0),
            data_root=str(data_root),
            sil_cache_dir=None,
            split="test",
            sequence_len=30,
            rgb_sequence_len=16,
            is_train=False,
            color_jitter=False,
            return_metadata=True,
            grouping_mode="contiguous_run",
            max_frame_gap=1,
            eval_full_run=True,
            max_eval_frames=180,
        )
        multi_idx = int(np.flatnonzero(mm_eval.df["num_segments"].values >= 2)[0])
        rgb_ev, sil_ev, _, meta_ev = mm_eval[multi_idx]
        self.assertEqual(tuple(rgb_ev.shape), (16, 3, 256, 128))
        expected_f = min(180, int(mm_eval.df.iloc[multi_idx]["num_frames"]))
        self.assertEqual(tuple(sil_ev.shape), (expected_f, 64, 44))
        self.assertEqual(meta_ev["tracklet_key"], str(mm_eval.df.iloc[multi_idx]["tracklet_key"]))

    def test_joint_gait_only_keeps_visual_frozen(self):
        vis = ViTVisualAdapter(backbone_name="vit_small_patch16_224", pretrained=False, embed_dim=128, num_classes=0)
        gait = GaitGLNet(part_dim=64, embed_dim=128, num_classes=0)
        teacher = MultimodalTeacher(
            visual_branch=vis,
            gait_branch=gait,
            fusion_type="cross_attention",
            embed_dim=128,
            num_classes=5,
            init_gate_logit=-2.0,
        )
        teacher.set_train_stage("joint_gait_only")
        teacher.train(True)

        self.assertTrue(all(not p.requires_grad for p in teacher.visual_branch.parameters()))
        self.assertFalse(teacher.visual_branch.training)
        self.assertTrue(any(p.requires_grad for p in teacher.gait_branch.parameters()))
        self.assertTrue(teacher.gait_branch.training)

        groups = teacher.get_param_groups(fusion_lr=3e-4, backbone_lr=1e-5, freeze_visual=True)
        vis_ids = {id(p) for p in teacher.visual_branch.parameters()}
        opt_ids = {id(p) for g in groups for p in g["params"]}
        self.assertTrue(vis_ids.isdisjoint(opt_ids))

    def test_hard_visual_pk_sampler_and_tracklet_eval(self):
        class _DummyDS:
            def __init__(self):
                self.pids_per_item = [p for p in range(6) for _ in range(4)]

            def __len__(self):
                return len(self.pids_per_item)

        ds = _DummyDS()
        rng = np.random.default_rng(7)
        centroids = {p: rng.normal(size=16).astype(np.float32) for p in range(6)}
        sampler = HardVisualPKSampler(ds, batch_size=8, num_instances=2, pid_centroids=centroids)
        idxs = list(iter(sampler))
        self.assertTrue(len(idxs) > 0 and len(idxs) % 8 == 0)

        with tempfile.TemporaryDirectory() as td:
            npz_p = Path(td) / "embeddings_test.npz"
            embs = rng.normal(size=(8, 16)).astype(np.float32)
            embs /= np.linalg.norm(embs, axis=1, keepdims=True)
            np.savez(
                npz_p,
                embeddings=embs,
                person_id=np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64),
                cam_id=np.array([1, 1, 2, 2, 1, 1, 2, 2], dtype=np.int64),
                sequence_id=np.array([f"run_{i}" for i in range(8)]),
                tracklet_key=np.array([
                    "1_S01_c001_t1",
                    "1_S01_c001_t1",
                    "1_S01_c002_t2",
                    "1_S01_c002_t2",
                    "2_S01_c001_t1",
                    "2_S01_c001_t1",
                    "2_S01_c002_t2",
                    "2_S01_c002_t2",
                ]),
            )
            res = evaluate_tracklet_fold(npz_p, sid_to_trk=None, amb_pairs_df=None)
            self.assertEqual(res["num_tracklets"], 4)
            self.assertGreaterEqual(res["mAP_micro"], 0.0)
            self.assertLessEqual(res["mAP_micro"], 1.0)


if __name__ == "__main__":
    unittest.main()
