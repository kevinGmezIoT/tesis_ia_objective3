import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from losses.reid_losses import (
    BatchAllTripletLoss,
    CrossEntropyLabelSmooth,
    SeparatePartTripletLoss,
)
from models.deepgaitv2 import DeepGaitV2P3DNet
from models.fusion import MultimodalTeacher
from models.gait_factory import build_gait_model
from models.visual_adapter import ViTVisualAdapter
import run_oe3_5fold as runner


class TestDeepGaitV2P3D(unittest.TestCase):
    def test_factory_shapes_short_clips_and_losses(self):
        part_tri = SeparatePartTripletLoss(margin=0.2)
        global_tri = BatchAllTripletLoss(margin=0.2)
        ce = CrossEntropyLabelSmooth(num_classes=8, epsilon=0.1)

        for t_len in (1, 2, 16, 30):
            model = build_gait_model(
                gait_arch="deepgaitv2_p3d",
                part_dim=256,
                embed_dim=512,
                num_classes=8,
                dropout=0.1,
                layers=(1, 1, 1, 1),
                channels=(32, 64, 128, 256),
            )
            self.assertIsInstance(model, DeepGaitV2P3DNet)
            self.assertEqual(model.total_bins, 16)

            x = torch.rand(4, t_len, 64, 44)
            labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
            out = model(x, return_all=True)

            self.assertEqual(out["embedding"].shape, (4, 512))
            self.assertEqual(out["part_raw"].shape, (4, 16, 256))
            self.assertEqual(out["part_bn"].shape, (4, 16, 256))
            self.assertEqual(out["part_tokens"].shape, (4, 16, 256))
            self.assertEqual(out["part_logits"].shape, (4, 16, 8))
            self.assertEqual(out["global_logits"].shape, (4, 8))
            self.assertEqual(out["part_concat_embedding"].shape, (4, 16 * 256))

            norms = out["embedding"].norm(p=2, dim=-1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))
            p_norms = out["part_concat_embedding"].norm(p=2, dim=-1)
            self.assertTrue(torch.allclose(p_norms, torch.ones_like(p_norms), atol=1e-4))

            if t_len == 16:
                loss_g_ce = ce(out["global_logits"], labels)
                loss_p_ce = ce(
                    out["part_logits"].reshape(-1, 8),
                    labels.unsqueeze(1).expand(-1, 16).reshape(-1),
                )
                loss_p_tri = part_tri(out["part_raw"], labels)
                loss_g_tri = global_tri(out["global_raw"], labels)
                loss = loss_g_ce + loss_p_ce + loss_p_tri + loss_g_tri
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad in {name}")

    def test_freeze_stages_and_param_groups(self):
        model = build_gait_model(
            gait_arch="deepgaitv2_p3d",
            part_dim=256,
            embed_dim=512,
            num_classes=6,
            layers=(1, 2, 2, 1),
            channels=(32, 64, 128, 256),
        )

        model.set_freeze_stage("head_only")
        self.assertFalse(any(p.requires_grad for p in model.layer0.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.layer1.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.layer2.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.layer3.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.layer4.parameters()))
        self.assertTrue(model.global_proj.weight.requires_grad)
        self.assertFalse(model.bn_parts.bias.requires_grad)
        self.assertFalse(model.bn_global.bias.requires_grad)

        model.set_freeze_stage("partial")
        self.assertFalse(any(p.requires_grad for p in model.layer3.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.layer4.parameters()))
        self.assertFalse(model.bn_parts.bias.requires_grad)
        self.assertFalse(model.bn_global.bias.requires_grad)

        model.set_freeze_stage("frozen")
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

        model.set_freeze_stage("full")
        self.assertTrue(all(p.requires_grad for p in model.layer0.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.layer4.parameters()))
        self.assertFalse(model.bn_parts.bias.requires_grad)
        self.assertFalse(model.bn_global.bias.requires_grad)

        groups = model.get_param_groups(base_lr=1e-3, backbone_lr_mult=0.2)
        self.assertEqual(len(groups), 2)
        self.assertAlmostEqual(groups[0]["lr"], 2e-4)
        self.assertAlmostEqual(groups[1]["lr"], 1e-3)

    def test_load_pretrained_different_num_classes(self):
        m_pre = build_gait_model(
            gait_arch="deepgaitv2_p3d",
            part_dim=256,
            embed_dim=512,
            num_classes=20,
            layers=(1, 1, 1, 1),
            channels=(32, 64, 128, 256),
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "dgv2_gait3d.pth"
            torch.save({"model_state_dict": m_pre.state_dict()}, ckpt_path)

            m_ft = build_gait_model(
                gait_arch="deepgaitv2_p3d",
                part_dim=256,
                embed_dim=512,
                num_classes=7,
                layers=(1, 1, 1, 1),
                channels=(32, 64, 128, 256),
            )
            loaded, skipped = m_ft.load_pretrained_weights(str(ckpt_path))
            self.assertIn("layer0.0.weight", loaded)
            self.assertIn("fc_bin", loaded)
            self.assertIn("classifier.weight", skipped)
            self.assertIn("fc_bin_id", skipped)
            self.assertTrue(torch.equal(m_pre.layer0[0].weight, m_ft.layer0[0].weight))

    def test_multimodal_teacher_with_deepgaitv2_and_joint_gait_only(self):
        vis = ViTVisualAdapter(
            backbone_name="vit_small_patch16_224",
            pretrained=False,
            embed_dim=512,
            num_classes=0,
            img_size=(256, 128),
        )
        gait = build_gait_model(
            gait_arch="deepgaitv2_p3d",
            part_dim=256,
            embed_dim=512,
            num_classes=0,
            layers=(1, 1, 1, 1),
            channels=(32, 64, 128, 256),
        )

        rgb = torch.randn(2, 4, 3, 256, 128)
        sil = torch.rand(2, 4, 64, 44)

        for fusion_type in ("concat_mlp", "cross_attention"):
            teacher = MultimodalTeacher(
                visual_branch=vis,
                gait_branch=gait,
                fusion_type=fusion_type,
                embed_dim=512,
                num_classes=5,
                p_drop_rgb=0.1,
                p_drop_gait=0.1,
                max_gate=0.5,
                init_gate_logit=-2.0,
            )
            if fusion_type == "cross_attention":
                self.assertEqual(tuple(teacher.fusion.g_pos.shape), (1, 16, 512))

            teacher.set_train_stage("joint_gait_only")
            teacher.train(True)
            self.assertFalse(teacher.visual_branch.training)
            self.assertFalse(any(p.requires_grad for p in teacher.visual_branch.parameters()))
            self.assertTrue(all(p.requires_grad for p in teacher.gait_branch.layer4.parameters()))
            self.assertFalse(any(p.requires_grad for p in teacher.gait_branch.layer3.parameters()))

            out = teacher(rgb, sil, return_all=True)
            self.assertEqual(out["embedding"].shape, (2, 512))
            self.assertEqual(out["logits"].shape, (2, 5))
            loss = out["logits"].sum() + out["aux_cross_logits"].sum() + out["aux_gait_logits"].sum()
            loss.backward()
            for name, param in teacher.named_parameters():
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad in {name}")
            teacher.zero_grad(set_to_none=True)

    def test_deepgaitv2_configs_and_runner_profile(self):
        cfg_dir = REPO_ROOT / "src" / "configs"
        expected = [
            "deepgaitv2_gait3d_pretrain.yaml",
            "deepgaitv2_sgreid_scratch.yaml",
            "deepgaitv2_sgreid_ft.yaml",
            "multimodal_concat_mlp_deepgaitv2.yaml",
            "multimodal_cross_attn_deepgaitv2.yaml",
        ]
        for fname in expected:
            fpath = cfg_dir / fname
            self.assertTrue(fpath.exists(), f"Missing config: {fpath}")
            with open(fpath, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            if "multimodal_" in fname:
                self.assertEqual(cfg["model"]["gait_arch"], "deepgaitv2_p3d")
                self.assertEqual(cfg["train"]["stage2_mode"], "joint_gait_only")
                self.assertEqual(cfg["data"]["grouping_mode"], "cycle")
                self.assertEqual(cfg["data"]["sequence_len"], 16)
            else:
                self.assertEqual(cfg["model"]["gait_arch"], "deepgaitv2_p3d")

        # Verify runner experiment naming for deepgaitv2 vs cycle profile
        self.assertEqual(
            runner.resolve_exp_name(runner.MODEL_REGISTRY["gaitgl_scratch"], "deepgaitv2"),
            "deepgaitv2_sgreid_scratch",
        )
        self.assertEqual(
            runner.resolve_exp_name(runner.MODEL_REGISTRY["gaitgl_gait3d_ft"], "deepgaitv2"),
            "deepgaitv2_gait3d_ft_sgreid",
        )
        self.assertEqual(
            runner.resolve_exp_name(runner.MODEL_REGISTRY["fusion_concat_mlp"], "deepgaitv2"),
            "multimodal_concat_mlp_deepgaitv2",
        )
        self.assertEqual(
            runner.resolve_exp_name(runner.MODEL_REGISTRY["fusion_cross_attn"], "deepgaitv2"),
            "multimodal_cross_attn_deepgaitv2",
        )
        self.assertEqual(
            runner.resolve_exp_name(runner.MODEL_REGISTRY["gaitgl_gait3d_ft"], "cycle"),
            "gaitgl_gait3d_ft_sgreid",
        )

    def test_deepgaitv2_gait3d_train_smoke_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gait3d_pkls = root / "Gait3D-sils-64-44-pkl"
            gait3d_json = root / "Gait3D.json"
            out_root = root / "gait3d_out"

            entries = [
                ("0001", "c0_v0", "seq0"),
                ("0001", "c1_v0", "seq0"),
                ("0002", "c0_v0", "seq0"),
                ("0002", "c1_v0", "seq0"),
                ("0003", "c0_v0", "seq0"),
                ("0003", "c1_v0", "seq0"),
                ("0004", "c0_v0", "seq0"),
                ("0004", "c1_v0", "seq0"),
                ("0005", "c0_v0", "seq0"),
                ("0005", "c1_v0", "seq0"),
                ("0006", "c0_v0", "seq0"),
                ("0006", "c1_v0", "seq0"),
            ]
            for pid, cvid, seq in entries:
                d = gait3d_pkls / pid / cvid / seq
                d.mkdir(parents=True, exist_ok=True)
                arr = np.zeros((16, 64, 44), dtype=np.uint8)
                shift = int(pid) % 5
                arr[:, 8:56, 12 + shift : 28 + shift] = 255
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

            cfg_path = root / "dgv2_gait3d_smoke.yaml"
            with open(cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(
                    {
                        "experiment": {"name": "dgv2_smoke", "output_root": str(out_root), "seed": 42},
                        "data": {
                            "pkl_root": str(gait3d_pkls),
                            "split_json": str(gait3d_json),
                            "sequence_len": 12,
                            "num_workers": 0,
                            "max_instances_per_pid": 4,
                        },
                        "model": {
                            "gait_arch": "deepgaitv2_p3d",
                            "layers": [1, 1, 1, 1],
                            "channels": [16, 32, 64, 128],
                            "part_dim": 64,
                            "embed_dim": 128,
                            "dropout": 0.1,
                            "cosine_scale": 16.0,
                        },
                        "train": {
                            "epochs": 1,
                            "val_freq": 1,
                            "warmup_epochs": 0,
                            "batch": {"P": 2, "K": 2},
                            "optimizer": {
                                "type": "sgd",
                                "lr": 0.05,
                                "momentum": 0.9,
                                "weight_decay": 0.0005,
                                "backbone_lr_mult": 1.0,
                            },
                        },
                        "loss": {
                            "ce": {"label_smoothing": 0.1},
                            "triplet": {"margin": 0.2},
                            "part_ce_weight": 1.0,
                            "part_tri_weight": 1.0,
                            "global_tri_weight": 1.0,
                        },
                    },
                    f,
                )

            env = os.environ.copy()
            env["PYTHONPATH"] = str(SRC_DIR)
            res = subprocess.run(
                [sys.executable, str(SRC_DIR / "train_gait3d.py"), "--config", str(cfg_path)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"train_gait3d failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

            ckpt_path = out_root / "dgv2_smoke" / "checkpoints" / "best.pth"
            self.assertTrue(ckpt_path.exists())
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["gait_arch"], "deepgaitv2_p3d")
            self.assertEqual(ckpt["layers"], [1, 1, 1, 1])
            self.assertEqual(ckpt["channels"], [16, 32, 64, 128])
            self.assertEqual(ckpt["part_dim"], 64)
            self.assertEqual(ckpt["embed_dim"], 128)


if __name__ == "__main__":
    unittest.main()
