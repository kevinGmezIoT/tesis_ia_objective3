from pathlib import Path
import sys
import tempfile
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from losses.reid_losses import (
    BatchAllTripletLoss,
    BatchHardTripletLoss,
    CrossEntropyLabelSmooth,
    SeparatePartTripletLoss,
)
from models.fusion import MultimodalTeacher
from models.gaitgl import GaitGLNet
from models.visual_adapter import ViTVisualAdapter


class TestModelsAndLosses(unittest.TestCase):
    def test_gaitgl_shapes_short_clips_and_gradients(self):
        for t_len in (1, 2, 3, 12, 16, 24):
            model = GaitGLNet(part_dim=256, embed_dim=512, num_classes=8, use_bn3d=True, dropout=0.1)
            x = torch.rand(4, t_len, 64, 44)
            labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
            out = model(x, return_all=True)

            self.assertEqual(out["embedding"].shape, (4, 512))
            self.assertEqual(out["part_tokens"].shape, (4, 31, 256))
            self.assertEqual(out["global_logits"].shape, (4, 8))
            self.assertEqual(out["part_logits"].shape, (4, 31, 8))

            norms = out["embedding"].norm(p=2, dim=-1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

            if t_len == 16:
                loss = out["global_logits"].sum() + out["part_logits"].sum()
                loss.backward()
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad in {name}")

    def test_gaitgl_freeze_stages_and_bn_bias(self):
        model = GaitGLNet(part_dim=256, embed_dim=512, num_classes=6)

        model.set_freeze_stage("head_only")
        self.assertFalse(any(p.requires_grad for n, p in model.named_parameters() if "conv2d" in n or "pool2d" in n))
        self.assertTrue(model.global_proj.weight.requires_grad)
        self.assertFalse(model.bn_global.bias.requires_grad)
        self.assertFalse(model.bn_parts.bias.requires_grad)

        model.set_freeze_stage("partial")
        self.assertTrue(all(p.requires_grad for p in model.conv2dlayer3a_3d.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.conv2dlayer3b_3d.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.conv2dlayer1a.parameters()))

        model.set_freeze_stage("frozen")
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

        model.set_freeze_stage("full")
        self.assertTrue(all(p.requires_grad for p in model.conv2dlayer1a.parameters()))
        self.assertFalse(model.bn_global.bias.requires_grad)

    def test_gaitgl_load_pretrained_different_num_classes(self):
        m_pre = GaitGLNet(part_dim=256, embed_dim=512, num_classes=20)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "gait3d.pth"
            torch.save({"model_state_dict": m_pre.state_dict()}, ckpt_path)

            m_ft = GaitGLNet(part_dim=256, embed_dim=512, num_classes=7)
            loaded, skipped = m_ft.load_pretrained_weights(str(ckpt_path))
            self.assertIn("conv2dlayer1a.conv1.weight", loaded)
            self.assertIn("classifier.weight", skipped)
            self.assertIn("fc_bin_id", skipped)
            self.assertTrue(
                torch.equal(m_pre.conv2dlayer1a.conv1.weight, m_ft.conv2dlayer1a.conv1.weight)
            )

    def test_vit_adapter_oe2_checkpoint_compatibility(self):
        # Create dummy OE2-like checkpoint with 45 training classes and load into num_classes=0 adapter
        src = ViTVisualAdapter(
            backbone_name="vit_small_patch16_224",
            pretrained=False,
            embed_dim=512,
            num_classes=45,
            img_size=(256, 128),
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "oe2_best.pth"
            torch.save({"model_state_dict": src.state_dict()}, ckpt_path)

            dst = ViTVisualAdapter(
                backbone_name="vit_small_patch16_224",
                pretrained=False,
                embed_dim=512,
                num_classes=0,
                img_size=(256, 128),
            )
            dst.load_oe2_checkpoint(str(ckpt_path))
            self.assertTrue(torch.equal(src.embedding_layer.weight, dst.embedding_layer.weight))
            self.assertTrue(torch.equal(src.bottleneck.weight, dst.bottleneck.weight))

            dst.eval()
            out = dst.forward_sequence(torch.randn(2, 16, 3, 256, 128))
            self.assertEqual(out["v_tokens"].shape, (2, 16, 512))
            self.assertEqual(out["e_visual"].shape, (2, 512))

    def test_multimodal_teacher_fusion_variants_and_stages(self):
        vis = ViTVisualAdapter("vit_small_patch16_224", pretrained=False, embed_dim=512, num_classes=0, img_size=(256, 128))
        gait = GaitGLNet(part_dim=256, embed_dim=512, num_classes=0)

        for fusion_type in ("concat_mlp", "cross_attention"):
            teacher = MultimodalTeacher(
                visual_branch=vis,
                gait_branch=gait,
                fusion_type=fusion_type,
                embed_dim=512,
                num_classes=6,
                p_drop_rgb=0.0,
                p_drop_gait=0.15,
            )
            teacher.eval()
            rgb_eval = torch.randn(3, 16, 3, 256, 128)
            sil_eval = torch.rand(3, 16, 64, 44)
            with torch.no_grad():
                emb_init = teacher(rgb_eval, sil_eval, return_all=False)
                emb_vis = teacher.visual_branch.forward_sequence(rgb_eval)["e_visual"]
                cos_init = torch.nn.functional.cosine_similarity(emb_init, emb_vis, dim=-1).mean().item()
            self.assertGreater(cos_init, 0.98, f"Epoch-0 similarity collapsed for {fusion_type}: {cos_init}")

            teacher.set_train_stage("fusion_only")
            teacher.train()
            self.assertFalse(teacher.visual_branch.training)
            self.assertFalse(teacher.gait_branch.training)
            self.assertFalse(any(p.requires_grad for p in teacher.visual_branch.parameters()))
            self.assertFalse(any(p.requires_grad for p in teacher.gait_branch.parameters()))

            rgb = torch.randn(4, 16, 3, 256, 128)
            sil = torch.rand(4, 16, 64, 44)
            out = teacher(rgb, sil, return_all=True)
            self.assertEqual(out["embedding"].shape, (4, 512))
            self.assertEqual(out["logits"].shape, (4, 6))
            self.assertEqual(out["aux_cross_logits"].shape, (4, 6))
            loss = out["logits"].sum() + out["aux_cross_logits"].sum()
            loss.backward()
            for name, param in teacher.fusion.named_parameters():
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad in {name}")

            # Test joint_partial unfreezes upper blocks and handles T=12 interpolation in cross_attention
            teacher.set_train_stage("joint_partial")
            teacher.train()
            self.assertTrue(any(p.requires_grad for p in teacher.visual_branch.parameters()))
            self.assertTrue(any(p.requires_grad for p in teacher.gait_branch.parameters()))
            out_short = teacher(torch.randn(2, 12, 3, 256, 128), torch.rand(2, 12, 64, 44), return_all=False)
            self.assertEqual(out_short.shape, (2, 512))

    def test_losses_numerical_stability(self):
        labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        ce = CrossEntropyLabelSmooth(num_classes=4, epsilon=0.1)
        ba = BatchAllTripletLoss(margin=0.2)
        sp = SeparatePartTripletLoss(margin=0.2)
        bh = BatchHardTripletLoss(margin=0.3)

        # Well-separated embeddings -> 0 active triplets edge case must stay finite and backward cleanly
        sep_emb = torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]],
            dtype=torch.float32,
            requires_grad=True,
        )
        loss_sep = ba(sep_emb, labels) + bh(sep_emb, labels)
        self.assertTrue(torch.isfinite(loss_sep))
        loss_sep.backward()
        self.assertTrue(torch.isfinite(sep_emb.grad).all())

        # Identical embeddings + part embeddings edge case
        same_emb = torch.ones((4, 16), dtype=torch.float32, requires_grad=True)
        part_emb = torch.ones((4, 31, 32), dtype=torch.float32, requires_grad=True)
        logits = torch.zeros((4, 4), dtype=torch.float32, requires_grad=True)
        total = ce(logits, labels) + ba(same_emb, labels) + sp(part_emb, labels) + bh(same_emb, labels)
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertTrue(torch.isfinite(same_emb.grad).all())
        self.assertTrue(torch.isfinite(part_emb.grad).all())


if __name__ == "__main__":
    unittest.main()
