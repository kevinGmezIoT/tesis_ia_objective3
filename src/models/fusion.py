import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineClassifier(nn.Module):
    """Scaled cosine similarity classifier operating directly on unit-norm embeddings."""

    def __init__(self, in_features: int, num_classes: int, scale: float = 16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(int(num_classes), int(in_features)))
        nn.init.xavier_uniform_(self.weight)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.scale * F.linear(x_norm, w_norm)


class ConcatMLPFusion(nn.Module):
    """
    Baseline multimodal fusion on the unit hypersphere:
    fuses L2-normalized delta = L2Norm(MLP([e_visual || e_gait])) with bounded scalar gate <= max_gate.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        dropout: float = 0.2,
        max_gate: float = 0.5,
        init_gate_logit: float = -2.5,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.max_gate = float(max_gate)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, embed_dim),
        )
        # Starts around max_gate * sigmoid(init_gate_logit) so Epoch-0 preserves OE2 calibration
        self.alpha_logit = nn.Parameter(torch.tensor(float(init_gate_logit)))

    def forward(self, e_visual: torch.Tensor, e_gait: torch.Tensor, **kwargs):
        delta = self.mlp(torch.cat([e_visual, e_gait], dim=-1))
        delta_norm = F.normalize(delta, p=2, dim=-1)
        gate = self.max_gate * torch.sigmoid(self.alpha_logit)
        fused_raw = e_visual + gate * delta_norm
        return fused_raw, delta_norm, gate.detach().mean()


class CrossAttentionGatedFusion(nn.Module):
    """
    Non-degenerate bidirectional Multi-Head Cross-Attention between:
      - ViT temporal frame tokens: V_tokens [B, T, embed_dim] (T=16)
      - GaitGL spatial-pyramid part tokens: G_tokens [B, 31, gait_part_dim]
    Normalized residual on the unit hypersphere with bounded adaptive gate <= max_gate.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        gait_part_dim: int = 256,
        num_heads: int = 4,
        num_v_tokens: int = 16,
        num_g_tokens: int = 31,
        dropout: float = 0.15,
        max_gate: float = 0.5,
        init_gate_logit: float = -2.5,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.max_gate = float(max_gate)
        self.g_proj = nn.Sequential(
            nn.Linear(gait_part_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        self.v_pos = nn.Parameter(torch.randn(1, num_v_tokens, embed_dim) * 0.02)
        self.g_pos = nn.Parameter(torch.randn(1, num_g_tokens, embed_dim) * 0.02)

        self.v_to_g_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.g_to_v_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.ln_v1 = nn.LayerNorm(embed_dim)
        self.ln_g1 = nn.LayerNorm(embed_dim)

        self.ffn_v = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.ffn_g = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.ln_v2 = nn.LayerNorm(embed_dim)
        self.ln_g2 = nn.LayerNorm(embed_dim)

        self.pool_v = nn.Sequential(nn.Linear(embed_dim, 64), nn.Tanh(), nn.Linear(64, 1))
        self.pool_g = nn.Sequential(nn.Linear(embed_dim, 64), nn.Tanh(), nn.Linear(64, 1))

        self.cross_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * 3, 128),
            nn.GELU(),
            nn.Linear(128, embed_dim),
        )
        # Starts around max_gate * sigmoid(init_gate_logit) so Epoch-0 preserves OE2 calibration
        nn.init.constant_(self.gate_net[-1].bias, float(init_gate_logit))

    def _align_pos(self, pos: torch.Tensor, target_len: int) -> torch.Tensor:
        if pos.size(1) == target_len:
            return pos
        interp = F.interpolate(pos.transpose(1, 2), size=target_len, mode="linear", align_corners=False)
        return interp.transpose(1, 2)

    def forward(
        self,
        e_visual: torch.Tensor,
        e_gait: torch.Tensor,
        v_tokens: torch.Tensor,
        g_tokens: torch.Tensor,
    ):
        g_tok = self.g_proj(g_tokens)
        v_tok = v_tokens + self._align_pos(self.v_pos, v_tokens.size(1))
        g_tok = g_tok + self._align_pos(self.g_pos, g_tok.size(1))

        v_attn_out, _ = self.v_to_g_attn(query=v_tok, key=g_tok, value=g_tok, need_weights=False)
        v_res = self.ln_v1(v_tok + v_attn_out)
        v_res = self.ln_v2(v_res + self.ffn_v(v_res))

        g_attn_out, _ = self.g_to_v_attn(query=g_tok, key=v_tok, value=v_tok, need_weights=False)
        g_res = self.ln_g1(g_tok + g_attn_out)
        g_res = self.ln_g2(g_res + self.ffn_g(g_res))

        w_v = torch.softmax(self.pool_v(v_res), dim=1)
        w_g = torch.softmax(self.pool_g(g_res), dim=1)
        v_ctx = (v_res * w_v).sum(dim=1)
        g_ctx = (g_res * w_g).sum(dim=1)

        e_cross = self.cross_proj(torch.cat([v_ctx, g_ctx], dim=-1))
        delta_norm = F.normalize(e_cross, p=2, dim=-1)
        gate = self.max_gate * torch.sigmoid(self.gate_net(torch.cat([e_visual, e_gait, delta_norm], dim=-1)))
        fused_raw = e_visual + gate * delta_norm
        return fused_raw, delta_norm, gate.detach().mean()


class MultimodalTeacher(nn.Module):
    """
    OE3 Multimodal Fusion Network (and frozen OE4 Teacher):
      Combines ViT-Small/16 (OE2 RGB) + GaitGLNet (OE3 silhouettes) on the unit hypersphere
      with normalized residual delta, CosineClassifier, and asymmetric gait dropout.
    """

    def __init__(
        self,
        visual_branch,
        gait_branch,
        fusion_type: str = "cross_attention",
        embed_dim: int = 512,
        num_classes: int = 0,
        p_drop_rgb: float = 0.0,
        p_drop_gait: float = 0.15,
        dropout: float = 0.15,
        max_gate: float = 0.5,
        cosine_scale: float = 16.0,
        init_gate_logit: float = -2.5,
    ):
        super().__init__()
        if fusion_type not in ("concat_mlp", "cross_attention"):
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

        self.visual_branch = visual_branch
        self.gait_branch = gait_branch
        self.fusion_type = fusion_type
        self.embed_dim = int(embed_dim)
        self.num_classes = int(num_classes)
        self.p_drop_rgb = float(p_drop_rgb)
        self.p_drop_gait = float(p_drop_gait)
        self.max_gate = float(max_gate)
        self.cosine_scale = float(cosine_scale)

        if self.p_drop_rgb + self.p_drop_gait >= 1.0:
            raise ValueError("p_drop_rgb + p_drop_gait must be < 1.0")

        if fusion_type == "concat_mlp":
            self.fusion = ConcatMLPFusion(
                embed_dim=embed_dim,
                hidden_dim=embed_dim,
                dropout=dropout,
                max_gate=max_gate,
                init_gate_logit=init_gate_logit,
            )
        else:
            self.fusion = CrossAttentionGatedFusion(
                embed_dim=embed_dim,
                gait_part_dim=gait_branch.part_dim,
                num_heads=4,
                num_g_tokens=int(getattr(gait_branch, "total_bins", 31)),
                dropout=dropout,
                max_gate=max_gate,
                init_gate_logit=init_gate_logit,
            )

        if self.num_classes > 0:
            self.classifier = CosineClassifier(embed_dim, self.num_classes, scale=cosine_scale)
            self.aux_cross_classifier = CosineClassifier(embed_dim, self.num_classes, scale=cosine_scale)
            self.aux_gait_classifier = CosineClassifier(gait_branch.embed_dim, self.num_classes, scale=cosine_scale)
        else:
            self.classifier = None
            self.aux_cross_classifier = None
            self.aux_gait_classifier = None

        self.train_stage = "fusion_only"

    def set_train_stage(self, stage: str):
        if stage not in ("fusion_only", "joint_gait_only", "joint_partial", "frozen"):
            raise ValueError(f"Unknown train_stage: {stage}")
        self.train_stage = stage

        if stage == "frozen":
            for p in self.parameters():
                p.requires_grad_(False)
            return

        for mod in (self.fusion, self.classifier, self.aux_cross_classifier, self.aux_gait_classifier):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)

        if stage == "fusion_only":
            self.visual_branch.set_freeze_stage("frozen")
            self.gait_branch.set_freeze_stage("frozen")
        elif stage == "joint_gait_only":
            self.visual_branch.set_freeze_stage("frozen")
            self.gait_branch.set_freeze_stage("partial")
        elif stage == "joint_partial":
            self.visual_branch.set_freeze_stage("partial")
            self.gait_branch.set_freeze_stage("partial")

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.train_stage == "fusion_only":
            self.visual_branch.eval()
            self.gait_branch.eval()
        elif mode and self.train_stage == "joint_gait_only":
            self.visual_branch.eval()
        return self

    def get_param_groups(self, fusion_lr: float, backbone_lr: float, freeze_visual: bool = False):
        fusion_mods = [self.fusion]
        for mod in (self.classifier, self.aux_cross_classifier, self.aux_gait_classifier):
            if mod is not None:
                fusion_mods.append(mod)

        fusion_params = [p for mod in fusion_mods for p in mod.parameters()]
        backbone_branches = (self.gait_branch,) if freeze_visual else (self.visual_branch, self.gait_branch)
        backbone_params = []
        for branch in backbone_branches:
            for name, p in branch.named_parameters():
                if name.endswith("bottleneck.bias") or name.endswith("bn_global.bias") or name.endswith("bn_parts.bias"):
                    continue
                backbone_params.append(p)

        groups = [{"params": fusion_params, "lr": fusion_lr, "lr_scale": 1.0}]
        if backbone_params:
            groups.insert(
                0,
                {"params": backbone_params, "lr": backbone_lr, "lr_scale": backbone_lr / max(fusion_lr, 1e-12)},
            )
        return groups

    def forward(self, rgb_seq: torch.Tensor, sil_seq: torch.Tensor, return_all: bool = False):
        if self.train_stage == "fusion_only":
            with torch.no_grad():
                vis_out = self.visual_branch.forward_sequence(rgb_seq)
                gait_out = self.gait_branch(sil_seq, return_all=True)
        elif self.train_stage == "joint_gait_only":
            with torch.no_grad():
                vis_out = self.visual_branch.forward_sequence(rgb_seq)
            gait_out = self.gait_branch(sil_seq, return_all=True)
        else:
            vis_out = self.visual_branch.forward_sequence(rgb_seq)
            gait_out = self.gait_branch(sil_seq, return_all=True)

        e_visual = vis_out["e_visual"]
        v_tokens = vis_out["v_tokens"]
        e_gait = gait_out["embedding"]
        g_tokens = gait_out["part_tokens"]

        v_tokens_in = v_tokens
        e_gait_in = e_gait
        g_tokens_in = g_tokens

        if self.training and (self.p_drop_rgb > 0.0 or self.p_drop_gait > 0.0):
            b = e_visual.size(0)
            r = torch.rand(b, device=e_visual.device)
            # Never zero the residual skip e_visual; only attenuate v_tokens in cross-attention if p_drop_rgb > 0
            if self.p_drop_rgb > 0.0:
                keep_v_tok = (r >= self.p_drop_rgb).to(v_tokens.dtype)
                v_tokens_in = v_tokens * keep_v_tok.view(b, 1, 1)
            if self.p_drop_gait > 0.0:
                keep_gait = ((r < self.p_drop_rgb) | (r >= self.p_drop_rgb + self.p_drop_gait)).to(e_gait.dtype)
                e_gait_in = e_gait * keep_gait.unsqueeze(1)
                g_tokens_in = g_tokens * keep_gait.view(b, 1, 1)

        fused_raw, delta_norm, gate_mean = self.fusion(
            e_visual=e_visual,
            e_gait=e_gait_in,
            v_tokens=v_tokens_in,
            g_tokens=g_tokens_in,
        )
        embedding = F.normalize(fused_raw, p=2, dim=-1)

        if not return_all:
            return embedding

        logits = self.classifier(embedding) if self.classifier is not None else None
        aux_cross_logits = self.aux_cross_classifier(delta_norm) if self.aux_cross_classifier is not None else None
        aux_gait_logits = self.aux_gait_classifier(e_gait) if self.aux_gait_classifier is not None else None
        return {
            "fused_raw": fused_raw,
            "delta_norm": delta_norm,
            "embedding": embedding,
            "logits": logits,
            "aux_cross_logits": aux_cross_logits,
            "aux_gait_logits": aux_gait_logits,
            "e_visual": vis_out["e_visual"],
            "e_gait": gait_out["embedding"],
            "gate_mean": gate_mean,
        }
