import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.amp_compat import amp_autocast


class GeM(nn.Module):
    """Generalized Mean Pooling over width dimension, executed safely in fp32."""

    def __init__(self, p: float = 3.0, eps: float = 1e-4, p_min: float = 1.0, p_max: float = 8.0):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * float(p))
        self.eps = float(eps)
        self.p_min = float(p_min)
        self.p_max = float(p_max)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with amp_autocast("cuda" if x.is_cuda else "cpu", enabled=False):
            x_f = x.float().clamp(min=self.eps)
            p_val = self.p.float().clamp(min=self.p_min, max=self.p_max)
            pooled = F.avg_pool2d(x_f.pow(p_val), (1, x_f.size(-1))).pow(1.0 / p_val)
        return pooled.to(x.dtype)


class TemporalMax(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.max(x, dim=2)[0]


class BasicConv3d(nn.Module):
    def __init__(self, inplanes: int, planes: int, dilation: int = 1, use_bn: bool = True):
        super().__init__()
        self.conv1 = nn.Conv3d(
            inplanes,
            planes,
            kernel_size=(3, 3, 3),
            bias=not use_bn,
            dilation=(dilation, 1, 1),
            padding=(dilation, 1, 1),
        )
        self.bn = nn.BatchNorm3d(planes) if use_bn else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.bn(out)
        return F.leaky_relu(out, negative_slope=0.01, inplace=True)


class LocaltemporalAG(nn.Module):
    def __init__(self, inplanes: int, planes: int, use_bn: bool = True):
        super().__init__()
        self.conv1 = nn.Conv3d(
            inplanes,
            planes,
            kernel_size=(3, 1, 1),
            stride=(3, 1, 1),
            bias=not use_bn,
            padding=(0, 0, 0),
        )
        self.bn = nn.BatchNorm3d(planes) if use_bn else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.bn(out)
        return F.leaky_relu(out, negative_slope=0.01, inplace=True)


class BasicConv3dP(nn.Module):
    """Global-Local Convolutional Layer (GLCL) from GaitGL."""

    def __init__(
        self,
        inplanes: int,
        planes: int,
        kernel: int = 3,
        p: int = 2,
        fm: bool = False,
        use_bn: bool = True,
    ):
        super().__init__()
        self.p = int(p)
        self.fm = bool(fm)
        pad = (kernel - 1) // 2
        self.convdl = nn.Conv3d(
            inplanes,
            planes,
            kernel_size=(kernel, kernel, kernel),
            bias=not use_bn,
            padding=(pad, pad, pad),
        )
        self.convdg = nn.Conv3d(
            inplanes,
            planes,
            kernel_size=(kernel, kernel, kernel),
            bias=not use_bn,
            padding=(pad, pad, pad),
        )
        self.bnl = nn.BatchNorm3d(planes) if use_bn else nn.Identity()
        self.bng = nn.BatchNorm3d(planes) if use_bn else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, h, _ = x.size()
        scale = h // self.p
        parts = []
        for i in range(self.p):
            parts.append(self.convdl(x[:, :, :, i * scale : (i + 1) * scale, :]))
        outl = torch.cat(parts, dim=3)
        outl = F.leaky_relu(self.bnl(outl), negative_slope=0.01, inplace=True)

        outg = F.leaky_relu(self.bng(self.convdg(x)), negative_slope=0.01, inplace=True)
        if not self.fm:
            return outg + outl
        return torch.cat((outg, outl), dim=3)


class GaitGLNet(nn.Module):
    """
    Stabilized GaitGL architecture exposing both:
      - 31 spatial-pyramid part tokens [B, 31, part_dim] (with per-bin BNNeck) for Cross-Attention
      - Compact L2-normalized global gait embedding [B, embed_dim] (512-d) for Re-ID and fusion
    """

    def __init__(
        self,
        part_dim: int = 256,
        embed_dim: int = 512,
        num_classes: int = 0,
        use_bn3d: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.part_dim = int(part_dim)
        self.embed_dim = int(embed_dim)
        self.num_classes = int(num_classes)
        self.bin_numgl = [1, 2, 4, 8, 16]
        self.total_bins = sum(self.bin_numgl)  # 31

        channels = [32, 64, 128, 256]
        self.conv2dlayer1a = BasicConv3d(1, channels[0], use_bn=use_bn3d)
        self.pool2d1 = LocaltemporalAG(channels[0], channels[0], use_bn=use_bn3d)

        self.conv2dlayer2a = BasicConv3dP(channels[0], channels[1], p=2, fm=False, use_bn=use_bn3d)
        self.pool2d2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.conv2dlayer25a_3d = BasicConv3dP(channels[1], channels[2], p=2, fm=False, use_bn=use_bn3d)
        self.conv2dlayer25b_3d = BasicConv3dP(channels[2], channels[2], p=2, fm=False, use_bn=use_bn3d)

        self.conv2dlayer3a_3d = BasicConv3dP(channels[2], channels[3], p=2, fm=False, use_bn=use_bn3d)
        self.conv2dlayer3b_3d = BasicConv3dP(channels[3], channels[3], p=2, fm=True, use_bn=use_bn3d)

        self.fpb3d = TemporalMax()
        self.gem = GeM(p=3.0)

        self.fc_bin = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.total_bins, channels[3], self.part_dim))
        )
        # Independent BNNeck per bin (31 * part_dim) instead of sharing one BN across all 31 heterogeneous parts
        self.bn_parts = nn.BatchNorm1d(self.total_bins * self.part_dim)
        self.bn_parts.bias.requires_grad_(False)

        if self.num_classes > 0:
            self.fc_bin_id = nn.Parameter(
                nn.init.xavier_uniform_(torch.empty(self.total_bins, self.part_dim, self.num_classes))
            )
        else:
            self.fc_bin_id = None

        # Global projection + BNNeck (512-d) via Attention + Mean pooling over the 31 parts
        self.part_attn = nn.Sequential(
            nn.Linear(self.part_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.dropout = nn.Dropout(p=dropout)
        self.global_proj = nn.Linear(self.part_dim * 2, self.embed_dim)
        self.bn_global = nn.BatchNorm1d(self.embed_dim)
        self.bn_global.bias.requires_grad_(False)

        if self.num_classes > 0:
            self.classifier = nn.Linear(self.embed_dim, self.num_classes, bias=False)
            nn.init.normal_(self.classifier.weight, std=0.001)
        else:
            self.classifier = None

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(m, nn.Linear) and m is not self.classifier:
                nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def _backbone_modules(self):
        return (
            self.conv2dlayer1a,
            self.pool2d1,
            self.conv2dlayer2a,
            self.pool2d2,
            self.conv2dlayer25a_3d,
            self.conv2dlayer25b_3d,
            self.conv2dlayer3a_3d,
            self.conv2dlayer3b_3d,
        )

    def _head_modules(self):
        mods = [self.gem, self.bn_parts, self.part_attn, self.global_proj, self.bn_global]
        if self.classifier is not None:
            mods.append(self.classifier)
        return mods

    def set_freeze_stage(self, stage: str):
        """
        Stages:
          - 'head_only': freeze all 3D backbone layers; train fc_bin, BNNecks, attention pool, and classifiers.
          - 'partial': unfreeze upper 3D blocks (conv2dlayer3a_3d, conv2dlayer3b_3d) + heads.
          - 'full': unfreeze everything.
          - 'frozen': freeze everything (for stage-1 multimodal fusion training).
        """
        if stage not in ("head_only", "partial", "full", "frozen"):
            raise ValueError(f"Unknown freeze stage: {stage}")

        if stage == "frozen":
            for p in self.parameters():
                p.requires_grad_(False)
            return

        # Enable heads
        self.fc_bin.requires_grad_(True)
        if self.fc_bin_id is not None:
            self.fc_bin_id.requires_grad_(True)
        for mod in self._head_modules():
            for p in mod.parameters():
                p.requires_grad_(True)

        if stage == "head_only":
            for mod in self._backbone_modules():
                for p in mod.parameters():
                    p.requires_grad_(False)
        elif stage == "partial":
            for mod in self._backbone_modules():
                for p in mod.parameters():
                    p.requires_grad_(False)
            for mod in (self.conv2dlayer3a_3d, self.conv2dlayer3b_3d):
                for p in mod.parameters():
                    p.requires_grad_(True)
        elif stage == "full":
            for mod in self._backbone_modules():
                for p in mod.parameters():
                    p.requires_grad_(True)

        self.bn_parts.bias.requires_grad_(False)
        self.bn_global.bias.requires_grad_(False)

    def get_param_groups(self, base_lr: float, backbone_lr_mult: float = 0.2, include_frozen: bool = True):
        backbone_mods = set(self._backbone_modules())
        backbone_params = []
        head_params = []

        backbone_param_ids = set()
        for mod in backbone_mods:
            for p in mod.parameters():
                backbone_param_ids.add(id(p))
                if include_frozen or p.requires_grad:
                    backbone_params.append(p)

        for name, p in self.named_parameters():
            if id(p) in backbone_param_ids:
                continue
            if name in ("bn_parts.bias", "bn_global.bias"):
                continue
            if include_frozen or p.requires_grad:
                head_params.append(p)

        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": base_lr * backbone_lr_mult, "lr_scale": backbone_lr_mult})
        if head_params:
            groups.append({"params": head_params, "lr": base_lr, "lr_scale": 1.0})
        return groups

    def load_pretrained_weights(self, ckpt_path: str, map_location: str | torch.device = "cpu"):
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        current = self.state_dict()
        loaded_keys = []
        skipped_keys = []
        for k, v in state_dict.items():
            clean_k = k.replace("module.", "", 1) if k.startswith("module.") else k
            if clean_k in current and current[clean_k].shape == v.shape:
                current[clean_k] = v
                loaded_keys.append(clean_k)
            else:
                skipped_keys.append(clean_k)
        self.load_state_dict(current)
        print(
            f"[GaitGLNet] Loaded {len(loaded_keys)}/{len(current)} tensors from {ckpt_path} "
            f"(skipped {len(skipped_keys)}: {skipped_keys[:6]})"
        )
        return loaded_keys, skipped_keys

    def forward(self, x: torch.Tensor, return_all: bool = False):
        if x.dim() == 4:
            x = x.unsqueeze(1)  # [B, 1, T, H, W]

        t = x.size(2)
        if t == 1:
            x = x.repeat(1, 1, 3, 1, 1)
        elif t == 2:
            x = torch.cat((x, x[:, :, 0:1, :, :]), dim=2)

        x2d = self.conv2dlayer1a(x)
        x2d = self.pool2d1(x2d)
        x2d = self.conv2dlayer2a(x2d)
        x2d = self.pool2d2(x2d)

        x2d = self.conv2dlayer25a_3d(x2d)
        x2d = self.conv2dlayer25b_3d(x2d)

        x2d = self.conv2dlayer3a_3d(x2d)
        x2d = self.conv2dlayer3b_3d(x2d)

        feat_map = self.fpb3d(x2d)  # [B, 256, 64, 22]
        n, c2d, _, _ = feat_map.size()

        bins_feat = []
        for num_bin in self.bin_numgl:
            z = feat_map.view(n, c2d, num_bin, -1).contiguous()
            z_gem = self.gem(z).squeeze(-1)  # [B, 256, num_bin]
            bins_feat.append(z_gem)

        # [B, 256, 31] -> [31, B, 256]
        bins_cat = torch.cat(bins_feat, dim=2).permute(2, 0, 1).contiguous()
        part_raw = torch.bmm(bins_cat, self.fc_bin).permute(1, 0, 2).contiguous()  # [B, 31, part_dim]

        part_bn = self.bn_parts(part_raw.reshape(n, self.total_bins * self.part_dim)).view(
            n, self.total_bins, self.part_dim
        )

        part_logits = None
        if self.fc_bin_id is not None:
            part_logits = torch.einsum("nbd,bdc->nbc", part_bn, self.fc_bin_id)

        # Attention + Mean pooling over the 31 parts -> compact global 512-d descriptor
        attn_weights = torch.softmax(self.part_attn(part_bn), dim=1)  # [B, 31, 1]
        attn_pool = (part_bn * attn_weights).sum(dim=1)  # [B, part_dim]
        mean_pool = part_bn.mean(dim=1)  # [B, part_dim]
        combined = torch.cat([attn_pool, mean_pool], dim=1)  # [B, 2 * part_dim]

        global_raw = self.global_proj(self.dropout(combined))
        global_bn = self.bn_global(global_raw)
        embedding = F.normalize(global_bn, p=2, dim=-1)

        global_logits = self.classifier(global_bn) if self.classifier is not None else None

        if return_all:
            return {
                "part_raw": part_raw,
                "part_bn": part_bn,
                "part_tokens": F.normalize(part_bn, p=2, dim=-1),
                "part_logits": part_logits,
                "global_raw": global_raw,
                "global_bn": global_bn,
                "global_logits": global_logits,
                "embedding": embedding,
            }

        return embedding
