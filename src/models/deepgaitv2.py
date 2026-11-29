import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock2D(nn.Module):
    """2D residual block operating on 5D sequence tensors [B, C, T, H, W] (temporal stride = 1)."""

    def __init__(self, inplanes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(
            inplanes,
            planes,
            kernel_size=(1, 3, 3),
            stride=(1, stride, stride),
            padding=(0, 1, 1),
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(
            planes,
            planes,
            kernel_size=(1, 3, 3),
            stride=(1, 1, 1),
            padding=(0, 1, 1),
            bias=False,
        )
        self.bn2 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv3d(
                    inplanes,
                    planes,
                    kernel_size=(1, 1, 1),
                    stride=(1, stride, stride),
                    bias=False,
                ),
                nn.BatchNorm3d(planes),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class BasicBlockP3D(nn.Module):
    """
    Pseudo-3D residual block faithful to OpenGait DeepGaitV2-P3D:
      - Decoupled spatial (1x3x3) + temporal (3x1x1) filtering
      - Strictly temporal stride = 1 to preserve full temporal resolution on short clips
    """

    def __init__(self, inplanes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1_s = nn.Conv3d(
            inplanes,
            planes,
            kernel_size=(1, 3, 3),
            stride=(1, stride, stride),
            padding=(0, 1, 1),
            bias=False,
        )
        self.bn1_s = nn.BatchNorm3d(planes)
        self.conv1_t = nn.Conv3d(
            planes,
            planes,
            kernel_size=(3, 1, 1),
            stride=(1, 1, 1),
            padding=(1, 0, 0),
            bias=False,
        )
        self.bn1_t = nn.BatchNorm3d(planes)

        self.conv2_s = nn.Conv3d(
            planes,
            planes,
            kernel_size=(1, 3, 3),
            stride=(1, 1, 1),
            padding=(0, 1, 1),
            bias=False,
        )
        self.bn2_s = nn.BatchNorm3d(planes)
        self.conv2_t = nn.Conv3d(
            planes,
            planes,
            kernel_size=(3, 1, 1),
            stride=(1, 1, 1),
            padding=(1, 0, 0),
            bias=False,
        )
        self.bn2_t = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv3d(
                    inplanes,
                    planes,
                    kernel_size=(1, 1, 1),
                    stride=(1, stride, stride),
                    bias=False,
                ),
                nn.BatchNorm3d(planes),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1_s(self.conv1_s(x)))
        out = self.relu(self.bn1_t(self.conv1_t(out)))
        out = self.relu(self.bn2_s(self.conv2_s(out)))
        out = self.bn2_t(self.conv2_t(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class DeepGaitV2P3DNet(nn.Module):
    """
    DeepGaitV2-P3D (OpenGait, Fan et al.) adapted with the exact OE3 gait-branch interface:
      - Stem (layer0) + 4 residual stages: layers=(1, 4, 4, 1), channels=(64, 128, 256, 512), strides=(1, 2, 2, 1)
      - Stage 1 uses BasicBlock2D; Stages 2-4 use BasicBlockP3D (temporal stride = 1 everywhere)
      - TemporalMax pooling -> HPP(16) (max + mean along width) -> 16 per-part SeparateFCs + BNNeck(256)
      - Order-preserving global projection Linear(16*256 -> 512) + BNNeck(512) -> L2-normalized embedding [B, 512]
      - Cosine-scaled classifiers (scale=16.0) matching OpenGait SeparateBNNecks
    """

    def __init__(
        self,
        part_dim: int = 256,
        embed_dim: int = 512,
        num_classes: int = 0,
        layers: tuple[int, int, int, int] | list[int] = (1, 4, 4, 1),
        channels: tuple[int, int, int, int] | list[int] = (64, 128, 256, 512),
        dropout: float = 0.1,
        cosine_scale: float = 16.0,
    ):
        super().__init__()
        self.part_dim = int(part_dim)
        self.embed_dim = int(embed_dim)
        self.num_classes = int(num_classes)
        self.layers_cfg = tuple(int(v) for v in layers)
        self.channels_cfg = tuple(int(v) for v in channels)
        self.cosine_scale = float(cosine_scale)
        self.bin_num = [16]
        self.total_bins = sum(self.bin_num)  # 16 horizontal body parts

        c1, c2, c3, c4 = self.channels_cfg
        l1, l2, l3, l4 = self.layers_cfg

        self.layer0 = nn.Sequential(
            nn.Conv3d(1, c1, kernel_size=(1, 3, 3), stride=(1, 1, 1), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(c1),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_stage(BasicBlock2D, c1, c1, l1, stride=1)
        self.layer2 = self._make_stage(BasicBlockP3D, c1, c2, l2, stride=2)
        self.layer3 = self._make_stage(BasicBlockP3D, c2, c3, l3, stride=2)
        self.layer4 = self._make_stage(BasicBlockP3D, c3, c4, l4, stride=1)

        self.fc_bin = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.total_bins, c4, self.part_dim))
        )
        self.bn_parts = nn.BatchNorm1d(self.total_bins * self.part_dim)
        self.bn_parts.bias.requires_grad_(False)

        if self.num_classes > 0:
            self.fc_bin_id = nn.Parameter(
                nn.init.xavier_uniform_(torch.empty(self.total_bins, self.part_dim, self.num_classes))
            )
        else:
            self.fc_bin_id = None

        # Order-preserving projection from flattened 16*256 parts to compact 512-d global embedding
        self.dropout = nn.Dropout(p=dropout)
        self.global_proj = nn.Linear(self.total_bins * self.part_dim, self.embed_dim, bias=False)
        self.bn_global = nn.BatchNorm1d(self.embed_dim)
        self.bn_global.bias.requires_grad_(False)

        if self.num_classes > 0:
            self.classifier = nn.Linear(self.embed_dim, self.num_classes, bias=False)
            nn.init.xavier_uniform_(self.classifier.weight)
        else:
            self.classifier = None

        self._init_weights()

    @staticmethod
    def _make_stage(block_cls, inplanes: int, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        blocks = [block_cls(inplanes, planes, stride=stride)]
        for _ in range(1, num_blocks):
            blocks.append(block_cls(planes, planes, stride=1))
        return nn.Sequential(*blocks)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear) and m is not self.classifier:
                nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def _backbone_modules(self):
        return (self.layer0, self.layer1, self.layer2, self.layer3, self.layer4)

    def _head_modules(self):
        mods = [self.bn_parts, self.global_proj, self.bn_global]
        if self.classifier is not None:
            mods.append(self.classifier)
        return mods

    def set_freeze_stage(self, stage: str):
        if stage not in ("head_only", "partial", "full", "frozen"):
            raise ValueError(f"Unknown freeze stage: {stage}")

        if stage == "frozen":
            for p in self.parameters():
                p.requires_grad_(False)
            return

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
            for p in self.layer4.parameters():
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
            f"[DeepGaitV2P3DNet] Loaded {len(loaded_keys)}/{len(current)} tensors from {ckpt_path} "
            f"(skipped {len(skipped_keys)}: {skipped_keys[:6]})"
        )
        return loaded_keys, skipped_keys

    def forward(self, x: torch.Tensor, return_all: bool = False):
        if x.dim() == 4:
            x = x.unsqueeze(1)  # [B, 1, T, H, W]

        feat = self.layer0(x)
        feat = self.layer1(feat)
        feat = self.layer2(feat)
        feat = self.layer3(feat)
        feat = self.layer4(feat)  # [B, 512, T, 16, 11]

        # Temporal Max Pooling -> [B, 512, H', W']
        feat_map = torch.max(feat, dim=2)[0]
        n, c, h, _ = feat_map.size()

        # Horizontal Pooling Pyramid (HPP): max + mean along width
        bins_feat = []
        for num_bin in self.bin_num:
            if h != num_bin:
                z_bin = F.adaptive_max_pool2d(feat_map, (num_bin, feat_map.size(-1)))
            else:
                z_bin = feat_map
            z_max = z_bin.max(dim=-1)[0]
            z_avg = z_bin.mean(dim=-1)
            bins_feat.append(z_max + z_avg)  # [B, C, num_bin]

        # [B, C, 16] -> [16, B, C]
        bins_cat = torch.cat(bins_feat, dim=2).permute(2, 0, 1).contiguous()
        part_raw = torch.bmm(bins_cat, self.fc_bin).permute(1, 0, 2).contiguous()  # [B, 16, part_dim]

        part_bn_flat = self.bn_parts(part_raw.reshape(n, self.total_bins * self.part_dim))
        part_bn = part_bn_flat.view(n, self.total_bins, self.part_dim)
        part_tokens = F.normalize(part_bn, p=2, dim=-1)

        part_logits = None
        if self.fc_bin_id is not None:
            w_norm = F.normalize(self.fc_bin_id, p=2, dim=1)
            part_logits = self.cosine_scale * torch.einsum("nbd,bdc->nbc", part_tokens, w_norm)

        # Order-preserving global projection to 512-d
        global_raw = self.global_proj(self.dropout(part_bn_flat))
        global_bn = self.bn_global(global_raw)
        embedding = F.normalize(global_bn, p=2, dim=-1)

        global_logits = None
        if self.classifier is not None:
            w_g = F.normalize(self.classifier.weight, p=2, dim=-1)
            global_logits = self.cosine_scale * F.linear(embedding, w_g)

        if return_all:
            part_concat_emb = F.normalize(part_tokens.reshape(n, -1), p=2, dim=-1)
            return {
                "part_raw": part_raw,
                "part_bn": part_bn,
                "part_tokens": part_tokens,
                "part_logits": part_logits,
                "global_raw": global_raw,
                "global_bn": global_bn,
                "global_logits": global_logits,
                "embedding": embedding,
                "part_concat_embedding": part_concat_emb,
            }

        return embedding
