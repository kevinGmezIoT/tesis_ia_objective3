import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def _weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find("BatchNorm") != -1 and m.affine:
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0.0)


def _weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


class ViTVisualAdapter(nn.Module):
    """
    Compatible wrapper for OE2 ViTEmbedder checkpoints (ViT-Small/16 IN21k or ViT-Base/16).
    Preserves exact module attribute names (backbone, dropout, embedding_layer, bottleneck, classifier)
    and returns both temporal frame tokens [B, T, 512] and sequence embedding [B, 512].
    """

    def __init__(
        self,
        backbone_name: str = "vit_small_patch16_224",
        pretrained: bool = False,
        embed_dim: int = 512,
        num_classes: int = 0,
        dropout: float = 0.1,
        img_size: tuple[int, int] = (256, 128),
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.embed_dim = int(embed_dim)
        self.img_size = tuple(img_size)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=self.img_size,
        )

        if hasattr(self.backbone, "num_features"):
            self.in_features = int(self.backbone.num_features)
        else:
            h, w = self.img_size
            with torch.no_grad():
                dummy = torch.randn(1, 3, h, w)
                self.in_features = int(self.backbone(dummy).shape[1])

        self.dropout = nn.Dropout(p=dropout)
        self.embedding_layer = nn.Linear(self.in_features, self.embed_dim)
        self.embedding_layer.apply(_weights_init_kaiming)

        self.bottleneck = nn.BatchNorm1d(self.embed_dim)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(_weights_init_kaiming)

        if num_classes is not None and num_classes > 0:
            self.classifier = nn.Linear(self.embed_dim, int(num_classes), bias=False)
            self.classifier.apply(_weights_init_classifier)
        else:
            self.classifier = None

    def load_oe2_checkpoint(self, ckpt_path: str, map_location: str | torch.device = "cpu"):
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)

        # Remove classifier.* if mismatched or unused
        filtered = {}
        current = self.state_dict()
        for k, v in state_dict.items():
            clean_k = k.replace("module.", "", 1) if k.startswith("module.") else k
            if clean_k.startswith("classifier."):
                if clean_k in current and current[clean_k].shape == v.shape:
                    filtered[clean_k] = v
                continue
            filtered[clean_k] = v

        missing, unexpected = self.load_state_dict(filtered, strict=False)
        missing_essential = [k for k in missing if not k.startswith("classifier.")]
        if missing_essential or unexpected:
            raise RuntimeError(
                f"OE2 ViT checkpoint mismatch for {ckpt_path}: "
                f"missing={missing_essential}, unexpected={unexpected}"
            )
        print(f"[ViTVisualAdapter] Loaded OE2 checkpoint cleanly from {ckpt_path} ({len(filtered)} tensors)")
        return ckpt

    def set_freeze_stage(self, stage: str):
        if stage not in ("frozen", "partial", "full"):
            raise ValueError(f"Unknown ViT freeze stage: {stage}")

        if stage == "frozen":
            for p in self.parameters():
                p.requires_grad_(False)
            return

        for p in self.backbone.parameters():
            p.requires_grad_(False)

        if stage == "partial":
            if hasattr(self.backbone, "blocks"):
                blocks = self.backbone.blocks
                start = max(0, len(blocks) - 3)
                for blk in blocks[start:]:
                    for p in blk.parameters():
                        p.requires_grad_(True)
            if hasattr(self.backbone, "norm") and self.backbone.norm is not None:
                for p in self.backbone.norm.parameters():
                    p.requires_grad_(True)
            if hasattr(self.backbone, "fc_norm") and self.backbone.fc_norm is not None:
                for p in self.backbone.fc_norm.parameters():
                    p.requires_grad_(True)
        elif stage == "full":
            for p in self.backbone.parameters():
                p.requires_grad_(True)

        for mod in (self.embedding_layer, self.bottleneck, self.classifier):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
        self.bottleneck.bias.requires_grad_(False)

    def forward_sequence(self, rgb_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        rgb_seq: [B, T, 3, H, W]
        Returns:
          - v_tokens: [B, T, embed_dim] L2-normalized per-frame features
          - e_visual: [B, embed_dim] temporal mean pooled + L2-normalized (matches OE2 TemporalPooling)
          - raw_mean: [B, embed_dim] pre-BN temporal mean
          - bn_mean: [B, embed_dim] post-BN temporal mean (unnormalized)
        """
        b, t, c, h, w = rgb_seq.shape
        x_flat = rgb_seq.view(b * t, c, h, w)
        feats = self.backbone(x_flat)
        raw_flat = self.embedding_layer(self.dropout(feats))
        bn_flat = self.bottleneck(raw_flat)

        raw_seq = raw_flat.view(b, t, self.embed_dim)
        bn_seq = bn_flat.view(b, t, self.embed_dim)

        v_tokens = F.normalize(bn_seq, p=2, dim=-1)
        bn_mean = bn_seq.mean(dim=1)
        e_visual = F.normalize(bn_mean, p=2, dim=-1)
        raw_mean = raw_seq.mean(dim=1)

        return {
            "v_tokens": v_tokens,
            "e_visual": e_visual,
            "raw_mean": raw_mean,
            "bn_mean": bn_mean,
        }
