from models.deepgaitv2 import DeepGaitV2P3DNet
from models.gaitgl import GaitGLNet


def build_gait_model(
    gait_arch: str = "gaitgl",
    part_dim: int = 256,
    embed_dim: int = 512,
    num_classes: int = 0,
    use_bn3d: bool = True,
    dropout: float = 0.1,
    layers=(1, 4, 4, 1),
    channels=(64, 128, 256, 512),
    cosine_scale: float = 16.0,
):
    arch = str(gait_arch or "gaitgl").lower()
    if arch == "gaitgl":
        return GaitGLNet(
            part_dim=part_dim,
            embed_dim=embed_dim,
            num_classes=num_classes,
            use_bn3d=use_bn3d,
            dropout=dropout,
        )
    if arch in ("deepgaitv2_p3d", "deepgaitv2"):
        return DeepGaitV2P3DNet(
            part_dim=part_dim,
            embed_dim=embed_dim,
            num_classes=num_classes,
            layers=layers,
            channels=channels,
            dropout=dropout,
            cosine_scale=cosine_scale,
        )
    raise ValueError(f"Unsupported gait_arch: {gait_arch}")
