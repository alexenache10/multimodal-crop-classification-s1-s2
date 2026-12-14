from typing import Any, Dict
import torch.nn as nn

from src.models.dual_stream_resnet import (
    DualStreamResNet,
    GatedCrossModalFusion,
    SEBlock,
    SEResidualBlock,
    StreamEncoder,
)
from src.models.cvae import ConditionalConvVAE, CVAELoss, build_cvae


def build_model(config: Dict[str, Any]) -> nn.Module:
    """Instantiates the DualStreamResNet architecture from YAML configuration."""
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})

    return DualStreamResNet(
        in_channels_s1=int(data_cfg.get("in_channels_s1", 2)),
        in_channels_s2=int(data_cfg.get("in_channels_s2", 12)),
        s1_channels=list(model_cfg.get("s1_channels", [32, 64, 128])),
        s2_channels=list(model_cfg.get("s2_channels", [64, 128, 256])),
        fusion_dim=int(model_cfg.get("fusion_dim", 256)),
        num_classes=int(data_cfg.get("num_classes", 12)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        se_reduction=int(model_cfg.get("se_reduction", 16)),
        modality_dropout=float(model_cfg.get("modality_dropout", 0.15)),
    )


__all__ = [
    "DualStreamResNet",
    "GatedCrossModalFusion",
    "SEBlock",
    "SEResidualBlock",
    "StreamEncoder",
    "build_model",
    "ConditionalConvVAE",
    "CVAELoss",
    "build_cvae",
]