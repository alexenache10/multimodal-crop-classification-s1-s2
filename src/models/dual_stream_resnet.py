from typing import List, Optional
import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention module."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced_channels = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        weights = self.fc(x).view(b, c, 1, 1)
        return x * weights


class SEResidualBlock(nn.Module):
    """Residual block with two 3x3 convolutions and Squeeze-and-Excitation attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        reduction: int = 16,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock(out_channels, reduction=reduction)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += residual
        return self.relu(out)


class StreamEncoder(nn.Module):
    """Modality-specific residual encoder compressing 32x32 patches to 8x8 feature maps."""

    def __init__(self, in_channels: int, stage_channels: List[int], reduction: int = 16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                stage_channels[0],
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(stage_channels[0]),
            nn.ReLU(inplace=True),
        )

        stages = []
        in_c = stage_channels[0]
        for idx, out_c in enumerate(stage_channels):
            stride = 1 if idx == 0 else 2
            stages.append(SEResidualBlock(in_c, out_c, stride=stride, reduction=reduction))
            stages.append(SEResidualBlock(out_c, out_c, stride=1, reduction=reduction))
            in_c = out_c

        self.body = nn.Sequential(*stages)
        self.out_channels = stage_channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(self.stem(x))


class GatedCrossModalFusion(nn.Module):
    """Adaptive gated weighting followed by 1x1 pointwise cross-modal fusion."""

    def __init__(self, s1_channels: int, s2_channels: int, fusion_dim: int):
        super().__init__()
        concat_channels = s1_channels + s2_channels
        self.gate = nn.Sequential(
            nn.Conv2d(concat_channels, concat_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(concat_channels, fusion_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fusion_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat_s1: torch.Tensor, feat_s2: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([feat_s1, feat_s2], dim=1)
        gated = concat * self.gate(concat)
        return self.fuse(gated)


class DualStreamResNet(nn.Module):
    """Dual-stream SE-ResNet fusing Sentinel-1 SAR and Sentinel-2 MSI patches."""

    def __init__(
        self,
        in_channels_s1: int = 2,
        in_channels_s2: int = 12,
        s1_channels: List[int] = [32, 64, 128],
        s2_channels: List[int] = [64, 128, 256],
        fusion_dim: int = 256,
        num_classes: int = 12,
        dropout: float = 0.3,
        se_reduction: int = 16,
        modality_dropout: float = 0.15,
    ):
        super().__init__()
        self.in_channels_s1 = in_channels_s1
        self.in_channels_s2 = in_channels_s2
        self.modality_dropout = modality_dropout

        self.s1_stream = StreamEncoder(in_channels_s1, s1_channels, reduction=se_reduction)
        self.s2_stream = StreamEncoder(in_channels_s2, s2_channels, reduction=se_reduction)

        self.fusion = GatedCrossModalFusion(
            s1_channels=self.s1_stream.out_channels,
            s2_channels=self.s2_stream.out_channels,
            fusion_dim=fusion_dim,
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        x_s2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x_s2 is None:
            x_s1 = x[:, : self.in_channels_s1, :, :]
            x_s2 = x[:, self.in_channels_s1 :, :, :]
        else:
            x_s1 = x

        feat_s1 = self.s1_stream(x_s1)
        feat_s2 = self.s2_stream(x_s2)

        if self.training and self.modality_dropout > 0.0:
            batch_size = x_s1.size(0)
            rand = torch.rand(batch_size, 1, 1, 1, device=x_s1.device)
            half_p = self.modality_dropout * 0.5
            drop_s1 = (rand < half_p).to(feat_s1.dtype)
            drop_s2 = ((rand >= half_p) & (rand < self.modality_dropout)).to(feat_s2.dtype)
            feat_s1 = feat_s1 * (1.0 - drop_s1)
            feat_s2 = feat_s2 * (1.0 - drop_s2)

        fused = self.fusion(feat_s1, feat_s2)
        pooled = self.pool(fused).flatten(start_dim=1)
        return self.classifier(pooled)