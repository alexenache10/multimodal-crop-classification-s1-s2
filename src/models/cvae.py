from typing import Any, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class FiLMResidualBlock(nn.Module):
    """Residual block with Feature-wise Linear Modulation (FiLM) and reflection padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        stride: int = 1,
        upsample: bool = False,
    ):
        super().__init__()
        self.upsample = upsample
        self.stride = stride

        self.norm1 = nn.GroupNorm(_safe_groups(in_channels), in_channels)
        self.act = nn.SiLU(inplace=True)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            padding_mode="reflect",
            bias=False,
        )

        self.norm2 = nn.GroupNorm(_safe_groups(out_channels), out_channels)
        self.film = nn.Linear(cond_dim, out_channels * 2)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            padding_mode="reflect",
            bias=False,
        )

        shortcut_layers = []
        if upsample:
            shortcut_layers.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
        elif stride > 1:
            shortcut_layers.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
        if in_channels != out_channels:
            shortcut_layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False))
        self.shortcut = nn.Sequential(*shortcut_layers) if shortcut_layers else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)

        h = self.act(self.norm1(x))
        if self.upsample:
            h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.conv1(h)

        h = self.norm2(h)
        gamma, beta = self.film(cond).chunk(2, dim=1)
        h = h * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.act(h))

        return h + residual


class ConditionalConvVAE(nn.Module):
    """Residual FiLM-conditioned Convolutional VAE for 14x32x32 multimodal S1+S2 patches."""

    def __init__(
        self,
        in_channels: int = 14,
        num_classes: int = 12,
        latent_dim: int = 96,
        cond_dim: int = 64,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim

        self.class_emb = nn.Sequential(
            nn.Embedding(num_classes, cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(inplace=True),
        )

        self.enc_in = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, padding_mode="reflect"
        )
        self.enc_blocks = nn.ModuleList(
            [
                FiLMResidualBlock(64, 64, cond_dim, stride=1),
                FiLMResidualBlock(64, 128, cond_dim, stride=2),
                FiLMResidualBlock(128, 256, cond_dim, stride=2),
                FiLMResidualBlock(256, 256, cond_dim, stride=2),
            ]
        )
        self.enc_norm = nn.GroupNorm(_safe_groups(256), 256)

        self.flat_dim = 256 * 4 * 4
        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)

        self.fc_decode = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, self.flat_dim),
            nn.SiLU(inplace=True),
        )
        self.dec_blocks = nn.ModuleList(
            [
                FiLMResidualBlock(256, 256, cond_dim, upsample=True),
                FiLMResidualBlock(256, 128, cond_dim, upsample=True),
                FiLMResidualBlock(128, 64, cond_dim, upsample=True),
                FiLMResidualBlock(64, 64, cond_dim, upsample=False),
            ]
        )
        self.dec_out = nn.Sequential(
            nn.GroupNorm(_safe_groups(64), 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, in_channels, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
        )

    def encode(self, x: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes multimodal patches conditioned on crop labels into latent Gaussian parameters."""
        cond = self.class_emb(labels)
        h = self.enc_in(x)
        for block in self.enc_blocks:
            h = block(h, cond)
        h = F.silu(self.enc_norm(h)).flatten(start_dim=1)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-10.0, max=6.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Samples latent vectors using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Decodes latent vectors and class labels into 14x32x32 multimodal patches."""
        cond = self.class_emb(labels)
        h = self.fc_decode(torch.cat([z, cond], dim=1)).view(-1, 256, 4, 4)
        for block in self.dec_blocks:
            h = block(h, cond)
        return self.dec_out(h)

    def forward(
        self, x: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, labels)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, labels)
        return recon, mu, logvar


class CVAELoss(nn.Module):
    """Modality-balanced L1/MSE, spatial gradient, Spectral Angle Mapper (SAM), and beta-KL loss."""

    def __init__(
        self,
        channel_mean: torch.Tensor,
        channel_std: torch.Tensor,
        in_channels_s1: int = 2,
        sam_weight: float = 0.25,
        grad_weight: float = 0.20,
        s1_loss_weight: float = 0.35,
    ):
        super().__init__()
        self.in_channels_s1 = in_channels_s1
        self.sam_weight = sam_weight
        self.grad_weight = grad_weight
        self.s1_loss_weight = s1_loss_weight
        self.register_buffer("s2_mean", channel_mean[in_channels_s1:].view(1, -1, 1, 1).float())
        self.register_buffer("s2_std", channel_std[in_channels_s1:].view(1, -1, 1, 1).float())

    def _spatial_gradient_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_true = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_true = target[:, :, 1:, :] - target[:, :, :-1, :]
        return 0.5 * (F.l1_loss(dx_pred, dx_true) + F.l1_loss(dy_pred, dy_true))

    def forward(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float = 0.002,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_s1, true_s1 = recon[:, : self.in_channels_s1], target[:, : self.in_channels_s1]
        pred_s2, true_s2 = recon[:, self.in_channels_s1 :], target[:, self.in_channels_s1 :]

        loss_s1 = 0.5 * F.mse_loss(pred_s1, true_s1) + 0.5 * F.l1_loss(pred_s1, true_s1)
        loss_s2 = 0.5 * F.mse_loss(pred_s2, true_s2) + 0.5 * F.l1_loss(pred_s2, true_s2)
        recon_loss = self.s1_loss_weight * loss_s1 + (1.0 - self.s1_loss_weight) * loss_s2

        grad_loss = self._spatial_gradient_loss(recon, target)

        pred_s2_raw = torch.clamp(pred_s2 * self.s2_std + self.s2_mean, min=1.0)
        true_s2_raw = torch.clamp(true_s2 * self.s2_std + self.s2_mean, min=1.0)
        cos_sim = F.cosine_similarity(pred_s2_raw, true_s2_raw, dim=1, eps=1e-6)
        sam_loss = torch.acos(torch.clamp(cos_sim, min=-0.999, max=0.999)).mean()

        kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        total_loss = (
            recon_loss
            + self.grad_weight * grad_loss
            + self.sam_weight * sam_loss
            + beta * kl_loss
        )

        components = {
            "total": float(total_loss.item()),
            "recon": float(recon_loss.item()),
            "grad": float(grad_loss.item()),
            "sam": float(sam_loss.item()),
            "kl": float(kl_loss.item()),
        }
        return total_loss, components


def build_cvae(config: Dict[str, Any]) -> ConditionalConvVAE:
    """Instantiates the FiLM Residual ConditionalConvVAE from YAML configuration."""
    data_cfg = config.get("data", {})
    aug_cfg = config.get("generative_augmentation", {})

    in_channels = int(data_cfg.get("in_channels_s1", 2)) + int(data_cfg.get("in_channels_s2", 12))
    return ConditionalConvVAE(
        in_channels=in_channels,
        num_classes=int(data_cfg.get("num_classes", 12)),
        latent_dim=int(aug_cfg.get("latent_dim", 96)),
        cond_dim=int(aug_cfg.get("cond_dim", 64)),
    )