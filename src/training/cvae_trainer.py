from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from src.data.dataset import DACIA5MultimodalDataset
from src.data.transforms import MultimodalNormalize
from src.models.cvae import ConditionalConvVAE, CVAELoss, build_cvae
from src.training.plots import (
    plot_cvae_training,
    plot_real_vs_synthetic_patches,
    plot_class_distribution,
)


def _apply_gpu_d4_augmentation(x: torch.Tensor) -> torch.Tensor:
    """Applies random D4 spatial flips and 90-degree rotations to a batch on GPU."""
    if torch.rand(1).item() > 0.5:
        x = torch.flip(x, dims=[-1])
    if torch.rand(1).item() > 0.5:
        x = torch.flip(x, dims=[-2])
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        x = torch.rot90(x, k=k, dims=[-2, -1])
    return x


def _preload_clean_training_tensors(
    train_samples: list,
    mean: torch.Tensor,
    std: torch.Tensor,
    num_workers: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loads and Z-score normalizes training patches once into RAM."""
    clean_ds = DACIA5MultimodalDataset(
        train_samples,
        transform=MultimodalNormalize(mean=mean, std=std),
    )
    loader = DataLoader(
        clean_ds,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    xs, ys = [], []
    for bx, by in loader:
        xs.append(bx)
        ys.append(by)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def train_cvae(
    cvae: ConditionalConvVAE,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    config: Dict[str, Any],
    device: torch.device,
) -> Dict[str, List[float]]:
    """Trains the FiLM Residual cVAE strictly on the training split."""
    aug_cfg = config.get("generative_augmentation", {})
    data_cfg = config.get("data", {})

    epochs = int(aug_cfg.get("epochs", 200))
    batch_size = int(aug_cfg.get("batch_size", 128))
    lr = float(aug_cfg.get("lr", 8e-4))
    weight_decay = float(aug_cfg.get("weight_decay", 1e-4))
    beta_max = float(aug_cfg.get("beta_max", 0.002))
    kl_warmup = max(int(aug_cfg.get("kl_warmup_epochs", 50)), 1)
    sam_weight = float(aug_cfg.get("sam_weight", 0.25))
    grad_weight = float(aug_cfg.get("grad_weight", 0.20))
    s1_loss_weight = float(aug_cfg.get("s1_loss_weight", 0.35))

    dataset = TensorDataset(train_x, train_y)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )

    cvae = cvae.to(device)
    criterion = CVAELoss(
        channel_mean=mean,
        channel_std=std,
        in_channels_s1=int(data_cfg.get("in_channels_s1", 2)),
        sam_weight=sam_weight,
        grad_weight=grad_weight,
        s1_loss_weight=s1_loss_weight,
    ).to(device)

    optimizer = AdamW(cvae.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history: Dict[str, List[float]] = {
        "total": [],
        "recon": [],
        "grad": [],
        "sam": [],
        "kl": [],
    }

    for epoch in range(1, epochs + 1):
        cvae.train()
        beta = beta_max * min(1.0, epoch / kl_warmup)

        sums = {"total": 0.0, "recon": 0.0, "grad": 0.0, "sam": 0.0, "kl": 0.0}
        n_seen = 0

        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            bx = _apply_gpu_d4_augmentation(bx)

            optimizer.zero_grad()
            recon, mu, logvar = cvae(bx, by)
            loss, comps = criterion(recon, bx, mu, logvar, beta=beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cvae.parameters(), max_norm=2.0)
            optimizer.step()

            bs = bx.size(0)
            for k in sums:
                sums[k] += comps[k] * bs
            n_seen += bs

        scheduler.step()

        for k in history:
            history[k].append(sums[k] / max(n_seen, 1))

        if epoch % 25 == 0 or epoch == epochs:
            print(
                f"cVAE Epoch {epoch:03d}/{epochs:03d} | "
                f"Total: {history['total'][-1]:.4f} | "
                f"Recon: {history['recon'][-1]:.4f} | "
                f"Grad: {history['grad'][-1]:.4f} | "
                f"SAM: {history['sam'][-1]:.4f} rad | "
                f"KL: {history['kl'][-1]:.4f}"
            )

    ckpt_path = Path("checkpoints/cvae_model.pth")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": cvae.state_dict(), "config": config}, ckpt_path)

    return history


def generate_synthetic_samples(
    cvae: ConditionalConvVAE,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    config: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Synthesizes minority patches via local k-NN latent interpolation and posterior sampling."""
    aug_cfg = config.get("generative_augmentation", {})
    num_classes = int(config.get("data", {}).get("num_classes", 12))
    minority_threshold = int(aug_cfg.get("minority_threshold", 450))
    max_per_class = int(aug_cfg.get("synthetic_samples_per_minority_class", 200))
    temperature = float(aug_cfg.get("sampling_temperature", 0.50))
    knn_k = int(aug_cfg.get("knn_neighbors", 5))

    cvae.eval()
    mus, stds = [], []
    with torch.no_grad():
        for start in range(0, len(train_x), 256):
            bx = train_x[start : start + 256].to(device)
            by = train_y[start : start + 256].to(device)
            mu, logvar = cvae.encode(bx, by)
            mus.append(mu.cpu())
            stds.append(torch.exp(0.5 * logvar).cpu())
    all_mu = torch.cat(mus, dim=0)
    all_std = torch.cat(stds, dim=0)

    syn_xs, syn_ys = [], []
    with torch.no_grad():
        for cls_idx in range(num_classes):
            mask = train_y == cls_idx
            count = int(mask.sum().item())
            if count == 0 or count >= minority_threshold:
                continue

            n_gen = min(max_per_class, minority_threshold - count)
            cls_mu = all_mu[mask]
            cls_std = torch.clamp(all_std[mask], min=0.05, max=1.0)

            anchors = torch.randint(0, count, (n_gen,))
            if count > 1:
                k_eff = min(knn_k, count - 1)
                dists = torch.cdist(cls_mu, cls_mu)
                dists.fill_diagonal_(float("inf"))
                nn_idx = dists.topk(k_eff, largest=False).indices
                nbr_pick = torch.randint(0, k_eff, (n_gen,))
                neighbors = nn_idx[anchors, nbr_pick]
                lam = torch.empty((n_gen, 1)).uniform_(0.35, 0.85)
                z_base = lam * cls_mu[anchors] + (1.0 - lam) * cls_mu[neighbors]
            else:
                z_base = cls_mu[anchors]

            z_all = z_base + temperature * cls_std[anchors] * torch.randn_like(z_base)
            labels_all = torch.full((n_gen,), cls_idx, dtype=torch.long)

            cls_generated = []
            for start in range(0, n_gen, 256):
                z_b = z_all[start : start + 256].to(device)
                l_b = labels_all[start : start + 256].to(device)
                dec = cvae.decode(z_b, l_b).cpu()
                cls_generated.append(torch.clamp(dec, min=-5.0, max=5.0))

            syn_xs.append(torch.cat(cls_generated, dim=0))
            syn_ys.append(labels_all)

    if not syn_xs:
        empty_x = torch.empty((0, cvae.in_channels, 32, 32), dtype=torch.float32)
        empty_y = torch.empty((0,), dtype=torch.long)
        return empty_x, empty_y

    return torch.cat(syn_xs, dim=0), torch.cat(syn_ys, dim=0)


def run_cvae_pipeline(
    train_samples: Optional[list],
    mean: torch.Tensor,
    std: torch.Tensor,
    class_names: List[str],
    config: Dict[str, Any],
    device: torch.device,
    train_x: Optional[torch.Tensor] = None,
    train_y: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, List[int], Dict[str, List[float]]]:
    """Executes FiLM-cVAE training, k-NN minority synthesis, and diagnostic plotting."""
    if train_x is None or train_y is None:
        num_workers = int(config.get("training", {}).get("num_workers", 4))
        train_x, train_y = _preload_clean_training_tensors(
            train_samples, mean=mean, std=std, num_workers=num_workers
        )

    cvae = build_cvae(config)
    cvae_history = train_cvae(cvae, train_x, train_y, mean, std, config, device)

    syn_x, syn_y = generate_synthetic_samples(cvae, train_x, train_y, config, device)

    syn_cache = Path("data/processed/cvae_synthetic.pt")
    syn_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"syn_x": syn_x, "syn_y": syn_y}, syn_cache)

    num_classes = len(class_names)
    real_counts = np.bincount(train_y.numpy(), minlength=num_classes).tolist()
    syn_counts = np.bincount(syn_y.numpy(), minlength=num_classes).tolist()
    augmented_counts = [r + s for r, s in zip(real_counts, syn_counts)]

    plot_cvae_training(cvae_history, output_path="docs/cvae_training_curves.png")
    plot_real_vs_synthetic_patches(
        train_x,
        train_y,
        syn_x,
        syn_y,
        mean=mean,
        std=std,
        class_names=class_names,
        output_path="docs/cvae_samples_comparison.png",
    )
    plot_class_distribution(
        real_counts=real_counts,
        augmented_counts=augmented_counts,
        class_names=class_names,
        output_path="docs/class_distribution_augmentation.png",
    )

    return syn_x, syn_y, augmented_counts, cvae_history