import pytest
import torch
from torch.utils.data import TensorDataset

from src.utils.config import load_config
from src.models import build_cvae, CVAELoss
from src.data import AugmentedMultimodalDataset, MultimodalSpatialAugmentation
from src.training import generate_synthetic_samples


@pytest.fixture
def config():
    return load_config("configs/config.yaml")


def test_cvae_forward_and_loss(config):
    cvae = build_cvae(config)
    mean = torch.zeros(14)
    std = torch.ones(14)
    criterion = CVAELoss(channel_mean=mean, channel_std=std, sam_weight=0.25, grad_weight=0.20)

    x = torch.randn(4, 14, 32, 32)
    y = torch.randint(0, config["data"]["num_classes"], (4,))

    recon, mu, logvar = cvae(x, y)
    assert recon.shape == x.shape
    assert mu.shape == (4, config["generative_augmentation"]["latent_dim"])
    assert logvar.shape == mu.shape

    loss, comps = criterion(recon, x, mu, logvar, beta=0.002)
    assert torch.isfinite(loss)
    assert all(k in comps for k in ("total", "recon", "grad", "sam", "kl"))


def test_synthetic_generation_and_augmented_dataset(config):
    cvae = build_cvae(config)
    train_x = torch.randn(20, 14, 32, 32)
    train_y = torch.tensor([0] * 15 + [1] * 5, dtype=torch.long)

    test_cfg = dict(config)
    test_cfg["generative_augmentation"] = dict(config["generative_augmentation"])
    test_cfg["generative_augmentation"]["minority_threshold"] = 10
    test_cfg["generative_augmentation"]["synthetic_samples_per_minority_class"] = 4

    syn_x, syn_y = generate_synthetic_samples(
        cvae, train_x, train_y, test_cfg, device=torch.device("cpu")
    )
    assert syn_x.shape == (4, 14, 32, 32)
    assert torch.all(syn_y == 1)

    real_ds = TensorDataset(train_x, train_y)
    aug_ds = AugmentedMultimodalDataset(
        real_dataset=real_ds,
        synthetic_x=syn_x,
        synthetic_y=syn_y,
        synthetic_transform=MultimodalSpatialAugmentation(),
    )
    assert len(aug_ds) == 24
    sample_x, sample_y = aug_ds[22]
    assert sample_x.shape == (14, 32, 32)
    assert sample_y.item() == 1