from pathlib import Path
from typing import Callable, Dict, Optional, Tuple
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data.dataset import DACIA5MultimodalDataset
from src.data.transforms import MultimodalNormalize


class InMemoryMultimodalDataset(Dataset):
    """RAM-backed dataset of pre-normalized multimodal patches with on-the-fly transforms."""

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        self.x = x.detach().cpu().float()
        self.y = y.detach().cpu().long()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tensor = self.x[idx].clone()
        if self.transform is not None:
            tensor = self.transform(tensor)
        return tensor, self.y[idx]


class AugmentedMultimodalDataset(Dataset):
    """Combines real training patches with pre-normalized synthetic patches from a generative model."""

    def __init__(
        self,
        real_dataset: Dataset,
        synthetic_x: torch.Tensor,
        synthetic_y: torch.Tensor,
        synthetic_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        self.real_dataset = real_dataset
        self.synthetic_x = synthetic_x.detach().cpu().float()
        self.synthetic_y = synthetic_y.detach().cpu().long()
        self.synthetic_transform = synthetic_transform

    def __len__(self) -> int:
        return len(self.real_dataset) + len(self.synthetic_y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        real_len = len(self.real_dataset)
        if idx < real_len:
            return self.real_dataset[idx]

        syn_idx = idx - real_len
        x = self.synthetic_x[syn_idx].clone()
        y = self.synthetic_y[syn_idx]
        if self.synthetic_transform is not None:
            x = self.synthetic_transform(x)
        return x, y


def _load_split_to_ram(
    samples: list,
    mean: torch.Tensor,
    std: torch.Tensor,
    desc: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ds = DACIA5MultimodalDataset(samples, transform=MultimodalNormalize(mean=mean, std=std))
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=False)
    xs, ys = [], []
    for bx, by in tqdm(loader, desc=desc):
        xs.append(bx)
        ys.append(by)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def preload_normalized_splits(
    train_samples: list,
    val_samples: list,
    test_samples: list,
    mean: torch.Tensor,
    std: torch.Tensor,
    cache_path: Path = Path("data/processed/dacia5_tensors_cache.pt"),
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Loads or caches Z-score normalized train/val/test tensors in RAM to remove disk I/O."""
    if cache_path.is_file():
        cached = torch.load(cache_path, weights_only=True)
        if (
            len(cached["train_y"]) == len(train_samples)
            and len(cached["val_y"]) == len(val_samples)
            and len(cached["test_y"]) == len(test_samples)
        ):
            return {
                "train": (cached["train_x"], cached["train_y"]),
                "val": (cached["val_x"], cached["val_y"]),
                "test": (cached["test_x"], cached["test_y"]),
            }

    train_x, train_y = _load_split_to_ram(train_samples, mean, std, desc="Caching train split")
    val_x, val_y = _load_split_to_ram(val_samples, mean, std, desc="Caching val split")
    test_x, test_y = _load_split_to_ram(test_samples, mean, std, desc="Caching test split")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "train_x": train_x,
            "train_y": train_y,
            "val_x": val_x,
            "val_y": val_y,
            "test_x": test_x,
            "test_y": test_y,
        },
        cache_path,
    )

    return {
        "train": (train_x, train_y),
        "val": (val_x, val_y),
        "test": (test_x, test_y),
    }