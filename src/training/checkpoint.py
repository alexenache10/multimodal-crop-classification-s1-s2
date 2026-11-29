from pathlib import Path
import random
from typing import Any, Dict, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


def save_checkpoint(
    filepath: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler],
    epoch: int,
    metrics: Dict[str, float],
    config: Dict[str, Any],
) -> Path:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": (
            [s.cpu() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }

    checkpoint = {
        "epoch": epoch,
        "metrics": metrics,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "rng_state": rng_state,
        "config": config,
    }

    torch.save(checkpoint, path)
    return path


def load_checkpoint(
    filepath: str | Path,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[_LRScheduler] = None,
    restore_rng: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path.resolve()}")

    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=target_device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if restore_rng and "rng_state" in checkpoint:
        rng = checkpoint["rng_state"]
        if "python" in rng and rng["python"] is not None:
            random.setstate(rng["python"])
        if "numpy" in rng and rng["numpy"] is not None:
            np.random.set_state(rng["numpy"])
        if "torch_cpu" in rng and rng["torch_cpu"] is not None:
            cpu_rng = rng["torch_cpu"]
            if isinstance(cpu_rng, torch.Tensor):
                cpu_rng = cpu_rng.to(device="cpu", dtype=torch.uint8)
            torch.set_rng_state(cpu_rng)
        if (
            torch.cuda.is_available()
            and "torch_cuda" in rng
            and rng["torch_cuda"] is not None
        ):
            cuda_rng = rng["torch_cuda"]
            if isinstance(cuda_rng, list):
                cuda_rng = [
                    s.to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
                    for s in cuda_rng
                ]
            elif isinstance(cuda_rng, torch.Tensor):
                cuda_rng = cuda_rng.to(device="cpu", dtype=torch.uint8)
            try:
                torch.cuda.set_rng_state_all(cuda_rng)
            except Exception:
                pass

    return checkpoint