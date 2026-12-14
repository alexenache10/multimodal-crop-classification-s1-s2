import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.losses import build_criterion
from src.training.metrics import (
    compute_classification_metrics,
    compute_normalized_confusion_matrix,
)
from src.training.plots import plot_training_history, plot_confusion_matrix


class EMA:
    """Maintains an Exponential Moving Average shadow copy of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.model = model
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}
        self.backup: Dict[str, torch.Tensor] = {}

    def update(self) -> None:
        with torch.no_grad():
            for k, v in self.model.state_dict().items():
                if v.is_floating_point():
                    self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
                else:
                    self.shadow[k].copy_(v)

    def apply_shadow(self) -> None:
        self.backup = {k: v.clone().detach() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.shadow)

    def restore(self) -> None:
        self.model.load_state_dict(self.backup)


def get_execution_device(requested_device: str = "cuda") -> torch.device:
    """Selects CUDA if kernel execution succeeds, otherwise falls back to CPU."""
    if requested_device == "cuda" and torch.cuda.is_available():
        try:
            probe_x = torch.zeros((2, 14, 32, 32), device="cuda")
            probe_conv = nn.Conv2d(14, 16, kernel_size=3).to("cuda")
            _ = probe_conv(probe_x)
            return torch.device("cuda")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    ema: Optional[EMA] = None,
) -> Tuple[float, Dict[str, float]]:
    """Runs one training epoch with gradient clipping and optional EMA updates."""
    model.train()
    running_loss = 0.0
    all_targets = []
    all_predictions = []

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        if ema is not None:
            ema.update()

        running_loss += loss.item() * batch_x.size(0)
        preds = logits.argmax(dim=-1)

        all_targets.extend(batch_y.cpu().numpy().tolist())
        all_predictions.extend(preds.cpu().numpy().tolist())

    epoch_loss = running_loss / len(all_targets)
    metrics = compute_classification_metrics(all_targets, all_predictions)
    return epoch_loss, metrics


def predict_tta(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Computes D4 dihedral Test-Time Augmentation averaged probabilities."""
    preds = []
    for k in [0, 1, 2, 3]:
        rot_x = torch.rot90(x, k=k, dims=[-2, -1])
        preds.append(F.softmax(model(rot_x), dim=-1))
        flip_x = torch.flip(rot_x, dims=[-1])
        preds.append(F.softmax(model(flip_x), dim=-1))
    return torch.stack(preds, dim=0).mean(dim=0)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_tta: bool = False,
) -> Tuple[float, Dict[str, float], list, list]:
    """Evaluates the model in inference mode with optional D4 TTA."""
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            if use_tta:
                probs = predict_tta(model, batch_x)
                loss = F.nll_loss(torch.log(torch.clamp(probs, min=1e-7)), batch_y)
                preds = probs.argmax(dim=-1)
            else:
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                preds = logits.argmax(dim=-1)

            running_loss += loss.item() * batch_x.size(0)
            all_targets.extend(batch_y.cpu().numpy().tolist())
            all_predictions.extend(preds.cpu().numpy().tolist())

    eval_loss = running_loss / len(all_targets)
    metrics = compute_classification_metrics(all_targets, all_predictions)
    return eval_loss, metrics, all_targets, all_predictions


def run_training_pipeline(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    config: Dict[str, Any],
    class_names: List[str],
    train_class_counts: Optional[List[int]] = None,
    resume_checkpoint_path: Optional[str] = None,
    artifact_prefix: str = "",
    checkpoint_suffix: str = "",
) -> Dict[str, Any]:
    """Orchestrates training, validation checkpointing, final 2024 testing, and reporting."""
    train_cfg = config.get("training", {})
    proj_cfg = config.get("project", {})

    device = get_execution_device(proj_cfg.get("device", "cuda"))
    model = model.to(device)

    opt_cfg = train_cfg.get("optimizer", {})
    optimizer = AdamW(
        model.parameters(),
        lr=float(opt_cfg.get("lr", 1e-3)),
        weight_decay=float(opt_cfg.get("weight_decay", 1e-3)),
    )

    epochs = int(train_cfg.get("epochs", 100))
    sched_cfg = train_cfg.get("scheduler", {})
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=int(sched_cfg.get("t_max", epochs)),
        eta_min=float(sched_cfg.get("min_lr", 1e-5)),
    )

    if train_class_counts is None:
        train_class_counts = np.bincount(
            [s[2] for s in train_loader.dataset.samples], minlength=len(class_names)
        ).tolist()

    criterion = build_criterion(
        cls_num_list=train_class_counts,
        loss_cfg=train_cfg.get("loss", {}),
        device=device,
    )

    use_ema = train_cfg.get("ema", {}).get("enabled", True)
    ema_decay = float(train_cfg.get("ema", {}).get("decay", 0.992))
    ema = EMA(model, decay=ema_decay) if use_ema else None
    use_tta = train_cfg.get("tta", {}).get("enabled", True)

    start_epoch = 1
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    history: Dict[str, list] = {
        "train_loss": [],
        "train_acc": [],
        "train_f1": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
    }

    if resume_checkpoint_path:
        ckpt = load_checkpoint(
            resume_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        start_epoch = ckpt["epoch"] + 1
        best_val_f1 = ckpt["metrics"].get("macro_f1", -1.0)
        best_epoch = ckpt["epoch"]

    best_checkpoint_path = Path(f"checkpoints/best_model{checkpoint_suffix}.pth")
    last_checkpoint_path = Path(f"checkpoints/last_model{checkpoint_suffix}.pth")

    for epoch in range(start_epoch, epochs + 1):
        tr_loss, tr_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, ema=ema
        )

        if ema is not None:
            ema.apply_shadow()

        val_loss, val_metrics, _, _ = evaluate(
            model, val_loader, criterion, device, use_tta=False
        )

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_metrics["overall_accuracy"])
        history["train_f1"].append(tr_metrics["macro_f1"])
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_metrics["overall_accuracy"])
        history["val_f1"].append(val_metrics["macro_f1"])

        save_checkpoint(
            last_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metrics=val_metrics,
            config=config,
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(
                best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=val_metrics,
                config=config,
            )

        if ema is not None:
            ema.restore()

        scheduler.step()

        if epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Tr Loss: {tr_loss:.4f} - Tr F1: {tr_metrics['macro_f1']*100:.2f}% | "
                f"Val Loss: {val_loss:.4f} - Val F1: {val_metrics['macro_f1']*100:.2f}%"
            )

    load_checkpoint(
        best_checkpoint_path,
        model=model,
        restore_rng=False,
        device=device,
    )
    test_loss, test_metrics, test_targets, test_preds = evaluate(
        model, test_loader, criterion, device, use_tta=use_tta
    )

    curves_path = Path(f"docs/{artifact_prefix}training_curves.png")
    cm_path = Path(f"docs/{artifact_prefix}confusion_matrix.png")
    summary_path = Path(f"docs/{artifact_prefix}metrics_summary.json")

    plot_training_history(
        history,
        test_metrics=test_metrics,
        best_epoch=best_epoch,
        output_path=curves_path,
    )

    cm_norm = compute_normalized_confusion_matrix(test_targets, test_preds, len(class_names))
    cm_title = (
        "Test 2024 Normalized Confusion Matrix (FiLM-ResCVAE Augmented + TTA)"
        if artifact_prefix
        else "Test 2024 Normalized Confusion Matrix (Best Val Checkpoint + TTA)"
    )
    plot_confusion_matrix(
        cm_norm,
        class_names=class_names,
        title=cm_title,
        output_path=cm_path,
    )

    present_classes = set(np.unique(test_targets).tolist())
    per_class_recall = {
        class_names[i]: float(cm_norm[i, i])
        for i in range(len(class_names))
        if i in present_classes
    }

    summary = {
        "architecture": config.get("model", {}).get("architecture", "DualStreamResNet"),
        "generative_augmentation": bool(artifact_prefix),
        "epochs": epochs,
        "lr": float(opt_cfg.get("lr", 1e-3)),
        "batch_size": int(train_cfg.get("batch_size", 128)),
        "weight_decay": float(opt_cfg.get("weight_decay", 1e-3)),
        "best_val_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "per_class_recall_2024": per_class_recall,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "test_targets": test_targets,
        "test_preds": test_preds,
        "per_class_recall_2024": per_class_recall,
        "history": history,
        "best_checkpoint": str(best_checkpoint_path),
    }