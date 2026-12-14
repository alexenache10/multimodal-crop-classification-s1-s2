import copy
import csv
import itertools
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from src.models import build_model
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.losses import build_criterion
from src.training.metrics import compute_normalized_confusion_matrix
from src.training.plots import (
    plot_confusion_matrix,
    plot_hpo_heatmaps,
    plot_hpo_results,
    plot_training_history,
)
from src.training.trainer import EMA, evaluate, train_epoch
from src.utils.seed import set_seed


def run_hyperparameter_search(
    train_dataset: Dataset,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_counts: List[int],
    class_names: List[str],
    config: Dict[str, Any],
    device: torch.device,
    controlled_result: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Runs full grid search with per-trial best-val checkpointing and post-hoc Test 2024 evaluation."""
    hpo_cfg = config.get("hpo", {})
    train_cfg = config.get("training", {})
    seed = int(config.get("project", {}).get("seed", 42))

    trial_epochs = int(hpo_cfg.get("trial_epochs", train_cfg.get("epochs", 100)))
    lrs = [float(x) for x in hpo_cfg.get("learning_rates", [1e-4, 3e-4, 1e-3, 5e-3])]
    batch_sizes = [int(x) for x in hpo_cfg.get("batch_sizes", [32, 64, 128])]
    weight_decays = [float(x) for x in hpo_cfg.get("weight_decays", [1e-3])]
    num_workers = int(train_cfg.get("num_workers", 0))
    use_tta = bool(train_cfg.get("tta", {}).get("enabled", True))
    use_ema = bool(train_cfg.get("ema", {}).get("enabled", True))
    ema_decay = float(train_cfg.get("ema", {}).get("decay", 0.992))
    min_lr = float(train_cfg.get("scheduler", {}).get("min_lr", 1e-5))

    default_lr = float(train_cfg.get("optimizer", {}).get("lr", 1e-3))
    default_bs = int(train_cfg.get("batch_size", 128))
    default_wd = float(train_cfg.get("optimizer", {}).get("weight_decay", 1e-3))
    default_epochs = int(train_cfg.get("epochs", 100))

    grid = list(itertools.product(lrs, batch_sizes, weight_decays))
    trials: List[Dict[str, Any]] = []

    best_val_score = -1.0
    best_val_trial: Dict[str, Any] = {}
    best_val_bundle: Dict[str, Any] = {}

    tmp_trial_ckpt = Path("checkpoints/_tmp_hpo_trial.pth")
    best_hpo_ckpt = Path("checkpoints/best_model_hpo.pth")

    print("=" * 75)
    print(
        f"Stage 3: Full Grid Search ({len(grid)} combinations x {trial_epochs} epochs) "
        f"| Selection: Val Macro-F1 | Post-hoc: Test 2024"
    )
    print("=" * 75)

    for idx, (lr, bs, wd) in enumerate(grid, start=1):
        matches_controlled = (
            controlled_result is not None
            and abs(lr - default_lr) < 1e-12
            and bs == default_bs
            and abs(wd - default_wd) < 1e-12
            and trial_epochs == default_epochs
        )

        if matches_controlled:
            trial_best_f1 = controlled_result["best_val_f1"]
            trial_best_loss = controlled_result["best_val_loss"]
            trial_best_epoch = controlled_result["best_epoch"]
            test_loss = controlled_result["test_loss"]
            test_metrics = controlled_result["test_metrics"]
            test_targets = controlled_result["test_targets"]
            test_preds = controlled_result["test_preds"]
            history = controlled_result["history"]
            source_ckpt = Path(controlled_result["best_checkpoint"])
            reused_tag = " [reused Stage 2]"
        else:
            set_seed(seed)
            loader = DataLoader(
                train_dataset,
                batch_size=bs,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=device.type == "cuda",
                drop_last=True,
            )

            trial_cfg = copy.deepcopy(config)
            trial_cfg["training"]["epochs"] = trial_epochs
            trial_cfg["training"]["batch_size"] = bs
            trial_cfg["training"]["optimizer"]["lr"] = lr
            trial_cfg["training"]["optimizer"]["weight_decay"] = wd
            trial_cfg["training"]["scheduler"]["t_max"] = trial_epochs

            model = build_model(trial_cfg).to(device)
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=wd)
            scheduler = CosineAnnealingLR(optimizer, T_max=trial_epochs, eta_min=min_lr)
            criterion = build_criterion(
                cls_num_list=class_counts,
                loss_cfg=train_cfg.get("loss", {}),
                device=device,
            )
            ema = EMA(model, decay=ema_decay) if use_ema else None

            trial_best_f1 = -1.0
            trial_best_loss = float("inf")
            trial_best_epoch = 1
            history = {
                "train_loss": [],
                "train_acc": [],
                "train_f1": [],
                "val_loss": [],
                "val_acc": [],
                "val_f1": [],
            }

            for epoch in range(1, trial_epochs + 1):
                tr_loss, tr_metrics = train_epoch(
                    model, loader, criterion, optimizer, device, ema=ema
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

                if val_metrics["macro_f1"] > trial_best_f1:
                    trial_best_f1 = val_metrics["macro_f1"]
                    trial_best_loss = val_loss
                    trial_best_epoch = epoch
                    save_checkpoint(
                        tmp_trial_ckpt,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        metrics=val_metrics,
                        config=trial_cfg,
                    )

                if ema is not None:
                    ema.restore()
                scheduler.step()

            load_checkpoint(tmp_trial_ckpt, model=model, restore_rng=False, device=device)
            test_loss, test_metrics, test_targets, test_preds = evaluate(
                model, test_loader, criterion, device, use_tta=use_tta
            )
            source_ckpt = tmp_trial_ckpt
            reused_tag = ""

            del model, optimizer, scheduler, ema, criterion
            if device.type == "cuda":
                torch.cuda.empty_cache()

        record = {
            "trial": idx,
            "lr": lr,
            "batch_size": bs,
            "weight_decay": wd,
            "epochs": trial_epochs,
            "best_val_epoch": trial_best_epoch,
            "best_val_f1": float(trial_best_f1),
            "best_val_loss": float(trial_best_loss),
            "test_loss": float(test_loss),
            "test_oa": float(test_metrics["overall_accuracy"]),
            "test_macro_f1": float(test_metrics["macro_f1"]),
            "test_weighted_f1": float(test_metrics["weighted_f1"]),
        }
        trials.append(record)

        print(
            f"Trial {idx:02d}/{len(grid):02d} | lr={lr:<6g} bs={bs:3d} | "
            f"Val F1: {trial_best_f1*100:6.2f}% (ep {trial_best_epoch:03d}) | "
            f"Test OA: {test_metrics['overall_accuracy']*100:5.2f}% | "
            f"Test F1: {test_metrics['macro_f1']*100:5.2f}% | "
            f"Test W-F1: {test_metrics['weighted_f1']*100:5.2f}%{reused_tag}"
        )

        if trial_best_f1 > best_val_score:
            best_val_score = trial_best_f1
            best_val_trial = record
            best_val_bundle = {
                "history": history,
                "test_metrics": test_metrics,
                "test_targets": test_targets,
                "test_preds": test_preds,
                "best_epoch": trial_best_epoch,
                "best_val_f1": trial_best_f1,
                "best_val_loss": trial_best_loss,
                "test_loss": test_loss,
            }
            best_hpo_ckpt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_ckpt, best_hpo_ckpt)

    if tmp_trial_ckpt.is_file():
        tmp_trial_ckpt.unlink()

    best_test_trial = max(trials, key=lambda t: t["test_macro_f1"])

    out_json = Path("docs/hpo_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "selection_criterion": "best_val_f1",
                "selected_trial": best_val_trial,
                "best_posthoc_test_trial": best_test_trial,
                "trials": trials,
            },
            f,
            indent=2,
        )

    out_csv = Path("docs/hpo_results.csv")
    fieldnames = list(trials[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trials)

    plot_hpo_results(trials, output_path="docs/hpo_comparison.png")
    plot_hpo_heatmaps(trials, output_path="docs/hpo_heatmaps.png")

    plot_training_history(
        best_val_bundle["history"],
        test_metrics=best_val_bundle["test_metrics"],
        best_epoch=best_val_bundle["best_epoch"],
        output_path="docs/hpo_best_training_curves.png",
    )

    cm_norm = compute_normalized_confusion_matrix(
        best_val_bundle["test_targets"],
        best_val_bundle["test_preds"],
        len(class_names),
    )
    plot_confusion_matrix(
        cm_norm,
        class_names=class_names,
        title=(
            f"Test 2024 Confusion Matrix (HPO Best Val: "
            f"lr={best_val_trial['lr']:g}, bs={best_val_trial['batch_size']})"
        ),
        output_path="docs/hpo_best_confusion_matrix.png",
    )

    present_classes = set(np.unique(best_val_bundle["test_targets"]).tolist())
    per_class_recall = {
        class_names[i]: float(cm_norm[i, i])
        for i in range(len(class_names))
        if i in present_classes
    }
    hpo_best_summary = {
        "architecture": config.get("model", {}).get("architecture", "DualStreamResNet"),
        "generative_augmentation": True,
        "selected_hyperparameters": {
            "lr": best_val_trial["lr"],
            "batch_size": best_val_trial["batch_size"],
            "weight_decay": best_val_trial["weight_decay"],
            "epochs": trial_epochs,
        },
        "best_val_epoch": best_val_bundle["best_epoch"],
        "best_val_macro_f1": best_val_bundle["best_val_f1"],
        "best_val_loss": best_val_bundle["best_val_loss"],
        "test_loss": best_val_bundle["test_loss"],
        "test_metrics": best_val_bundle["test_metrics"],
        "per_class_recall_2024": per_class_recall,
    }
    with open("docs/hpo_best_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(hpo_best_summary, f, indent=2)

    print("-" * 75)
    print(
        f"HPO Selected (Best Val F1): lr={best_val_trial['lr']:g}, bs={best_val_trial['batch_size']} | "
        f"Val F1: {best_val_trial['best_val_f1']*100:.2f}% | "
        f"Test OA: {best_val_trial['test_oa']*100:.2f}% | "
        f"Test F1: {best_val_trial['test_macro_f1']*100:.2f}%"
    )
    print(
        f"Best Post-hoc Test F1:      lr={best_test_trial['lr']:g}, bs={best_test_trial['batch_size']} | "
        f"Test OA: {best_test_trial['test_oa']*100:.2f}% | "
        f"Test F1: {best_test_trial['test_macro_f1']*100:.2f}%"
    )

    return hpo_best_summary, trials