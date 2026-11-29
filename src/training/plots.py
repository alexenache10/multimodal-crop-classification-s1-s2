from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(
    history: Dict[str, List[float]],
    test_metrics: Optional[Dict[str, float]] = None,
    best_epoch: Optional[int] = None,
    output_path: str | Path = "docs/training_curves.png",
) -> Path:
    """Plots train/validation learning curves alongside final Test 2024 reference lines."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=300)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#1F4E79", lw=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#D9534F", lw=2, linestyle="--")
    if best_epoch is not None:
        axes[0].axvline(best_epoch, color="#2E7D32", linestyle=":", lw=1.5, label=f"Best Val (Ep {best_epoch})")
    axes[0].set_title("Loss Evolution (LDAM)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, [x * 100 for x in history["train_acc"]], label="Train OA", color="#1F4E79", lw=2)
    axes[1].plot(epochs, [x * 100 for x in history["val_acc"]], label="Val OA", color="#D9534F", lw=2, linestyle="--")
    if test_metrics is not None:
        test_oa = test_metrics["overall_accuracy"] * 100
        axes[1].axhline(test_oa, color="#2E7D32", linestyle="-.", lw=1.8, label=f"Test 2024 OA ({test_oa:.2f}%)")
    axes[1].set_title("Overall Accuracy (%)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="lower right")

    axes[2].plot(epochs, [x * 100 for x in history["train_f1"]], label="Train Macro-F1", color="#1F4E79", lw=2)
    axes[2].plot(epochs, [x * 100 for x in history["val_f1"]], label="Val Macro-F1", color="#D9534F", lw=2, linestyle="--")
    if test_metrics is not None:
        test_f1 = test_metrics["macro_f1"] * 100
        axes[2].axhline(test_f1, color="#2E7D32", linestyle="-.", lw=1.8, label=f"Test 2024 F1 ({test_f1:.2f}%)")
    axes[2].set_title("Macro F1-Score (%)", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1 (%)")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_confusion_matrix(
    cm_norm: np.ndarray,
    class_names: List[str],
    title: str = "Normalized Confusion Matrix",
    output_path: str | Path = "docs/confusion_matrix.png",
) -> Path:
    """Plots and saves a row-normalized confusion matrix heatmap."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    cax = ax.matshow(cm_norm, cmap="viridis", vmin=0.0, vmax=1.0)
    fig.colorbar(cax)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="left", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            if val > 0.01:
                color = "white" if val < 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8)

    ax.set_title(title, fontweight="bold", pad=20)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")

    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file