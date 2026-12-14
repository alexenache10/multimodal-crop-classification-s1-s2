from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np
import torch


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


def plot_cvae_training(
    history: Dict[str, List[float]],
    output_path: str | Path = "docs/cvae_training_curves.png",
) -> Path:
    """Plots FiLM-ResCVAE total, reconstruction, spatial gradient, SAM, and KL loss curves."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history["total"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), dpi=300)

    axes[0].plot(epochs, history["total"], label="Total Loss", color="#1F4E79", lw=2)
    axes[0].plot(epochs, history["recon"], label="Recon (S1+S2)", color="#E67E22", lw=2, linestyle="--")
    if "grad" in history and history["grad"]:
        axes[0].plot(epochs, history["grad"], label="Spatial Gradient", color="#16A085", lw=1.6, linestyle=":")
    axes[0].set_title("FiLM-ResCVAE Reconstruction & Gradient Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, history["sam"], label="SAM Loss (rad)", color="#2E7D32", lw=2)
    axes[1].set_title("Sentinel-2 Spectral Angle Mapper (SAM)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Radians")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    axes[2].plot(epochs, history["kl"], label="KL Divergence", color="#8E44AD", lw=2)
    axes[2].set_title("Latent Space KL Divergence", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("KL")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend()

    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_real_vs_synthetic_patches(
    real_x: torch.Tensor,
    real_y: torch.Tensor,
    syn_x: torch.Tensor,
    syn_y: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    class_names: List[str],
    output_path: str | Path = "docs/cvae_samples_comparison.png",
) -> Path:
    """Visualizes nearest-neighbor real vs. synthetic patches with shared radiometric scaling."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    syn_classes = sorted(torch.unique(syn_y).tolist())[:4]
    n_rows = len(syn_classes)
    if n_rows == 0:
        return out_file

    band_labels = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
    fig, axes = plt.subplots(n_rows, 5, figsize=(18, 3.4 * n_rows), dpi=300)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, cls_idx in enumerate(syn_classes):
        r_mask = real_y == cls_idx
        s_mask = syn_y == cls_idx

        r_cls = real_x[r_mask]
        s_sample = syn_x[s_mask][0]

        dists = torch.mean((r_cls - s_sample.unsqueeze(0)) ** 2, dim=(1, 2, 3))
        nearest_idx = int(torch.argmin(dists).item())
        r_sample = r_cls[nearest_idx]

        r_raw = r_sample.cpu() * std.view(-1, 1, 1) + mean.view(-1, 1, 1)
        s_raw = s_sample.cpu() * std.view(-1, 1, 1) + mean.view(-1, 1, 1)

        r_rgb_raw = r_raw[[5, 4, 3], :, :].permute(1, 2, 0).numpy()
        s_rgb_raw = s_raw[[5, 4, 3], :, :].permute(1, 2, 0).numpy()
        rgb_low = float(np.percentile(r_rgb_raw, 2))
        rgb_high = float(np.percentile(r_rgb_raw, 98))
        r_rgb = np.clip((r_rgb_raw - rgb_low) / (rgb_high - rgb_low + 1e-6), 0.0, 1.0)
        s_rgb = np.clip((s_rgb_raw - rgb_low) / (rgb_high - rgb_low + 1e-6), 0.0, 1.0)

        r_vv = r_raw[0].numpy()
        s_vv = s_raw[0].numpy()
        vv_min = float(np.percentile(r_vv, 2))
        vv_max = float(np.percentile(r_vv, 98))

        r_all_raw = r_cls * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)
        s_all_raw = syn_x[s_mask] * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)
        r_spec = r_all_raw[:, 2:].mean(dim=(0, 2, 3)).numpy() / 10000.0
        s_spec = s_all_raw[:, 2:].mean(dim=(0, 2, 3)).numpy() / 10000.0

        cls_label = class_names[cls_idx]

        axes[r_idx, 0].imshow(r_rgb)
        axes[r_idx, 0].set_title(f"{cls_label}\nReal S2 RGB (Nearest)", fontsize=9, fontweight="bold")
        axes[r_idx, 0].axis("off")

        axes[r_idx, 1].imshow(s_rgb)
        axes[r_idx, 1].set_title("Synthetic S2 RGB", fontsize=9, fontweight="bold")
        axes[r_idx, 1].axis("off")

        axes[r_idx, 2].imshow(r_vv, cmap="gray", vmin=vv_min, vmax=vv_max)
        axes[r_idx, 2].set_title("Real S1 VV (dB)", fontsize=9)
        axes[r_idx, 2].axis("off")

        axes[r_idx, 3].imshow(s_vv, cmap="gray", vmin=vv_min, vmax=vv_max)
        axes[r_idx, 3].set_title("Synthetic S1 VV (dB)", fontsize=9)
        axes[r_idx, 3].axis("off")

        x_b = np.arange(len(band_labels))
        axes[r_idx, 4].plot(x_b, r_spec, marker="o", lw=2, color="#1F4E79", label="Real Mean")
        axes[r_idx, 4].plot(x_b, s_spec, marker="s", lw=2, linestyle="--", color="#D9534F", label="Synthetic Mean")
        axes[r_idx, 4].set_xticks(x_b)
        axes[r_idx, 4].set_xticklabels(band_labels, rotation=45, fontsize=7.5)
        axes[r_idx, 4].set_ylabel("Reflectance")
        axes[r_idx, 4].set_title("S2 Spectral Signature", fontsize=9, fontweight="bold")
        axes[r_idx, 4].grid(True, linestyle="--", alpha=0.5)
        axes[r_idx, 4].legend(fontsize=7.5)

    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_class_distribution(
    real_counts: List[int],
    augmented_counts: List[int],
    class_names: List[str],
    output_path: str | Path = "docs/class_distribution_augmentation.png",
) -> Path:
    """Plots per-class training patch counts before and after cVAE augmentation."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(class_names))
    syn_added = [aug - real for real, aug in zip(real_counts, augmented_counts)]

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=300)
    ax.bar(x, real_counts, label="Real Training Patches (2020-2023)", color="#1F4E79")
    ax.bar(x, syn_added, bottom=real_counts, label="FiLM-ResCVAE Synthetic Patches", color="#2E7D32", alpha=0.85)

    for idx, (r_c, s_c) in enumerate(zip(real_counts, syn_added)):
        total = r_c + s_c
        label_txt = f"{total}\n(+{s_c})" if s_c > 0 else f"{total}"
        ax.text(idx, total + 18, label_txt, ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylim(0, max(augmented_counts) * 1.16)
    ax.set_ylabel("Number of 32x32 Multimodal Patches")
    ax.set_title("Training Set Class Distribution: Real vs. FiLM-ResCVAE Augmented", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_baseline_vs_augmented(
    baseline_metrics: Dict[str, float],
    augmented_metrics: Dict[str, float],
    output_path: str | Path = "docs/baseline_vs_augmented_comparison.png",
) -> Path:
    """Plots a direct Test 2024 comparison between Baseline and cVAE-Augmented models."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    metric_keys = ["overall_accuracy", "macro_f1", "weighted_f1"]
    metric_labels = ["Overall Accuracy", "Macro F1-Score", "Weighted F1-Score"]

    base_vals = [baseline_metrics[k] * 100 for k in metric_keys]
    aug_vals = [augmented_metrics[k] * 100 for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    bars1 = ax.bar(x - width / 2, base_vals, width, label="Baseline (No Generative Aug)", color="#1F4E79")
    bars2 = ax.bar(x + width / 2, aug_vals, width, label="FiLM-ResCVAE Augmented (Same HP)", color="#2E7D32")

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, max(base_vals + aug_vals) + 10)
    ax.set_ylabel("Score (%) on Test 2024")
    ax.set_title("Controlled Impact of FiLM-ResCVAE Augmentation on Test 2024", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_hpo_results(
    trials: List[Dict[str, Any]],
    output_path: str | Path = "docs/hpo_comparison.png",
) -> Path:
    """Plots Validation Macro-F1 alongside post-hoc Test 2024 Macro-F1 and OA for every grid trial."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    labels = [f"lr={t['lr']:g}\nbs={t['batch_size']}" for t in trials]
    val_f1 = [t["best_val_f1"] * 100 for t in trials]
    test_f1 = [t["test_macro_f1"] * 100 for t in trials]
    test_oa = [t["test_oa"] * 100 for t in trials]

    best_val_idx = int(np.argmax(val_f1))
    x = np.arange(len(trials))
    w = 0.27

    fig, ax = plt.subplots(figsize=(15, 5.5), dpi=300)
    ax.bar(x - w, val_f1, width=w, color="#1F4E79", label="Best Val Macro-F1 (Selection Metric)")
    ax.bar(x, test_oa, width=w, color="#E67E22", label="Test 2024 OA (Post-hoc)")
    ax.bar(x + w, test_f1, width=w, color="#2E7D32", label="Test 2024 Macro-F1 (Post-hoc)")

    ax.annotate(
        "Selected\n(Best Val)",
        xy=(best_val_idx - w, val_f1[best_val_idx]),
        xytext=(best_val_idx - w, min(105, val_f1[best_val_idx] + 4.5)),
        ha="center",
        fontsize=8,
        fontweight="bold",
        color="#1F4E79",
        arrowprops={"arrowstyle": "->", "color": "#1F4E79", "lw": 1.2},
    )

    for i in range(len(trials)):
        ax.text(x[i] + w, test_f1[i] + 0.6, f"{test_f1[i]:.1f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("Full Grid Search Study (100 Epochs/Trial): Validation vs. Test 2024", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_hpo_heatmaps(
    trials: List[Dict[str, Any]],
    output_path: str | Path = "docs/hpo_heatmaps.png",
) -> Path:
    """Plots 2D LR x Batch Size heatmaps for Validation Macro-F1 and post-hoc Test 2024 scores."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    unique_lrs = sorted({float(t["lr"]) for t in trials})
    unique_bs = sorted({int(t["batch_size"]) for t in trials})

    val_grid = np.full((len(unique_lrs), len(unique_bs)), np.nan)
    test_f1_grid = np.full((len(unique_lrs), len(unique_bs)), np.nan)
    test_oa_grid = np.full((len(unique_lrs), len(unique_bs)), np.nan)

    for t in trials:
        r = unique_lrs.index(float(t["lr"]))
        c = unique_bs.index(int(t["batch_size"]))
        vf1 = t["best_val_f1"] * 100
        if np.isnan(val_grid[r, c]) or vf1 > val_grid[r, c]:
            val_grid[r, c] = vf1
            test_f1_grid[r, c] = t["test_macro_f1"] * 100
            test_oa_grid[r, c] = t["test_oa"] * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    im0 = axes[0].imshow(val_grid, cmap="Blues", aspect="auto")
    fig.colorbar(im0, ax=axes[0], label="Macro-F1 (%)")
    axes[0].set_title("Validation Macro-F1 (%) — Model Selection", fontweight="bold")
    axes[0].set_xticks(range(len(unique_bs)))
    axes[0].set_xticklabels([str(b) for b in unique_bs])
    axes[0].set_yticks(range(len(unique_lrs)))
    axes[0].set_yticklabels([f"{lr:g}" for lr in unique_lrs])
    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Learning Rate")

    v_mid = np.nanmean(val_grid)
    for r in range(len(unique_lrs)):
        for c in range(len(unique_bs)):
            if not np.isnan(val_grid[r, c]):
                txt_col = "white" if val_grid[r, c] > v_mid else "black"
                axes[0].text(c, r, f"{val_grid[r, c]:.2f}%", ha="center", va="center", color=txt_col, fontweight="bold", fontsize=9)

    im1 = axes[1].imshow(test_f1_grid, cmap="YlGn", aspect="auto")
    fig.colorbar(im1, ax=axes[1], label="Test Macro-F1 (%)")
    axes[1].set_title("Test 2024 Macro-F1 & OA (%) — Post-hoc Analysis", fontweight="bold")
    axes[1].set_xticks(range(len(unique_bs)))
    axes[1].set_xticklabels([str(b) for b in unique_bs])
    axes[1].set_yticks(range(len(unique_lrs)))
    axes[1].set_yticklabels([f"{lr:g}" for lr in unique_lrs])
    axes[1].set_xlabel("Batch Size")
    axes[1].set_ylabel("Learning Rate")

    t_mid = np.nanmean(test_f1_grid)
    for r in range(len(unique_lrs)):
        for c in range(len(unique_bs)):
            if not np.isnan(test_f1_grid[r, c]):
                txt_col = "white" if test_f1_grid[r, c] > t_mid else "black"
                axes[1].text(
                    c,
                    r,
                    f"F1: {test_f1_grid[r, c]:.2f}%\nOA: {test_oa_grid[r, c]:.2f}%",
                    ha="center",
                    va="center",
                    color=txt_col,
                    fontweight="bold",
                    fontsize=8.5,
                )

    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_final_ablation_comparison(
    baseline_metrics: Dict[str, float],
    controlled_aug_metrics: Dict[str, float],
    hpo_best_metrics: Dict[str, float],
    output_path: str | Path = "docs/final_ablation_comparison.png",
) -> Path:
    """Plots 3-way Test 2024 comparison: Baseline vs. Controlled cVAE vs. cVAE + HPO."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    metric_keys = ["overall_accuracy", "macro_f1", "weighted_f1"]
    metric_labels = ["Overall Accuracy", "Macro F1-Score", "Weighted F1-Score"]

    v_base = [baseline_metrics[k] * 100 for k in metric_keys]
    v_ctrl = [controlled_aug_metrics[k] * 100 for k in metric_keys]
    v_hpo = [hpo_best_metrics[k] * 100 for k in metric_keys]

    x = np.arange(len(metric_labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    b1 = ax.bar(x - w, v_base, w, label="1. Baseline (Commit #2)", color="#1F4E79")
    b2 = ax.bar(x, v_ctrl, w, label="2. + FiLM-ResCVAE (Same HP)", color="#2E7D32")
    b3 = ax.bar(x + w, v_hpo, w, label="3. + FiLM-ResCVAE + HPO (Best Val)", color="#D9534F")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, max(v_base + v_ctrl + v_hpo) + 11)
    ax.set_ylabel("Score (%) on Test 2024")
    ax.set_title("Progressive Ablation on Test 2024: Baseline vs. cVAE vs. cVAE + HPO", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file