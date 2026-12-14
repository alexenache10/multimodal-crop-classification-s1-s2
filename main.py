import argparse
import json
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.data import (
    create_dataloaders,
    InMemoryMultimodalDataset,
    AugmentedMultimodalDataset,
    preload_normalized_splits,
    MultimodalSpatialAugmentation,
    MultimodalRadiometricJitter,
    ComposeMultimodalTransforms,
)
from src.models import build_model
from src.training import (
    get_execution_device,
    run_cvae_pipeline,
    run_hyperparameter_search,
    run_training_pipeline,
    plot_baseline_vs_augmented,
    plot_final_ablation_comparison,
)


def _build_real_train_transform(config: dict) -> ComposeMultimodalTransforms:
    ops = [MultimodalSpatialAugmentation()]
    jitter_cfg = config.get("data", {}).get("radiometric_jitter", {})
    if jitter_cfg.get("enabled", False):
        ops.append(
            MultimodalRadiometricJitter(
                scale_range=float(jitter_cfg.get("scale_range", 0.05)),
                offset_std=float(jitter_cfg.get("offset_std", 0.05)),
                noise_std=float(jitter_cfg.get("noise_std", 0.02)),
            )
        )
    return ComposeMultimodalTransforms(ops)


def _build_synthetic_transform(config: dict) -> ComposeMultimodalTransforms:
    ops = [MultimodalSpatialAugmentation()]
    jitter_cfg = config.get("data", {}).get("radiometric_jitter", {})
    if jitter_cfg.get("enabled", False):
        ops.append(
            MultimodalRadiometricJitter(
                scale_range=float(jitter_cfg.get("scale_range", 0.05)) * 0.5,
                offset_std=float(jitter_cfg.get("offset_std", 0.05)) * 0.5,
                noise_std=float(jitter_cfg.get("noise_std", 0.02)) * 0.5,
            )
        )
    return ComposeMultimodalTransforms(ops)


def main():
    """Entry point for baseline, controlled cVAE augmentation, and full HPO study on DACIA5."""
    parser = argparse.ArgumentParser(description="Multimodal S1+S2 Crop Classification Pipeline")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["config", "baseline", "augmented", "hpo"],
        default="config",
        help="Execution mode: config, baseline, augmented (cVAE + default HP), or hpo (cVAE + controlled + full grid)",
    )
    args = parser.parse_args()

    config = load_config("configs/config.yaml")
    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)

    if args.mode == "baseline":
        config["generative_augmentation"]["enabled"] = False
    elif args.mode in ("augmented", "hpo"):
        config["generative_augmentation"]["enabled"] = True

    data_dir = Path(config["data"]["root_dir"])
    if not data_dir.exists():
        print(f"Dataset path does not exist: {data_dir}")
        sys.exit(1)

    device = get_execution_device(config.get("project", {}).get("device", "cuda"))
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Active Compute Device: {device.type.upper()} ({dev_name})")

    disk_train_loader, disk_val_loader, disk_test_loader, meta = create_dataloaders(config)
    class_names = [meta["label_mapping"][code] for code in sorted(meta["code_to_idx"].keys())]
    use_gen_aug = bool(config.get("generative_augmentation", {}).get("enabled", False))

    splits = preload_normalized_splits(
        train_samples=disk_train_loader.dataset.samples,
        val_samples=disk_val_loader.dataset.samples,
        test_samples=disk_test_loader.dataset.samples,
        mean=meta["mean"],
        std=meta["std"],
    )
    train_x, train_y = splits["train"]
    val_x, val_y = splits["val"]
    test_x, test_y = splits["test"]

    train_cfg = config.get("training", {})
    batch_size = int(train_cfg.get("batch_size", 128))
    pin_mem = device.type == "cuda"

    real_train_ds = InMemoryMultimodalDataset(
        train_x, train_y, transform=_build_real_train_transform(config)
    )
    val_loader = DataLoader(
        InMemoryMultimodalDataset(val_x, val_y, transform=None),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        InMemoryMultimodalDataset(test_x, test_y, transform=None),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )

    active_train_dataset = real_train_ds
    active_class_counts = meta["train_class_counts"]
    artifact_prefix = ""
    checkpoint_suffix = ""

    if use_gen_aug:
        print("=" * 75)
        print("Stage 1: Training FiLM Residual cVAE (200 epochs) on Train Split")
        print("=" * 75)
        syn_x, syn_y, active_class_counts, _ = run_cvae_pipeline(
            train_samples=None,
            mean=meta["mean"],
            std=meta["std"],
            class_names=class_names,
            config=config,
            device=device,
            train_x=train_x,
            train_y=train_y,
        )
        print(f"Generated {len(syn_y)} synthetic minority patches (Val & Test unaltered).")

        active_train_dataset = AugmentedMultimodalDataset(
            real_dataset=real_train_ds,
            synthetic_x=syn_x,
            synthetic_y=syn_y,
            synthetic_transform=_build_synthetic_transform(config),
        )
        artifact_prefix = "augmented_"
        checkpoint_suffix = "_augmented"
        set_seed(seed)

    active_train_loader = DataLoader(
        active_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_mem,
        drop_last=True,
    )

    model = build_model(config)

    print("=" * 75)
    stage_title = (
        "Stage 2: Controlled Augmented Run (Same HP as Commit #2)"
        if use_gen_aug
        else "Baseline Classifier Training"
    )
    print(stage_title)
    print(f"Architecture: {config['model']['architecture']} (SE + Gated Fusion)")
    print(f"Parameters:   {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(
        f"Hyperparams:  lr={train_cfg['optimizer']['lr']}, "
        f"bs={batch_size}, wd={train_cfg['optimizer']['weight_decay']}, "
        f"epochs={train_cfg['epochs']}"
    )
    print(
        f"Split Sizes:  Train={len(active_train_dataset)} | "
        f"Val={len(val_loader.dataset)} (unaltered) | "
        f"Test={len(test_loader.dataset)} (unaltered)"
    )
    print("=" * 75)

    controlled_results = run_training_pipeline(
        model=model,
        train_loader=active_train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        class_names=class_names,
        train_class_counts=active_class_counts,
        artifact_prefix=artifact_prefix,
        checkpoint_suffix=checkpoint_suffix,
    )

    print("=" * 75)
    print(f"Best Val Epoch:             {controlled_results['best_epoch']}")
    print(f"Best Validation Macro-F1:   {controlled_results['best_val_f1'] * 100:.2f}%")
    print(f"Test 2024 Overall Accuracy: {controlled_results['test_metrics']['overall_accuracy'] * 100:.2f}%")
    print(f"Test 2024 Macro-F1:         {controlled_results['test_metrics']['macro_f1'] * 100:.2f}%")
    print(f"Test 2024 Weighted-F1:      {controlled_results['test_metrics']['weighted_f1'] * 100:.2f}%")

    baseline_metrics = None
    baseline_summary_path = Path("docs/metrics_summary.json")
    if use_gen_aug and baseline_summary_path.is_file():
        with open(baseline_summary_path, "r", encoding="utf-8") as f:
            baseline_metrics = json.load(f)["test_metrics"]
        aug_m = controlled_results["test_metrics"]
        plot_baseline_vs_augmented(
            baseline_metrics=baseline_metrics,
            augmented_metrics=aug_m,
            output_path="docs/baseline_vs_augmented_comparison.png",
        )
        print("-" * 75)
        print(
            f"Controlled Delta vs Baseline | "
            f"OA: {(aug_m['overall_accuracy'] - baseline_metrics['overall_accuracy']) * 100:+.2f}% | "
            f"Macro-F1: {(aug_m['macro_f1'] - baseline_metrics['macro_f1']) * 100:+.2f}% | "
            f"Weighted-F1: {(aug_m['weighted_f1'] - baseline_metrics['weighted_f1']) * 100:+.2f}%"
        )

    if args.mode == "hpo":
        hpo_best_summary, _ = run_hyperparameter_search(
            train_dataset=active_train_dataset,
            val_loader=val_loader,
            test_loader=test_loader,
            class_counts=active_class_counts,
            class_names=class_names,
            config=config,
            device=device,
            controlled_result=controlled_results,
        )
        if baseline_metrics is not None:
            plot_final_ablation_comparison(
                baseline_metrics=baseline_metrics,
                controlled_aug_metrics=controlled_results["test_metrics"],
                hpo_best_metrics=hpo_best_summary["test_metrics"],
                output_path="docs/final_ablation_comparison.png",
            )

    print("=" * 75)
    print("All artifacts exported to: docs/ and checkpoints/")


if __name__ == "__main__":
    main()