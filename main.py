import sys
from pathlib import Path

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.data.datamodule import create_dataloaders
from src.models import build_model
from src.training import run_training_pipeline


def main():
    """Entry point for training, validating, and testing DualStreamResNet on DACIA5."""
    config = load_config("configs/config.yaml")
    set_seed(int(config.get("project", {}).get("seed", 42)))

    data_dir = Path(config["data"]["root_dir"])
    if not data_dir.exists():
        print(f"Dataset path does not exist: {data_dir}")
        sys.exit(1)

    train_loader, val_loader, test_loader, meta = create_dataloaders(config)

    model = build_model(config)
    class_names = [meta["label_mapping"][code] for code in sorted(meta["code_to_idx"].keys())]

    print("=" * 65)
    print(f"Architecture: {config['model']['architecture']} (SE + Gated Fusion)")
    print(f"Parameters:   {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Epochs:       {config['training']['epochs']}")
    print(f"Batch size:   {config['training']['batch_size']}")
    print("=" * 65)

    results = run_training_pipeline(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        class_names=class_names,
        train_class_counts=meta["train_class_counts"],
    )

    print("=" * 65)
    print(f"Best Val Epoch:             {results['best_epoch']}")
    print(f"Best Validation Macro-F1:   {results['best_val_f1'] * 100:.2f}%")
    print(f"Test 2024 Overall Accuracy: {results['test_metrics']['overall_accuracy'] * 100:.2f}%")
    print(f"Test 2024 Macro-F1:         {results['test_metrics']['macro_f1'] * 100:.2f}%")
    print(f"Test 2024 Weighted-F1:      {results['test_metrics']['weighted_f1'] * 100:.2f}%")
    print("Artifacts exported to: docs/ and checkpoints/")
    print("=" * 65)
    print("Commit #2 - Model architecture and training pipeline validated.")


if __name__ == "__main__":
    main()