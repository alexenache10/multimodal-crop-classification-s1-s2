# Multimodal Crop Classification (Sentinel-1 SAR + Sentinel-2 MSI)

Multimodal agricultural crop classification on the **DACIA5** dataset, developed for **Computer Vision III** (Master SIVA, ETTI).

The project combines a **Dual-Stream SE-ResNet** with gated cross-modal fusion and a **FiLM Residual Conditional VAE** (`FiLM-ResCVAE`) trained strictly on the training split to synthesize underrepresented crop patches. All experiments follow a strict temporal split without data leakage: stratified train/validation on 2020–2023 and independent out-of-year testing on 2024.

## Project Structure

```text
multimodal-crop-classification-s1-s2/
├── configs/
│   └── config.yaml        (Central configuration: data, model, training, cVAE, HPO)
├── docs/                  (Exported curves, confusion matrices, HPO heatmaps, JSON/CSV reports)
├── src/
│   ├── data/              (Dataset, D4 & radiometric transforms, RAM cache, DataLoaders)
│   ├── models/            (DualStreamResNet with SE + Gated Fusion, FiLM-ResCVAE)
│   ├── training/          (Trainer, LDAM loss, EMA, TTA, checkpointing, cVAE & HPO pipelines)
│   └── utils/             (YAML loader and deterministic seeding)
├── tests/                 (Unit tests for data, model, checkpointing, and cVAE)
└── main.py                (Unified CLI entry point)
```

## Setup

Dependencies are managed with Poetry (Python 3.11–3.12):

```bash
poetry install
```

For NVIDIA RTX 50-series (Blackwell `sm_120`) GPUs, install PyTorch compiled with CUDA 12.8+:

```bash
poetry run pip install --no-cache-dir --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

Update `data.root_dir` in `configs/config.yaml` to point to your local DACIA5 `problem1` folder (`training_2020-2023` and `test_2024`).

## Running the Project & Tests

Run the automated test suite (data pipeline, model forward pass, checkpointing, and cVAE):

```bash
poetry run pytest -v
```

Run using the default toggle (`generative_augmentation.enabled`) from `configs/config.yaml`:

```bash
poetry run python main.py
```

Baseline classifier only (no generative augmentation):

```bash
poetry run python main.py --mode baseline
```

FiLM-ResCVAE (200 epochs) + classifier retraining with baseline hyperparameters:

```bash
poetry run python main.py --mode augmented
```

Full pipeline (FiLM-ResCVAE + controlled augmented run + 12-trial Grid Search):

```bash
poetry run python main.py --mode hpo
```

## Configuration Overview (`configs/config.yaml`)

| Section | Key Parameters | Purpose |
|---|---|---|
| `project` | `seed`, `device` | Reproducibility seed (42) and compute target (`cuda` with safe CPU fallback). |
| `data` | `root_dir`, `val_split`, `radiometric_jitter` | DACIA5 path, 85/15 stratified split on 2020–2023, and on-the-fly jitter/D4 augmentations. |
| `model` | `s2_channels`, `s1_channels`, `fusion_dim`, `dropout`, `modality_dropout` | Dual-stream channel widths (64-128-256 MSI, 32-64-128 SAR), SE attention, and 15% modality dropout. |
| `training` | `epochs`, `batch_size`, `optimizer`, `loss`, `ema`, `tta` | AdamW + CosineAnnealingLR (100 epochs), LDAM loss, EMA (0.992), and 8× D4 Test-Time Augmentation. |
| `generative_augmentation` | `enabled`, `latent_dim`, `epochs`, `sam_weight`, `grad_weight`, `knn_neighbors` | Controls FiLM-ResCVAE training (200 epochs) and k-NN latent synthesis (+200 patches per minority class). |
| `hpo` | `trial_epochs`, `learning_rates`, `batch_sizes` | Grid search space (lr ∈ {1e-4, 3e-4, 1e-3, 5e-3}, bs ∈ {32, 64, 128}) selected strictly on Val Macro-F1. |

## Results on Test 2024 (Unseen Year)

| Experiment | Hyperparameters (lr, bs) | Best Val Macro-F1 | Test OA | Test Macro-F1 | Test Weighted-F1 |
|---|---|---:|---:|---:|---:|
| DACIA5 Paper Baseline (ResNet-18 S1+S2) | 1e-3, 128 | — | 62.56% | — | — |
| 1. Baseline (DualStreamResNet) | 1e-3, 128 | 99.81% | 61.39% | 55.29% | 65.76% |
| 2. + FiLM-ResCVAE (Controlled) | 1e-3, 128 | 99.59% | **64.91%** | **58.63%** | **69.06%** |
| 3. + FiLM-ResCVAE + HPO (Best Val) | 3e-4, 64 | **99.87%** | 63.05% | 56.19% | 66.80% |

Across the 12-trial grid search, 11/12 configurations outperformed the baseline on Test 2024 Overall Accuracy and 10/12 on Macro-F1 (reaching up to 65.98% OA and 59.91% Macro-F1 post-hoc). Full metrics, confusion matrices, and HPO heatmaps are stored in `docs/`.

![Ablation Comparison](docs/final_ablation_comparison.png)

![Real vs Synthetic Patches](docs/cvae_samples_comparison.png)