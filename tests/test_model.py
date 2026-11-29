import numpy as np
import pytest
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.utils.config import load_config
from src.models import build_model
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.training.losses import LDAMLoss
from src.training.metrics import (
    compute_classification_metrics,
    compute_normalized_confusion_matrix,
)
from src.training.trainer import EMA


@pytest.fixture
def config():
    return load_config("configs/config.yaml")


def test_dual_stream_forward_train_and_eval(config):
    model = build_model(config)
    x = torch.randn(4, 14, 32, 32, dtype=torch.float32)

    model.train()
    out_train = model(x)
    assert out_train.shape == (4, config["data"]["num_classes"])

    model.eval()
    with torch.no_grad():
        out_eval = model(x)
    assert out_eval.shape == (4, config["data"]["num_classes"])
    assert out_eval.dtype == torch.float32


def test_ldam_loss_and_ema(config):
    model = build_model(config)
    ema = EMA(model, decay=0.99)
    criterion = LDAMLoss(cls_num_list=[100] * config["data"]["num_classes"], max_m=0.5)

    x = torch.randn(4, 14, 32, 32, dtype=torch.float32)
    y = torch.randint(0, config["data"]["num_classes"], (4,))

    logits = model(x)
    loss = criterion(logits, y)
    assert torch.isfinite(loss)

    loss.backward()
    ema.update()
    ema.apply_shadow()
    ema.restore()


def test_checkpoint_save_and_load_symmetry(config, tmp_path):
    model = build_model(config)
    optimizer = AdamW(model.parameters(), lr=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=10)

    ckpt_file = tmp_path / "test_checkpoint.pth"

    save_checkpoint(
        ckpt_file,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=5,
        metrics={"macro_f1": 0.72},
        config=config,
    )

    restored_model = build_model(config)
    restored_opt = AdamW(restored_model.parameters(), lr=1e-3)
    restored_sched = CosineAnnealingLR(restored_opt, T_max=10)

    loaded_data = load_checkpoint(
        ckpt_file,
        model=restored_model,
        optimizer=restored_opt,
        scheduler=restored_sched,
        device=torch.device("cpu"),
    )

    assert loaded_data["epoch"] == 5
    assert loaded_data["metrics"]["macro_f1"] == 0.72

    for p1, p2 in zip(model.parameters(), restored_model.parameters()):
        assert torch.allclose(p1, p2)


def test_metrics_calculation():
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 0, 1, 2]

    metrics = compute_classification_metrics(y_true, y_pred, num_classes=3)
    assert 0.0 <= metrics["overall_accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["weighted_f1"] <= 1.0

    cm = compute_normalized_confusion_matrix(y_true, y_pred, num_classes=3)
    assert cm.shape == (3, 3)
    assert np.all(cm >= 0.0)
    assert np.all(cm <= 1.0)