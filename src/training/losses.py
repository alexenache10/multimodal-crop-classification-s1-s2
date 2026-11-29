from typing import List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LDAMLoss(nn.Module):
    """Label-Distribution-Aware Margin loss with optional class weights and label smoothing."""

    def __init__(
        self,
        cls_num_list: List[int],
        max_m: float = 0.5,
        label_smoothing: float = 0.05,
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        counts = np.maximum(np.asarray(cls_num_list, dtype=np.float64), 1.0)
        m_list = 1.0 / np.power(counts, 0.25)
        m_list = m_list * (max_m / np.max(m_list))
        self.register_buffer("m_list", torch.tensor(m_list, dtype=torch.float32))
        self.label_smoothing = label_smoothing
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        index = torch.zeros_like(logits, dtype=torch.bool)
        index.scatter_(1, targets.view(-1, 1), True)
        batch_m = self.m_list[targets].view(-1, 1)
        adjusted_logits = torch.where(index, logits - batch_m, logits)
        return F.cross_entropy(
            adjusted_logits,
            targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
        )


def build_criterion(
    cls_num_list: List[int],
    loss_cfg: dict,
    device: torch.device,
) -> nn.Module:
    """Builds the configured classification loss function."""
    name = str(loss_cfg.get("name", "LDAM")).upper()
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.05))

    counts = np.maximum(np.asarray(cls_num_list, dtype=np.float64), 1.0)
    mild_weights = 1.0 / np.power(counts, 0.25)
    mild_weights = mild_weights / np.mean(mild_weights)
    weight_tensor = torch.tensor(mild_weights, dtype=torch.float32)

    if name == "LDAM":
        max_m = float(loss_cfg.get("max_m", 0.5))
        return LDAMLoss(
            cls_num_list=cls_num_list,
            max_m=max_m,
            label_smoothing=label_smoothing,
            weight=weight_tensor,
        ).to(device)

    return nn.CrossEntropyLoss(
        weight=weight_tensor.to(device),
        label_smoothing=label_smoothing,
    )