from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class FocalLoss(nn.Module):
    """Focal Loss multiclasse com um peso explícito para cada classe.
    Na baseline, alpha=[0.71, 0.29] dá mais peso à classe normal, minoritária no China-Fundus-CIMT.
    """
    def __init__(self, alpha: list[float] | tuple[float, float], gamma: float = 2.0) -> None:
        super().__init__()
        if len(alpha) != 2:
            raise ValueError("alpha deve conter os pesos [normal, espessado].")
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # O cálculo parte de log_softmax para evitar instabilidade numérica.
        log_probabilities = F.log_softmax(logits, dim=1)
        probabilities = log_probabilities.exp()
        row = torch.arange(targets.shape[0], device=targets.device)
        log_pt = log_probabilities[row, targets]
        pt = probabilities[row, targets]
        return (-self.alpha[targets] * (1.0 - pt).pow(self.gamma) * log_pt).mean()
