from __future__ import annotations

import torch
from torch import nn

from .adapters import SpectralMemoryAdapter, damp_subspace


class TinyMemoryClassifier(nn.Module):
    """A tiny model with an optional adapter between encoder and classifier."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.adapter: SpectralMemoryAdapter | None = None

    def attach_adapter(self, adapter: SpectralMemoryAdapter) -> None:
        if adapter.hidden_dim != self.classifier.in_features:
            raise ValueError("adapter hidden_dim must match model hidden_dim")
        self.adapter = adapter

    def freeze_base(self) -> None:
        for module in [self.encoder, self.classifier]:
            for param in module.parameters():
                param.requires_grad_(False)

    def hidden(self, x: torch.Tensor, adapted: bool = True, damp_basis: torch.Tensor | None = None, damp_alpha: float = 0.0) -> torch.Tensor:
        h = self.encoder(x)
        if adapted and self.adapter is not None:
            h = self.adapter(h)
        if damp_basis is not None and damp_alpha > 0:
            h = damp_subspace(h, damp_basis, alpha=damp_alpha)
        return h

    def forward(self, x: torch.Tensor, damp_basis: torch.Tensor | None = None, damp_alpha: float = 0.0) -> torch.Tensor:
        h = self.hidden(x, adapted=True, damp_basis=damp_basis, damp_alpha=damp_alpha)
        return self.classifier(h)

    def base_forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.classifier(h)
