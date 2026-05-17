from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from .spectral import orthogonality_error


class SpectralMemoryAdapter(nn.Module):
    """Low-rank adapter used as a controlled memory deformation.

    The adapter writes an additive residual into hidden space:

        h' = h + scale * B activation(A h)

    with down projection A: R^d -> R^r and up projection B: R^r -> R^d.
    Orthogonality regularization encourages B to form clean memory channels.
    """

    def __init__(
        self,
        hidden_dim: int,
        rank: int,
        scale: float = 1.0,
        activation: Literal["tanh", "gelu", "relu", "linear"] = "tanh",
    ) -> None:
        super().__init__()
        if rank < 1 or rank > hidden_dim:
            raise ValueError("rank must satisfy 1 <= rank <= hidden_dim")
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.scale = scale
        self.down = nn.Linear(hidden_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden_dim, bias=False)
        self.activation_name = activation
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Orthonormal-ish initialization creates an interpretable memory channel basis.
        with torch.no_grad():
            q_down, _ = torch.linalg.qr(torch.randn(self.hidden_dim, self.rank), mode="reduced")
            q_up, _ = torch.linalg.qr(torch.randn(self.hidden_dim, self.rank), mode="reduced")
            self.down.weight.copy_(q_down.T)
            self.up.weight.copy_(q_up)

    def activation(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "tanh":
            return torch.tanh(z)
        if self.activation_name == "gelu":
            return torch.nn.functional.gelu(z)
        if self.activation_name == "relu":
            return torch.relu(z)
        if self.activation_name == "linear":
            return z
        raise ValueError(f"unknown activation {self.activation_name}")

    def residual(self, h: torch.Tensor) -> torch.Tensor:
        z = self.activation(self.down(h))
        return self.scale * self.up(z)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.residual(h)

    def orthogonality_penalty(self) -> torch.Tensor:
        # down rows and up columns should form well-conditioned channels.
        return orthogonality_error(self.down.weight, rows=True).pow(2) + orthogonality_error(self.up.weight).pow(2)

    @torch.no_grad()
    def channel_matrix(self) -> torch.Tensor:
        """Return the effective linear channel B A for analysis."""
        return self.up.weight @ self.down.weight


def damp_subspace(h: torch.Tensor, basis: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Activation-level targeted forgetting by damping a subspace.

    h -> h - alpha * P_U h, with P_U = U U^T.
    basis is expected to have orthonormal columns. The function is useful for
    causal tests of whether the identified memory subspace carries recall.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    projection = (h @ basis) @ basis.T
    return h - alpha * projection
