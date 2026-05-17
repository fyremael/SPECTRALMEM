from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


_EPS = 1e-8


@dataclass(frozen=True)
class Spectrum:
    """Eigen-spectrum and principal subspace of a covariance-like operator."""

    eigvals: torch.Tensor  # descending, shape [d]
    eigvecs: torch.Tensor  # matching columns, shape [d, d]

    def basis(self, rank: int) -> torch.Tensor:
        rank = min(rank, self.eigvecs.shape[1])
        return self.eigvecs[:, :rank]


def covariance(x: torch.Tensor, center: bool = True, eps: float = _EPS) -> torch.Tensor:
    """Return sample covariance of row observations.

    Args:
        x: Tensor of shape [n, d].
        center: Whether to subtract the row mean.
        eps: Diagonal jitter for numerical stability.
    """
    if x.ndim != 2:
        raise ValueError(f"covariance expects [n, d], got {tuple(x.shape)}")
    n, d = x.shape
    if n < 2:
        return eps * torch.eye(d, device=x.device, dtype=x.dtype)
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    cov = x.T @ x / max(n - 1, 1)
    return cov + eps * torch.eye(d, device=x.device, dtype=x.dtype)


def eigensystem_desc(operator: torch.Tensor) -> Spectrum:
    """Symmetric eigendecomposition sorted by descending eigenvalue."""
    if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
        raise ValueError("operator must be a square matrix")
    eigvals, eigvecs = torch.linalg.eigh(operator)
    order = torch.argsort(eigvals, descending=True)
    return Spectrum(eigvals=eigvals[order], eigvecs=eigvecs[:, order])


def spectral_gap(eigvals: torch.Tensor, rank: int) -> torch.Tensor:
    """Return lambda_rank - lambda_{rank+1} for descending eigenvalues.

    rank is 1-indexed in the math but passed as an integer count here. If rank
    exceeds the spectrum length, return the smallest available selected eigenvalue.
    """
    if eigvals.ndim != 1:
        raise ValueError("eigvals must be one-dimensional")
    if rank < 1:
        raise ValueError("rank must be >= 1")
    r = min(rank, eigvals.numel())
    if r == eigvals.numel():
        return eigvals[r - 1]
    return eigvals[r - 1] - eigvals[r]


def explained_variance_ratio(eigvals: torch.Tensor, rank: int, eps: float = _EPS) -> torch.Tensor:
    """Fraction of spectral mass carried by the top rank modes."""
    r = min(max(rank, 1), eigvals.numel())
    return eigvals[:r].sum() / (eigvals.clamp_min(0).sum() + eps)


def _orthonormalize(basis: torch.Tensor) -> torch.Tensor:
    if basis.ndim != 2:
        raise ValueError("basis must be a matrix")
    q, _ = torch.linalg.qr(basis, mode="reduced")
    return q


def subspace_overlap(u: torch.Tensor, v: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Return normalized Frobenius overlap of two column-basis subspaces.

    Zero indicates orthogonal subspaces. One indicates identical subspaces of
    equal rank. Inputs are orthonormalized internally by default.
    """
    if normalize:
        u = _orthonormalize(u)
        v = _orthonormalize(v)
    denom = max(1, min(u.shape[1], v.shape[1]))
    return torch.linalg.norm(u.T @ v, ord="fro").pow(2) / denom


def subspace_drift(u_now: torch.Tensor, u_ref: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Projection-matrix distance between two subspaces."""
    if normalize:
        u_now = _orthonormalize(u_now)
        u_ref = _orthonormalize(u_ref)
    p_now = u_now @ u_now.T
    p_ref = u_ref @ u_ref.T
    return torch.linalg.norm(p_now - p_ref, ord="fro")


def orthogonality_error(matrix: torch.Tensor, rows: bool = False) -> torch.Tensor:
    """Return ||M^T M - I||_F or ||M M^T - I||_F.

    Args:
        matrix: Matrix whose columns or rows should be orthonormal.
        rows: If True, measure row orthogonality. Otherwise column orthogonality.
    """
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    gram = matrix @ matrix.T if rows else matrix.T @ matrix
    eye = torch.eye(gram.shape[0], device=matrix.device, dtype=matrix.dtype)
    return torch.linalg.norm(gram - eye, ord="fro")


def principal_subspace(x: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return top eigvals, eigvec basis, and covariance for row observations."""
    cov = covariance(x)
    spec = eigensystem_desc(cov)
    return spec.eigvals, spec.basis(rank), cov


def memory_spectral_report(memory_states: torch.Tensor, retain_states: torch.Tensor, rank: int) -> dict[str, float]:
    """Detached metrics for memory/retain activation geometry."""
    with torch.no_grad():
        m_eigs, m_basis, _ = principal_subspace(memory_states, rank)
        r_eigs, r_basis, _ = principal_subspace(retain_states, rank)
        return {
            "memory_gap": float(spectral_gap(m_eigs, rank).cpu()),
            "retain_gap": float(spectral_gap(r_eigs, rank).cpu()),
            "memory_evr": float(explained_variance_ratio(m_eigs, rank).cpu()),
            "retain_evr": float(explained_variance_ratio(r_eigs, rank).cpu()),
            "memory_retain_overlap": float(subspace_overlap(m_basis, r_basis).cpu()),
            "memory_top_eig": float(m_eigs[0].cpu()),
        }


def differentiable_gap_loss(memory_states: torch.Tensor, retain_states: torch.Tensor, rank: int) -> torch.Tensor:
    """Differentiable loss that opens a memory gap and discourages retain overlap.

    The loss is intentionally simple and stable for small experiments. It uses
    eigendecompositions of activation covariance matrices. For large models,
    replace with randomized SVD or low-rank sketches.
    """
    m_cov = covariance(memory_states)
    r_cov = covariance(retain_states)
    m_spec = eigensystem_desc(m_cov)
    r_spec = eigensystem_desc(r_cov)
    gap = spectral_gap(m_spec.eigvals, rank)
    overlap = subspace_overlap(m_spec.basis(rank), r_spec.basis(rank))
    return -gap + overlap
