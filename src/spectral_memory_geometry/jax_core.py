from __future__ import annotations

"""JAX spectral telemetry primitives.

This file mirrors the PyTorch telemetry in `spectral.py` for JAX-first MODULUS
experiments. It intentionally avoids model-specific assumptions.
"""

try:
    import jax.numpy as jnp
except Exception as exc:  # pragma: no cover - optional dependency
    jnp = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _require_jax() -> None:
    if jnp is None:  # pragma: no cover
        raise ImportError("jax is required for spectral_memory_geometry.jax_core") from _IMPORT_ERROR


def covariance(x, center: bool = True, eps: float = 1e-8):
    """Sample covariance of row observations."""
    _require_jax()
    if center:
        x = x - jnp.mean(x, axis=0, keepdims=True)
    n = x.shape[0]
    cov = (x.T @ x) / jnp.maximum(n - 1, 1)
    return cov + eps * jnp.eye(x.shape[1], dtype=x.dtype)


def eigensystem_desc(operator):
    """Symmetric eigendecomposition sorted in descending order."""
    _require_jax()
    eigvals, eigvecs = jnp.linalg.eigh(operator)
    order = jnp.argsort(eigvals)[::-1]
    return eigvals[order], eigvecs[:, order]


def spectral_gap(eigvals, rank: int):
    """Return lambda_rank - lambda_{rank+1} for descending eigenvalues."""
    _require_jax()
    r = min(rank, eigvals.shape[0])
    return jnp.where(r == eigvals.shape[0], eigvals[r - 1], eigvals[r - 1] - eigvals[r])


def subspace_overlap(u, v):
    """Normalized Frobenius overlap after QR orthonormalization."""
    _require_jax()
    u, _ = jnp.linalg.qr(u, mode="reduced")
    v, _ = jnp.linalg.qr(v, mode="reduced")
    denom = max(1, min(u.shape[1], v.shape[1]))
    return jnp.linalg.norm(u.T @ v, ord="fro") ** 2 / denom
