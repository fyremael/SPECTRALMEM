"""Spectral Memory Geometry.

Memory writing is controlled deformation of the geometry of future inference
and future learning. This package implements a minimal experimental scaffold
for spectrally gapped memory subspaces.
"""

from .config import MemoryExperimentConfig
from .spectral import (
    covariance,
    eigensystem_desc,
    spectral_gap,
    explained_variance_ratio,
    subspace_overlap,
    subspace_drift,
    orthogonality_error,
)

__all__ = [
    "MemoryExperimentConfig",
    "covariance",
    "eigensystem_desc",
    "spectral_gap",
    "explained_variance_ratio",
    "subspace_overlap",
    "subspace_drift",
    "orthogonality_error",
]
