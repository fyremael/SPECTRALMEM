# Spectral Memory Geometry

**Thesis:** Memory writing is controlled deformation of the geometry of future inference and future learning.

This package turns the thesis into an implementation scaffold. It provides:

- a formal SPEC for spectrally gapped memory writing;
- PyTorch modules for low-rank memory adapters;
- spectral telemetry for activation covariance gaps, subspace overlap, drift, and relearning work;
- a synthetic key-value memory writing experiment;
- JAX-compatible spectral telemetry primitives for future MODULUS/JAX integration.

The first concrete hypothesis is:

> Spectral-gap-regularized memory writes are more robust, more local, and more controllably forgettable than ordinary low-rank writes.

## Installation

```bash
cd spectral_memory_geometry
pip install -e .
```

The package requires Python 3.10+, NumPy, and PyTorch. JAX is optional for `jax_core.py`.

## Quick synthetic run

```bash
python scripts/run_synthetic_memory.py --steps 300 --rank 8 --gap-weight 0.05
```

The script trains a tiny frozen-base classifier plus a low-rank adapter to write new cue-target memories while preserving retain-set behavior. It logs:

- memory recall accuracy;
- retain accuracy;
- activation spectral gap;
- subspace overlap between memory and retain activations;
- adapter orthogonality error;
- replay-free relearning-work proxy.

## Core objects

```python
from spectral_memory_geometry.adapters import SpectralMemoryAdapter
from spectral_memory_geometry.spectral import covariance, spectral_gap, subspace_overlap
```

## Intended next steps

1. Replace the tiny model with a transformer block hook.
2. Run memory writes through LoRA/adapters at selected layers.
3. Track layerwise memory gaps and cross-residue.
4. Add targeted forgetting by damping or projecting the memory subspace.
5. Measure relearning work after behavioral forgetting.

## Repository map

```text
SPEC.md                         formal research and engineering specification
METRICS.md                      telemetry definitions and formulas
EXPERIMENTS.md                  falsifiable experiment plan
src/spectral_memory_geometry/   implementation package
scripts/run_synthetic_memory.py runnable demo
tests/                          smoke tests
```

