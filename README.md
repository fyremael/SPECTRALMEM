# SPECTRALMEM

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-informational)
![Status](https://img.shields.io/badge/status-research%20prototype-7c3aed)
![Geometry](https://img.shields.io/badge/thesis-memory%20as%20geometry-111827)

**Spectrally gapped memory writing for transformer research.**

> **Memory writing is controlled deformation of the geometry of future inference and future learning.**

SPECTRALMEM turns that thesis into an implementation scaffold. It provides low-rank memory adapters, spectral telemetry, synthetic memory-writing experiments, and a Simply/JAX hook path for inserting spectrally gapped memory channels into transformer hidden layers.

The first concrete hypothesis is:

> Spectral-gap-regularized memory writes are more robust, more local, and more controllably forgettable than ordinary low-rank writes.

## Why this exists

A model can remember behaviorally, representationally, and geometrically. The geometric claim is stronger: a memory is stable when future inference and future learning bend through a protected, retrievable, low-interference subspace.

SPECTRALMEM asks whether this can be engineered directly:

```text
write memory       -> create a low-rank hidden-state deformation
stabilize memory   -> open a spectral gap around the memory subspace
handle memory      -> damp, ablate, route, or protect that gapped subspace
measure memory     -> track recall, retain accuracy, gap, drift, overlap, relearning work
```

## Repository map

```text
SPEC.md                         formal research and engineering specification
METRICS.md                      telemetry definitions and formulas
EXPERIMENTS.md                  falsifiable experiment plan
src/spectral_memory_geometry/   PyTorch implementation package
scripts/run_synthetic_memory.py runnable synthetic memory-writing demo
overlay/                        Simply-compatible overlay files
patches/                        patch bundle for google-deepmind/simply
docs/                           project card, roadmap, implementation notes
tests/                          smoke tests
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
```

Optional JAX support:

```bash
pip install -e '.[jax,test]'
```

## Quick synthetic run

```bash
python scripts/run_synthetic_memory.py --steps 300 --rank 8 --gap-weight 0.05
```

The script trains a tiny frozen-base classifier plus a low-rank adapter to write new cue-target memories while preserving retain-set behavior. It logs memory recall, retain accuracy, activation spectral gap, subspace overlap, orthogonality error, and a relearning-work proxy.

## Core API

```python
from spectral_memory_geometry.adapters import SpectralMemoryAdapter
from spectral_memory_geometry.spectral import covariance, spectral_gap, subspace_overlap
```

The adapter implements the memory-write proxy:

```text
z     = x A
delta = f(z) B
y     = x + scale * delta / rank
```

The telemetry computes a masked rank-space covariance spectrum:

```text
C_z = Cov(z | memory_mask)
gap = lambda_k(C_z) - lambda_{k+1}(C_z)
```

## Simply transformer hook path

SPECTRALMEM includes an overlay and patch bundle for [`google-deepmind/simply`](https://github.com/google-deepmind/simply). Apply it inside a Simply checkout:

```bash
cp -R /path/to/SPECTRALMEM/overlay/* /path/to/simply/
cd /path/to/simply
git apply /path/to/SPECTRALMEM/patches/0001-add-spectral-memory-hooks.patch
```

Then run the toy hook experiment:

```bash
python overlay/scripts/run_spectral_memory_hooks.py --steps 25
```

## Research program

SPECTRALMEM is built around four measurable claims:

1. **Writing:** a memory write should increase target recall and create a visible spectral gap in the adapter/activation subspace.
2. **Retention:** unrelated retain accuracy should remain stable when the memory subspace is well-isolated.
3. **Damping:** targeted damping of the memory subspace should reduce recall more than retain performance.
4. **Relearning work:** true geometric erasure should require more gradient work to relearn than behavioral suppression alone.

## Status

This is a research prototype. The PyTorch synthetic scaffold and telemetry are intended to be small, inspectable, and easy to falsify. The Simply hook path is the next transformer-scale experimental seam.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

Apache-2.0. See [`LICENSE`](LICENSE).
