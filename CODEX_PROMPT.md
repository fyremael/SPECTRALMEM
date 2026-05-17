# Codex Prompt Pack: Spectral Memory Geometry

You are implementing the next revision of `spectral_memory_geometry`.

## Mission

Extend the starter package into a transformer-ready experimental harness for the thesis:

> Memory writing is controlled deformation of the geometry of future inference and future learning.

## Priority 1: Transformer hooks

Implement layer hooks for HuggingFace decoder-only models that can:

1. capture hidden states for memory and retain sets;
2. insert `SpectralMemoryAdapter` at chosen layers;
3. train only adapter parameters;
4. export per-layer spectral telemetry.

## Priority 2: Gap-aware forgetting

Add targeted activation and adapter-weight interventions:

1. activation damping: `h -> h - alpha U U^T h`;
2. adapter damping: scale singular directions of `B A`;
3. report memory/retain degradation curves.

## Priority 3: Relearning work

Implement a relearning harness that starts from a forgotten checkpoint and measures:

1. steps to recover recall;
2. Euclidean update energy;
3. empirical-Fisher update energy;
4. gap reopening speed.

## Style

Maintain clear docstrings, deterministic seeds, small reproducible tests, and explicit mathematical comments near implementation points.
