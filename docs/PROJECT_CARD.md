# SPECTRALMEM Project Card

## One-line thesis

Memory writing is controlled deformation of the geometry of future inference and future learning.

## Research object

SPECTRALMEM studies whether memories can be written, stabilized, handled, and erased as spectrally gapped subspaces inside model activations or adapter channels.

## Primary hypothesis

Spectral-gap-regularized memory writes are more robust, more local, and more controllably forgettable than ordinary low-rank writes.

## Implementation proxy

A low-rank adapter writes a hidden-state deformation. Spectral telemetry checks whether the memory channel opens a detectable eigengap in the rank-space covariance. Targeted damping checks whether the memory has localized in the intended subspace.

## Key observables

- Recall accuracy on written memories.
- Retain accuracy on unrelated examples.
- Active-rank spectral gap.
- Normalized spectral gap.
- Memory/retain subspace overlap.
- Adapter orthogonality error.
- Recall decay under targeted damping.
- Relearning work after damping or removal.

## What would falsify the first claim

The claim weakens if spectral-gap regularization fails to improve robustness, localization, damping selectivity, or relearning-work separation relative to an ordinary low-rank adapter under controlled compute and parameter budgets.
