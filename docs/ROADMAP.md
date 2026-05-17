# Roadmap

## Phase 0 — Scaffold

- Maintain a tiny PyTorch synthetic memory-writing harness.
- Keep all spectral telemetry independently testable.
- Ensure the code can run on CPU for smoke tests.

## Phase 1 — Transformer hooks

- Apply the Simply patch to a local `google-deepmind/simply` checkout.
- Insert adapters after selected FFN residuals.
- Add `spectral_memory_mask` and `spectral_memory_damping_alpha` to batches.
- Log memory gap, retain accuracy, damping curves, and relearning work.

## Phase 2 — Ablations

- Compare ordinary low-rank adapters against spectral-gap adapters.
- Sweep rank, active rank, gap margin, orthogonality weight, damping alpha, and hook layer.
- Measure whether gap predicts paraphrase/noisy-cue recall better than loss alone.

## Phase 3 — Geometric memory handling

- Add targeted subspace damping and projection removal.
- Add retain-preserving damping constraints.
- Measure relearning work after behavioral suppression versus geometric damping.

## Phase 4 — MODULUS/AETHER connection

- Treat memory writes as controlled geometric deformation.
- Treat memory shards as spectral subspaces with health scores.
- Add routing policies that prefer high-gap, low-overlap memory channels.
