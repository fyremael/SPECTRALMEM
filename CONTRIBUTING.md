# Contributing

SPECTRALMEM is an early research prototype. Contributions should preserve the core value of the repository: small, falsifiable experiments with clear telemetry.

## Preferred contribution types

- New diagnostics with tests.
- Cleaner synthetic tasks for memory writing, damping, and relearning work.
- Simply/JAX integration improvements.
- Ablation scripts with reproducible seeds.
- Documentation that clarifies mathematical assumptions or failure modes.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
pytest -q
```

## Pull request expectations

A good PR explains:

1. What claim the change helps test.
2. Which metric should move if the claim is true.
3. Which test or script exercises the change.
4. Any known limitations.

## Style

Prefer direct, readable code over framework cleverness. Keep experiments small enough to run locally unless the PR is explicitly about scale.
