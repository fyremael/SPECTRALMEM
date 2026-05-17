from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryExperimentConfig:
    """Configuration for the synthetic memory-write experiment.

    The default problem is deliberately small. It is intended to validate the
    geometry and telemetry before plugging the adapter into a transformer.
    """

    seed: int = 13
    input_dim: int = 32
    hidden_dim: int = 64
    num_classes: int = 16
    retain_samples: int = 512
    memory_samples: int = 64
    rank: int = 8
    adapter_scale: float = 0.5
    base_steps: int = 300
    write_steps: int = 300
    batch_size: int = 64
    base_lr: float = 3e-3
    adapter_lr: float = 5e-3
    retain_weight: float = 1.0
    orth_weight: float = 1e-2
    gap_weight: float = 5e-2
    cross_weight: float = 1e-2
    noise_std: float = 0.05
    device: str = "cpu"
