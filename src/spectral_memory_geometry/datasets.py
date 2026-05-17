from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class SyntheticMemoryData:
    retain_x: torch.Tensor
    retain_y: torch.Tensor
    memory_x: torch.Tensor
    memory_y: torch.Tensor
    noisy_memory_x: torch.Tensor

    def retain_loader(self, batch_size: int, shuffle: bool = True) -> DataLoader:
        return DataLoader(TensorDataset(self.retain_x, self.retain_y), batch_size=batch_size, shuffle=shuffle)

    def memory_loader(self, batch_size: int, shuffle: bool = True) -> DataLoader:
        return DataLoader(TensorDataset(self.memory_x, self.memory_y), batch_size=batch_size, shuffle=shuffle)


def make_synthetic_memory_data(
    *,
    seed: int,
    input_dim: int,
    num_classes: int,
    retain_samples: int,
    memory_samples: int,
    noise_std: float,
    device: str = "cpu",
) -> SyntheticMemoryData:
    """Create a toy classification task with retain data and new memories.

    Retain data is generated from a random teacher. Memory data is deliberately
    remapped to target labels that often conflict with the teacher. The adapter
    must write those new associations while preserving retain behavior.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    teacher = torch.randn(input_dim, num_classes, generator=g)

    retain_x = torch.randn(retain_samples, input_dim, generator=g)
    retain_y = (retain_x @ teacher).argmax(dim=-1)

    # Memory cues are normalized random anchors. Labels are shifted away from
    # the teacher prediction to force actual writing rather than passive recall.
    memory_x = torch.randn(memory_samples, input_dim, generator=g)
    teacher_y = (memory_x @ teacher).argmax(dim=-1)
    shifts = torch.randint(1, num_classes, (memory_samples,), generator=g)
    memory_y = (teacher_y + shifts) % num_classes

    noisy_memory_x = memory_x + noise_std * torch.randn(memory_x.shape, generator=g)

    return SyntheticMemoryData(
        retain_x=retain_x.to(device),
        retain_y=retain_y.to(device),
        memory_x=memory_x.to(device),
        memory_y=memory_y.to(device),
        noisy_memory_x=noisy_memory_x.to(device),
    )
