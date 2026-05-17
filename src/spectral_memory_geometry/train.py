from __future__ import annotations

from itertools import cycle
from typing import Any

import torch
from torch import nn

from .adapters import SpectralMemoryAdapter
from .config import MemoryExperimentConfig
from .datasets import make_synthetic_memory_data
from .models import TinyMemoryClassifier
from .spectral import (
    differentiable_gap_loss,
    memory_spectral_report,
    orthogonality_error,
    principal_subspace,
)


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(dim=-1) == y).float().mean().detach().cpu())


def _batch(loader_iter: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return next(loader_iter)


def train_base_model(model: TinyMemoryClassifier, data, cfg: MemoryExperimentConfig) -> None:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.base_lr)
    loader = cycle(data.retain_loader(cfg.batch_size, shuffle=True))
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(cfg.base_steps):
        x, y = _batch(loader)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model.base_forward(x), y)
        loss.backward()
        opt.step()


def write_memory(model: TinyMemoryClassifier, data, cfg: MemoryExperimentConfig) -> list[dict[str, float]]:
    adapter = SpectralMemoryAdapter(cfg.hidden_dim, cfg.rank, scale=cfg.adapter_scale)
    adapter.to(cfg.device)
    model.attach_adapter(adapter)
    model.freeze_base()

    opt = torch.optim.Adam(adapter.parameters(), lr=cfg.adapter_lr)
    loss_fn = nn.CrossEntropyLoss()
    retain_iter = cycle(data.retain_loader(cfg.batch_size, shuffle=True))
    memory_iter = cycle(data.memory_loader(min(cfg.batch_size, cfg.memory_samples), shuffle=True))
    history: list[dict[str, float]] = []

    for step in range(cfg.write_steps):
        mx, my = _batch(memory_iter)
        rx, ry = _batch(retain_iter)
        opt.zero_grad(set_to_none=True)

        m_logits = model(mx)
        r_logits = model(rx)
        recall_loss = loss_fn(m_logits, my)
        retain_loss = loss_fn(r_logits, ry)

        m_states = model.hidden(mx, adapted=True)
        r_states = model.hidden(rx, adapted=True)
        gap_loss = differentiable_gap_loss(m_states, r_states, cfg.rank)
        orth_loss = adapter.orthogonality_penalty()

        loss = (
            recall_loss
            + cfg.retain_weight * retain_loss
            + cfg.orth_weight * orth_loss
            + cfg.gap_weight * gap_loss
        )
        loss.backward()
        opt.step()

        if step == 0 or (step + 1) % max(1, cfg.write_steps // 5) == 0:
            history.append(evaluate(model, data, cfg, step=step + 1))

    return history


@torch.no_grad()
def evaluate(model: TinyMemoryClassifier, data, cfg: MemoryExperimentConfig, step: int = -1) -> dict[str, float]:
    model.eval()
    retain_logits = model(data.retain_x)
    memory_logits = model(data.memory_x)
    noisy_logits = model(data.noisy_memory_x)
    base_memory_logits = model.base_forward(data.memory_x)

    mem_states = model.hidden(data.memory_x, adapted=True)
    retain_states = model.hidden(data.retain_x, adapted=True)
    report = memory_spectral_report(mem_states, retain_states, cfg.rank)

    _, mem_basis, _ = principal_subspace(mem_states, cfg.rank)
    damp_memory_logits = model(data.memory_x, damp_basis=mem_basis, damp_alpha=1.0)
    damp_retain_logits = model(data.retain_x, damp_basis=mem_basis, damp_alpha=1.0)

    metrics = {
        "step": float(step),
        "retain_acc": _accuracy(retain_logits, data.retain_y),
        "memory_acc": _accuracy(memory_logits, data.memory_y),
        "noisy_memory_acc": _accuracy(noisy_logits, data.memory_y),
        "base_memory_acc": _accuracy(base_memory_logits, data.memory_y),
        "damped_memory_acc": _accuracy(damp_memory_logits, data.memory_y),
        "damped_retain_acc": _accuracy(damp_retain_logits, data.retain_y),
        **report,
    }
    if model.adapter is not None:
        metrics["up_orth_error"] = float(orthogonality_error(model.adapter.up.weight).cpu())
        metrics["down_orth_error"] = float(orthogonality_error(model.adapter.down.weight, rows=True).cpu())
    return metrics


def run_experiment(cfg: MemoryExperimentConfig) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    data = make_synthetic_memory_data(
        seed=cfg.seed,
        input_dim=cfg.input_dim,
        num_classes=cfg.num_classes,
        retain_samples=cfg.retain_samples,
        memory_samples=cfg.memory_samples,
        noise_std=cfg.noise_std,
        device=cfg.device,
    )
    model = TinyMemoryClassifier(cfg.input_dim, cfg.hidden_dim, cfg.num_classes).to(cfg.device)
    train_base_model(model, data, cfg)
    pre_write = evaluate(model, data, cfg, step=0)
    history = write_memory(model, data, cfg)
    final = evaluate(model, data, cfg, step=cfg.write_steps)
    return {"config": cfg, "pre_write": pre_write, "history": history, "final": final}
