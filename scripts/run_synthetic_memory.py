#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from spectral_memory_geometry.config import MemoryExperimentConfig
from spectral_memory_geometry.train import run_experiment


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run spectrally gapped memory-write toy experiment.")
    p.add_argument("--steps", type=int, default=300, help="memory-write steps")
    p.add_argument("--base-steps", type=int, default=300, help="base retain-task training steps")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--gap-weight", type=float, default=0.05)
    p.add_argument("--orth-weight", type=float, default=0.01)
    p.add_argument("--retain-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/synthetic_memory_metrics.json"))
    p.add_argument("--threads", type=int, default=1, help="torch CPU thread count for reproducible small runs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    cfg = MemoryExperimentConfig(
        seed=args.seed,
        write_steps=args.steps,
        base_steps=args.base_steps,
        rank=args.rank,
        gap_weight=args.gap_weight,
        orth_weight=args.orth_weight,
        retain_weight=args.retain_weight,
        device=args.device,
    )
    result = run_experiment(cfg)
    serializable = {
        "config": asdict(cfg),
        "pre_write": result["pre_write"],
        "history": result["history"],
        "final": result["final"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(serializable, indent=2))
    print(json.dumps(serializable["final"], indent=2))
    print(f"\nWrote metrics to {args.out}")


if __name__ == "__main__":
    main()
