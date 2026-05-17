#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from spectral_memory_geometry.config import MemoryExperimentConfig
from spectral_memory_geometry.train import run_experiment


def main() -> None:
    p = argparse.ArgumentParser(description="Run baseline-vs-gap ablation for spectral memory writes.")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--base-steps", type=int, default=200)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--retain-weight", type=float, default=0.2)
    p.add_argument("--orth-weight", type=float, default=0.001)
    p.add_argument("--gap-weight", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("runs/ablation.json"))
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    configs = {
        "ordinary_adapter": MemoryExperimentConfig(
            seed=args.seed,
            write_steps=args.steps,
            base_steps=args.base_steps,
            rank=args.rank,
            retain_weight=args.retain_weight,
            orth_weight=args.orth_weight,
            gap_weight=0.0,
        ),
        "gap_regularized_adapter": MemoryExperimentConfig(
            seed=args.seed,
            write_steps=args.steps,
            base_steps=args.base_steps,
            rank=args.rank,
            retain_weight=args.retain_weight,
            orth_weight=args.orth_weight,
            gap_weight=args.gap_weight,
        ),
    }
    output = {}
    for name, cfg in configs.items():
        result = run_experiment(cfg)
        output[name] = {
            "config": asdict(cfg),
            "pre_write": result["pre_write"],
            "final": result["final"],
            "history": result["history"],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2))
    print(json.dumps({k: v["final"] for k, v in output.items()}, indent=2))
    print(f"\nWrote ablation metrics to {args.out}")


if __name__ == "__main__":
    main()
