"""Run the existing two-stage postprocessor with L-BFGS in stage two."""
from __future__ import annotations

import argparse
from pathlib import Path
from fit import train

ROOT = Path(__file__).resolve().parent
PARAMS = {
    "checkpoint": str(ROOT.parent / "retrain1" / "best3.pt"),
    "data_dir": str(ROOT.parent / "retrain1" / "data"),
    "output_dir": str(ROOT / "outputs"),
    "seed": 0,
    "device": "auto",
    "stage1_epochs": 200,
    "stage2_epochs": 5000,
    "stage1_lr": 0.5,
    "stage2_lr": 0.5,
    "lbfgs_max_iter": 3,
    "lbfgs_max_eval": 6,
    "lbfgs_history_size": 50,
    "lbfgs_tolerance_grad": 1e-11,
    "lbfgs_tolerance_change": 1e-13,
    "lbfgs_max_rejections": 8,
    "max_backtracking": 20,
    "log_every": 10,
    "z0_init_ridge": 10.0,
    "stage1_checkpoint": None,
    "stage2_prune_every": 300,
    "stage2_prune_threshold": 0.03,
    "loss_weights": {
        "full_sigma": 1.0,
        "increment": 0.005,
        "d_nonnegative": 0.0,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--stage1-epochs", type=int)
    parser.add_argument("--stage2-epochs", type=int)
    parser.add_argument("--stage1-lr", type=float)
    parser.add_argument("--stage2-lr", type=float)
    parser.add_argument("--stage1-checkpoint", type=Path)
    args = parser.parse_args()
    config = dict(PARAMS)
    for key, value in vars(args).items():
        if value is not None:
            config[key] = str(value) if isinstance(value, Path) else value
    print(f"Best postprocessor: {train(config)}", flush=True)


if __name__ == "__main__":
    main()
