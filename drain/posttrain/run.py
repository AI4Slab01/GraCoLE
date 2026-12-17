"""Configure and run macro-only FLARE-P postprocessing on the prepared KFS split."""
from __future__ import annotations

import argparse
from pathlib import Path
from fit import train

ROOT = Path(__file__).resolve().parent
PARAMS = {
    "checkpoint": str(Path("/Users/zhuyi/Downloads/best (3).pt")),
    "data_dir": str(ROOT / "data"),
    "output_dir": str(ROOT / "outputs"),
    "seed": 0,
    "device": "auto",
    "stage1_epochs": 200,
    "stage2_epochs": 1000,
    "stage1_lr": 0.1,
    "stage2_lr": 0.1,
    "max_backtracking": 20,
    "log_every": 20,
    "z0_init_ridge": 10.0,
    "stage1_checkpoint": None,
    "stage2_prune_every": 400,
    "stage2_prune_threshold": 0.01,
    "loss_weights": {
        "full_sigma": 1.0,
        "increment": 0.0,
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
