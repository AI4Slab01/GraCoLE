"""Edit PARAMS, then run this file to train the graph FLARE-P model."""

from __future__ import annotations

import argparse
from pathlib import Path

from training import train

ROOT = Path(__file__).resolve().parent
PARAMS = {
    "data_dir": str(ROOT),
    "output_dir": str(ROOT / "outputs" / "run_001"),
    "latent_dim": 6,
    "window_size": 3,
    "segments": 10,
    "graph_width": 48,
    "graph_layers": 2,
    "graph_frame_batch": 64,
    "decoder_width": 48,
    "decoder_layers": 2,
    "decoder_candidate_neighbors": 40,
    "reconstruction_frames": 2,
    "formal_batch_size": 8,
    "formal_full_batch_size": 4,
    "posttrain_batch_size": 4,
    "hidden_activation": "elu",
    "energy_degree": 3,
    "dynamics_degree": 2,
    "seed": 0,
    "device": "auto",
    "formal_epochs": 1000,
    "formal_lr": 1e-4,
    "sindy_lr": 1e-3,
    "posttrain_epochs": 300,
    "posttrain_lr": 1e-4,
    "max_grad_norm": 1.0,
    "formal_weights": {
        "sigma": 1.0,
        "psi": 0.10,
        "align": 0.00,
        "d_eff": 0.05,
        "d_nonnegative": 0.05,
        "z_sindy": 0.10,
        "rec": 0.01,
        "sparse": 1e-5,
    },
    "post_weights": {
        "sigma": 1.0,
        "psi": 0.10,
        "align": 0.00,
        "d_eff": 0.05,
        "d_nonnegative": 0.05,
        "z_sindy": 0.10,
    },
    "sequential_thresholding": True,
    "threshold_warmup": 200,
    "threshold_frequency": 200,
    "energy_threshold": 0.03,
    "dynamics_threshold": 0.03,
    "collapse_guard_enabled": True,
    "collapse_guard_dec_increase": 3.0,
    "collapse_guard_rollout_increase": 3.0,
    "collapse_guard_sindy_increase": 3.0,
    "collapse_guard_min_sindy_ref": 1e-8,
    "collapse_guard_lr_decay": 0.5,
    "collapse_guard_max_consecutive": 3,
}


def main():
    parser = argparse.ArgumentParser(description="Train graph FLARE-P")
    parser.add_argument("--latent-dim", type=int)
    parser.add_argument("--window-size", type=int)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--formal-epochs", type=int)
    parser.add_argument("--posttrain-epochs", type=int)
    args = parser.parse_args()
    config = dict(PARAMS)
    for key, value in vars(args).items():
        if value is not None:
            config[key] = str(value) if isinstance(value, Path) else value
    if config["formal_epochs"] < 1 or config["posttrain_epochs"] < 0:
        parser.error("formal_epochs must be >=1 and posttrain_epochs >=0")
    if config["graph_frame_batch"] < 1:
        parser.error("graph_frame_batch must be >=1")
    if any(config[key] < 1 for key in
           ("formal_batch_size", "formal_full_batch_size", "posttrain_batch_size")):
        parser.error("All path batch sizes must be >=1")
    print(f"Best checkpoint: {train(config)}")


if __name__ == "__main__":
    main()
