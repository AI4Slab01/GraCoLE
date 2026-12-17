"""Evaluate the selected postprocessor without fitting any test-path state."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from data import SPLIT_COUNTS, load_split
from fit import device_for
from model import Postprocessor, load_source


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(checkpoint: Path, data_dir: Path, output: Path,
             source_path: Path | None = None, split: str = "all",
             device_name: str = "auto", plots: bool = True) -> Path:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("schema_version") != 1 or "model_state" not in saved:
        raise ValueError("Expected a macro FLARE-P postprocessor checkpoint")
    source_path = Path(source_path or saved["source_checkpoint"]).expanduser().resolve()
    if _hash(source_path) != saved["source_sha256"]:
        raise ValueError("Source graph FLARE-P checkpoint differs from the fitted source")
    source = load_source(source_path)
    model = Postprocessor(source, saved["feature_mean"], saved["feature_std"])
    model.load_state_dict(saved["model_state"])
    device = device_for(device_name)
    model.to(device).eval()
    stress_scale = saved["relative_stress_scale"].numpy()
    increment_scale = saved["relative_increment_scale"].numpy()
    output.mkdir(parents=True, exist_ok=True)
    splits = SPLIT_COUNTS if split == "all" else {split: SPLIT_COUNTS[split]}
    rows = []
    for name in splits:
        paths = load_split(data_dir, name)
        if name in ("train", "validation") and [p.name for p in paths] != saved[f"{name}_ids"]:
            raise ValueError(f"{name} paths differ from the fitted split")
        predictions = []
        for path in paths:
            eps = path.eps[:, None, :].to(device)
            feature = path.features[None, :].to(device)
            initial = path.initial_stress[None, :].to(device)
            with torch.no_grad():
                z0 = model.initial_map(feature)
                stress, z = model.from_z0(eps, z0, initial)
                delta_psi = model.energy.free_energy(eps, z, z0, initial)
                d_stages = model.energy.dissipation_samples(eps, z, z0, model.dynamics)
                d_increment = (d_stages[0] + 2*d_stages[1]
                               + 2*d_stages[2] + d_stages[3]) / 6
            predicted = stress[:, 0].cpu().numpy().astype(np.float64)
            true = path.stress.numpy().astype(np.float64)
            if not np.isfinite(predicted).all():
                raise FloatingPointError(f"Nonfinite prediction for {path.name}")
            diff = predicted - true
            denominator = float(true[0, 0]) * stress_scale
            full_sigma = float(np.mean((diff / denominator)**2))
            increments = np.diff(predicted, axis=0) - np.diff(true, axis=0)
            increment = float(np.mean((increments / (float(true[0, 0]) * increment_scale))**2))
            samples = d_stages.cpu().numpy()
            negative_fraction = float(np.mean(samples < -1e-6))
            predictions.append((path, predicted))
            row = {"split": name, "path": path.name, "full_sigma": full_sigma,
                   "increment_loss": increment,
                   "negative_dissipation_fraction": negative_fraction,
                   "p_rmse_kPa": math.sqrt(float(np.mean(diff[:, 0]**2))) / 1000,
                   "q_rmse_kPa": math.sqrt(float(np.mean(diff[:, 1]**2))) / 1000}
            rows.append(row)
            filename = output / "predictions" / name / f"{path.name}.csv"
            filename.parent.mkdir(parents=True, exist_ok=True)
            with filename.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("eps_v_log", "eps_q_log", "p_true_Pa", "p_pred_Pa",
                                 "q_true_Pa", "q_pred_Pa", "delta_psi_pred_J_m3",
                                 "dissipation_increment_pred_J_m3"))
                for i in range(len(eps)):
                    writer.writerow((float(path.eps[i, 0]), float(path.eps[i, 1]),
                                     true[i, 0], predicted[i, 0], true[i, 1], predicted[i, 1],
                                     float(delta_psi[i, 0]),
                                     float(d_increment[i - 1, 0]) if i else 0.0))
        if plots:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plot_dir = output / "plots"
            plot_dir.mkdir(exist_ok=True)
            for start in range(0, len(predictions), 4):
                fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
                for col, (path, predicted) in enumerate(predictions[start:start + 4]):
                    for component, label in enumerate(("p", "q")):
                        x = path.eps[:, component].numpy() * 100
                        ax = axes[component, col]
                        ax.plot(x, path.stress[:, component].numpy() / 1000, label="Measured")
                        ax.plot(x, predicted[:, component] / 1000, "--", label="Predicted")
                        ax.set_ylabel(f"{label} (kPa)")
                        ax.set_xlabel("Volumetric log strain εv (%)" if component == 0
                                      else "Deviatoric log strain εq (%)")
                        ax.grid(alpha=0.25)
                    axes[0, col].set_title(path.name)
                for col in range(len(predictions[start:start + 4]), 4):
                    axes[0, col].set_visible(False)
                    axes[1, col].set_visible(False)
                axes[0, 0].legend()
                fig.savefig(plot_dir / f"{name}_{start//4 + 1}.png", dpi=150)
                plt.close(fig)
    summary = output / "summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {name: {key: float(np.mean([row[key] for row in rows if row["split"] == name]))
                    for key in ("full_sigma", "increment_loss", "negative_dissipation_fraction",
                                "p_rmse_kPa", "q_rmse_kPa")}
             for name in splits}
    (output / "means.json").write_text(json.dumps(means, indent=2) + "\n", encoding="utf-8")
    for name in ("train", "validation", "test"):
        if name in means:
            metrics = means[name]
            print(f"{name} ({sum(row['split'] == name for row in rows)} paths): "
                  f"full_sigma={metrics['full_sigma']:.6g} "
                  f"increment={metrics['increment_loss']:.6g} "
                  f"p_rmse={metrics['p_rmse_kPa']:.6g} kPa "
                  f"q_rmse={metrics['q_rmse_kPa']:.6g} kPa "
                  f"negative_dissipation={metrics['negative_dissipation_fraction']:.6g}",
                  flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or args.checkpoint.parent / "evaluation"
    print(evaluate(args.checkpoint, args.data_dir, output, args.source,
                   args.split, args.device, not args.no_plots))


if __name__ == "__main__":
    main()
