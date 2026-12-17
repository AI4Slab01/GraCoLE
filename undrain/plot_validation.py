"""Plot full-t0 offline predictions against every path in a data split.

This command only loads a checkpoint and calls the existing offline predictor;
it does not fit or update any model parameters.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from evaluate import evaluate


PLOTS = (
    ("pressure_p", "Mean stress p", "p", "p_Pa_true", "p_pred_Pa", 1e3, "kPa"),
    ("deviatoric_q", "Deviatoric stress q", "q", "q_Pa_true", "q_pred_Pa", 1e3, "kPa"),
    ("free_energy", "Free energy", "psi", "free_energy_J_m3_true",
     "free_energy_pred_J_m3", 1e3, "kJ/m³"),
    ("dissipation_rate", "Dissipation rate", "d_rate", "dissipation_rate_W_m3_true",
     "dissipation_rate_pred_W_m3", 1e6, "MW/m³"),
)


def _read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty prediction file: {path}")
    return {name: np.asarray([float(row[name]) for row in rows], dtype=np.float64)
            for name in rows[0]}


def plot_validation(
    checkpoint: Path, data_dir: Path, output_dir: Path,
    *, split: str = "validation", device: str = "cpu",
) -> list[Path]:
    paths = sorted((data_dir / split).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(data_dir / split)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = output_dir / "predictions"
    summary_path = evaluate(checkpoint, data_dir, split, prediction_dir, device)
    with summary_path.open("r", newline="", encoding="utf-8") as handle:
        metrics = {row["path"]: row for row in csv.DictReader(handle)}
    predictions = {path.stem: _read_csv(prediction_dir / f"{path.stem}_prediction.csv")
                   for path in paths}
    files: list[Path] = []
    pdf_path = output_dir / f"{split}_all_quantities.pdf"
    with PdfPages(pdf_path) as pdf:
        for slug, title, metric_key, truth_key, prediction_key, scale, unit in PLOTS:
            ncols = 2
            nrows = math.ceil(len(paths) / ncols)
            fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.0 * nrows),
                                     sharex=True, squeeze=False)
            axes_flat = axes.ravel()
            for ax, path in zip(axes_flat, paths):
                data = predictions[path.stem]
                if slug == "pressure_p":
                    x = data["eps_v_log"] * 100.0
                else:
                    x = data["eps_q_log"] * 100.0
                actual = data[truth_key] / scale
                predicted = data[prediction_key] / scale
                ax.plot(x, actual, color="#263238", lw=1.6, label="DEM data")
                ax.plot(x, predicted, color="#D55E00", lw=1.5, ls="--",
                        label="FLARE-P rollout")
                error = float(metrics[path.stem][f"{metric_key}_relative_rmse"])
                ax.set_title(f"{path.stem}   relative RMSE {error:.2f}", fontsize=10)
                ax.set_ylabel(unit)
                ax.grid(True, color="#DDE2E5", lw=0.55)
            for ax in axes_flat[len(paths):]:
                ax.set_visible(False)
            for ax in axes[-1]:
                if ax.get_visible():
                    if slug == "pressure_p":
                        ax.set_xlabel("Volumetric log strain εv (%)")
                    else:
                        ax.set_xlabel("Deviatoric log strain εq (%)")
            fig.suptitle(f"{title} | validation paths | continuous rollout from t₀",
                         fontsize=15, y=0.995)
            handles, labels = axes_flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=2,
                       bbox_to_anchor=(0.5, 0.975), frameon=False)
            fig.subplots_adjust(top=0.935, bottom=0.055, left=0.09, right=0.98,
                                hspace=0.35, wspace=0.22)
            image_path = output_dir / f"{split}_{slug}.png"
            fig.savefig(image_path, dpi=220)
            pdf.savefig(fig)
            plt.close(fig)
            files.append(image_path)
    files.append(pdf_path)
    files.append(summary_path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot FLARE-P validation rollout")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    for path in plot_validation(args.checkpoint, args.data_dir, args.output_dir,
                                split=args.split, device=args.device):
        print(path, flush=True)


if __name__ == "__main__":
    main()
