"""Evaluate full-path offline predictions for a train or validation split."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from data_utils import FAMILIES
from test_offline import predict


def evaluate(checkpoint, data_dir, split, output_dir, device="cpu"):
    files = sorted((Path(data_dir) / split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(Path(data_dir) / split)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for file in files:
        output = output_dir / f"{file.stem}_prediction.csv"
        predict(checkpoint, file, output, device)
        with output.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        record = {"path": file.stem}
        for label, predicted, actual in (
            ("p", "p_pred_Pa", "p_Pa_true"),
            ("q", "q_pred_Pa", "q_Pa_true"),
            ("psi", "free_energy_pred_J_m3", "free_energy_J_m3_true"),
            ("d_rate", "dissipation_rate_pred_W_m3", "dissipation_rate_W_m3_true"),
        ):
            y_pred = np.asarray([float(row[predicted]) for row in rows])
            y_actual = np.asarray([float(row[actual]) for row in rows])
            if label == "d_rate":
                y_pred, y_actual = y_pred[1:], y_actual[1:]
            rmse = float(np.sqrt(np.mean((y_pred - y_actual) ** 2)))
            record[f"{label}_rmse"] = rmse
            record[f"{label}_relative_rmse"] = rmse / max(float(np.sqrt(np.mean(y_actual ** 2))), 1e-12)
        summary.append(record)
    for family in FAMILIES:
        members = [record for record in summary if record["path"].startswith(family + "_")]
        if members:
            summary.append({
                "path": f"{family}_mean",
                **{key: float(np.mean([record[key] for record in members]))
                   for key in summary[0] if key != "path"},
            })
    filename = output_dir / "summary.csv"
    with filename.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return filename


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    print(evaluate(args.checkpoint, args.data_dir, args.split, args.output_dir, args.device))


if __name__ == "__main__":
    main()
