"""Plot local/full training and validation curves from a FLARE-P history.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _points(rows, field, metric):
    result = []
    for row in rows:
        values = row.get(field)
        if isinstance(values, dict) and metric in values:
            result.append((int(row["epoch"]) + 1, float(values[metric])))
    return result


def _draw(ax, points, label, color, linestyle="-", marker=None):
    if points:
        x, y = zip(*points)
        ax.plot(x, y, label=label, color=color, ls=linestyle,
                marker=marker, ms=4, lw=1.6)


def plot_losses(history_path: Path, output_path: Path) -> tuple[Path, Path]:
    history = json.loads(history_path.read_text(encoding="utf-8"))
    config_path = history_path.with_name("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    segments = max(int(config.get("segments", 10)), 1)
    phases = [
        ("Formal training", history.get("formal_train", []), history.get("formal", [])),
        ("Posttraining", history.get("posttrain_train", []), history.get("posttrain", [])),
    ]
    phases = [phase for phase in phases if phase[1]]
    if not phases:
        raise ValueError(f"No training records in {history_path}")
    fig, axes = plt.subplots(2, len(phases), figsize=(8 * len(phases), 8),
                             squeeze=False, constrained_layout=True)
    for column, (title, train, validation) in enumerate(phases):
        loss_ax, sigma_ax = axes[:, column]
        local_loss = _points(train, "local", "total")
        full_loss = _points(train, "full_path", "total")
        full_by_epoch = dict(full_loss)
        combined_loss = [
            (epoch, ((segments * value + full_by_epoch[epoch]) / (segments + 1)
                     if epoch in full_by_epoch else value))
            for epoch, value in local_loss
        ]
        _draw(loss_ax, local_loss, "Train local loss", "#0072B2")
        _draw(loss_ax, full_loss, "Train full loss", "#D55E00")
        if full_loss:
            _draw(loss_ax, combined_loss, "Train weighted loss", "#222222")
        val_loss = [(int(row["epoch"]) + 1, float(row["val_loss"]))
                    for row in validation if "val_loss" in row]
        _draw(loss_ax, val_loss, "Validation weighted loss", "#6A3D9A", "--", "o")
        _draw(sigma_ax, _points(train, "local", "sigma"), "Train local sigma", "#0072B2")
        _draw(sigma_ax, _points(train, "full_path", "sigma"), "Train full sigma", "#D55E00")
        _draw(sigma_ax, _points(validation, "val_local", "sigma"),
              "Validation local sigma", "#0072B2", "--", "o")
        _draw(sigma_ax, _points(validation, "val_full", "sigma"),
              "Validation full sigma", "#D55E00", "--", "o")
        if column == 0:
            rejected = history.get("formal_rejected", [])
            for j, item in enumerate(rejected):
                for ax in (loss_ax, sigma_ax):
                    ax.axvline(int(item["epoch"]) + 1, color="#CC0000",
                               ls=":", lw=1.1, alpha=0.55,
                               label="Rollback" if j == 0 else None)
        for ax, ylabel in ((loss_ax, "Weighted loss"), (sigma_ax, "Stress loss")):
            ax.set_title(f"{title}: {ylabel}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(pdf_path)
    plt.close(fig)
    return output_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot FLARE-P loss history")
    parser.add_argument("--history", type=Path, required=True,
                        help="Path to the run's history.json")
    parser.add_argument("--output", type=Path,
                        help="Output PNG; defaults to loss_curves.png beside history.json")
    args = parser.parse_args()
    output = args.output or args.history.with_name("loss_curves.png")
    for filename in plot_losses(args.history, output):
        print(filename)


if __name__ == "__main__":
    main()
