"""Plot both postprocessing stages from a saved history.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(history_path: Path, output: Path) -> Path:
    history = json.loads(history_path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    first = history["stage1"]
    second = history["stage2"]
    axes[0, 0].plot([r["epoch"] for r in first], [r["loss"] for r in first], label="Train")
    axes[0, 0].set_title("Free initial states: weighted loss")
    for ax, metric, title in ((axes[0, 1], "loss", "Initial map: weighted loss"),
                              (axes[1, 0], "full_sigma", "Initial map: full stress loss"),
                              (axes[1, 1], "increment", "Initial map: stress increment loss")):
        ax.plot([r["epoch"] for r in second],
                [r["train"][metric] for r in second], label="Train")
        ax.plot([r["epoch"] for r in second],
                [r["validation"][metric] for r in second], label="Validation")
        ax.set_title(title)
        for record in second:
            if record.get("pruned") is not None:
                ax.axvline(record["epoch"], color="gray", alpha=0.35, linewidth=1)
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(plot(args.history, args.output or args.history.with_name("loss_curves.png")))


if __name__ == "__main__":
    main()
