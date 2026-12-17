"""Offline FLARE-P rollout from a path's initial contact graph and strain history."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from data_utils import Normalization, load_path
from training import build_model, select_device


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    norm = Normalization.from_dict(checkpoint["normalization"])
    model = build_model(checkpoint["config"], norm)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, norm, checkpoint


def _csv_strain(filename):
    with filename.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    t = np.asarray([float(row["t"]) for row in rows], np.float64)
    eps = np.asarray([[float(row["eps_v_log"]), float(row["eps_q_log"])]
                      for row in rows], np.float32)
    return t, eps


def predict(checkpoint_path, input_path, output_path, device_name="auto", reference_path=None):
    device = select_device(device_name)
    model, norm, checkpoint = load_model(checkpoint_path, device)
    input_path = Path(input_path)
    if input_path.suffix == ".npz":
        path = load_path(input_path)
        t, eps_np = path.t, path.eps
        truth = {
            "p_Pa_true": path.stress[:, 0],
            "q_Pa_true": path.stress[:, 1],
            "free_energy_J_m3_true": path.psi + path.psi0,
            "delta_free_energy_J_m3_true": path.psi,
            "dissipation_rate_W_m3_true": path.d_rate,
        }
    elif input_path.suffix == ".csv":
        if reference_path is None:
            raise ValueError("CSV strain paths require --reference with an initial graph .npz")
        path = load_path(reference_path)
        t, eps_np = _csv_strain(input_path)
        truth = {}
    else:
        raise ValueError("Input must be .npz or CSV")
    if (len(t) < 2 or np.any(np.diff(t) <= 0) or eps_np.shape != (len(t), 2)
            or np.max(np.abs(eps_np[0])) > 1e-6 or not np.isfinite(eps_np).all()):
        raise ValueError("Invalid compression-positive logarithmic strain path")
    if path.particle_count != checkpoint["particle_count"]:
        raise ValueError("Particle count differs from checkpoint")
    eps = torch.as_tensor(eps_np, device=device)
    initial_stress = torch.as_tensor(path.stress[0], device=device)
    with torch.no_grad():
        z0 = model.encode_initial(path, device)
        z_roll = model.dynamics.rollout(z0, eps)
    stress, delta_psi = model.energy.stress_and_energy(
        eps, z_roll, z0, initial_stress, create_graph=False
    )
    d_increment = model.energy.interval_dissipation(
        eps, z_roll, z0, initial_stress, create_graph=False
    )
    stress_np = stress.detach().cpu().numpy()
    delta_np = delta_psi.detach().cpu().numpy()
    d_inc_np = d_increment.detach().cpu().numpy()
    d_rate = np.zeros(len(t), np.float64)
    d_rate[1:] = d_inc_np / np.diff(t)
    columns = {
        "t": t, "eps_v_log": eps_np[:, 0], "eps_q_log": eps_np[:, 1],
        "p_pred_Pa": stress_np[:, 0], "q_pred_Pa": stress_np[:, 1],
        "delta_free_energy_pred_J_m3": delta_np,
        "free_energy_pred_J_m3": delta_np + path.psi0,
        "dissipation_rate_pred_W_m3": d_rate,
    }
    columns.update(truth)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
    path.release_edges()
    return output_path


def main():
    parser = argparse.ArgumentParser(description="FLARE-P graph offline rollout")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path,
                        help="Initial graph .npz, required if --input is CSV")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    print(predict(args.checkpoint, args.input, args.output, args.device, args.reference))


if __name__ == "__main__":
    main()
