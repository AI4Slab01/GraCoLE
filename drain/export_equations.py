"""Export the sparse energy and strain-driven evolution equations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from test_offline import load_model
from training import select_device


def export_equations(checkpoint, output, device_name="cpu"):
    model, norm, _ = load_model(Path(checkpoint), select_device(device_name))
    energy = model.energy
    dynamics = model.dynamics
    ec = (energy.sparse.coefficients * energy.sparse.mask).detach().cpu().numpy()[:, 0]
    dc = (dynamics.sparse.coefficients * dynamics.sparse.mask).detach().cpu().numpy()
    n = dynamics.library.size
    terms = dynamics.library.labels
    info = {
        "coordinate_definitions": {
            "ev": f"eps_v_log / {norm.eps_v_scale:.12g}",
            "eq": f"eps_q_log / {norm.eps_q_scale:.12g}",
            "s": f"integral sqrt(d(eps_v_log)^2+d(eps_q_log)^2) / {norm.s_scale:.12g}",
            "z": "causal-window contact graph encoder output",
            "energy_z": "z - z0; z0 is the encoding of this path's initial graph",
        },
        "normalization": norm.to_dict(),
        "free_energy_increment_J_m3": {
            "definition": "Psi_t - Psi_0 = p0*eps_v_log + q0*eps_q_log + psi_scale*P(ev,eq,z-z0)",
            "prefactor": norm.psi_scale,
            "terms": [{"term": term, "coefficient": float(coefficient)}
                      for term, coefficient in zip(energy.library.labels, ec)
                      if coefficient != 0.0],
            "initial_stress": "p0 and q0 are read from each path's initial frame in Pa",
        },
        "dynamics": {
            "definition": "dz = G_v(ev,eq,z) d(ev) + G_q(ev,eq,z) d(eq) + H(ev,eq,z) d(s)",
            "coordinates": [
                {"z_index": i, **{
                    field: [{"term": term, "coefficient": float(dc[offset + j, i])}
                            for j, term in enumerate(terms) if dc[offset + j, i] != 0.0]
                    for field, offset in (("G_v", 0), ("G_q", n), ("H", 2 * n))
                }}
                for i in range(model.latent_dim)
            ],
        },
        "stress": "sigma=[p,q]=exp(eps_v_log)*partial(Psi_increment)/partial([eps_v_log,eps_q_log]) at fixed z",
        "dissipation": "D_increment=-integral(partial(Psi_increment)/partial(z) . dz)",
        "absolute_energy": "Add the measured path-specific Psi_0 after inference when needed.",
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export_equations(args.checkpoint, args.output))


if __name__ == "__main__":
    main()
