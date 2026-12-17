"""Export the selected macro-only initial map, dynamics, and free energy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import torch

from model import Postprocessor, load_source


def labels(powers, names):
    result = []
    for row in powers.tolist():
        terms = [f"{name}^{power}" if power > 1 else name
                 for name, power in zip(names, row) if power]
        result.append("*".join(terms) if terms else "1")
    return result


def terms(coefficients, mask, labels_):
    return [{"term": label, "coefficient": float(coefficient)}
            for label, coefficient, active in zip(labels_, coefficients, mask) if active]


def export(checkpoint: Path, output: Path, source_path: Path | None = None) -> Path:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    source_path = Path(source_path or saved["source_checkpoint"]).expanduser().resolve()
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if digest != saved["source_sha256"]:
        raise ValueError("Source checkpoint hash mismatch")
    source = load_source(source_path)
    model = Postprocessor(source, saved["feature_mean"], saved["feature_std"])
    model.load_state_dict(saved["model_state"])
    names = ["ev", "eq"] + [f"z{i}" for i in range(model.dynamics.latent_dim)]
    energy_labels = labels(model.energy.powers, names)
    dynamic_labels = labels(model.dynamics.powers, names)
    map_labels = labels(model.initial_map.powers, ["standardized_e0", "standardized_log_p0"])
    with torch.no_grad():
        ec = model.energy.coefficient.cpu().tolist()
        em = model.energy.mask.cpu().bool().tolist()
        dc = model.dynamics.coefficient.cpu()
        dm = model.dynamics.mask.cpu().bool()
        ic = model.initial_map.coefficient.cpu()
        im = model.initial_map.mask.cpu().bool()
    library_size = len(dynamic_labels)
    info = {
        "source_checkpoint_sha256": digest,
        "strain": "compression-positive logarithmic eps_v and eps_q",
        "normalization": {key: float(value) for key, value in source["normalization"].items()},
        "initial_map": {
            "inputs": ["e0", "log(p0_Pa / 100000)"],
            "feature_mean": saved["feature_mean"].tolist(),
            "feature_std": saved["feature_std"].tolist(),
            "coordinates": [terms(ic[:, j].tolist(), im[:, j].tolist(), map_labels)
                            for j in range(model.dynamics.latent_dim)],
        },
        "free_energy_increment": {
            "definition": "DeltaPsi = p0*eps_v + q0*eps_q + psi_scale*P(ev,eq,z-z0)",
            "terms": terms(ec, em, energy_labels),
        },
        "dynamics": {
            "definition": "dz = Gv(ev,eq,z)*d(ev) + Gq(ev,eq,z)*d(eq) + H(ev,eq,z)*ds",
            "s_scale": model.dynamics.ss,
            "coordinates": [{part: terms(dc[offset:offset+library_size, j].tolist(),
                                         dm[offset:offset+library_size, j].tolist(),
                                         dynamic_labels)
                             for part, offset in (("Gv", 0), ("Gq", library_size),
                                                  ("H", 2*library_size))}
                            for j in range(model.dynamics.latent_dim)],
        },
        "stress": "[p,q] = exp(eps_v)*partial(DeltaPsi)/partial([eps_v,eps_q]) at fixed z",
        "dissipation": "D = -partial(DeltaPsi)/partial(z) dot dz",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(export(args.checkpoint, args.output or args.checkpoint.parent / "equations.json",
                 args.source))


if __name__ == "__main__":
    main()
