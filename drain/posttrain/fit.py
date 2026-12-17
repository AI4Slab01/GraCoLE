"""Two-stage macro-only postprocessing with full-objective backtracking."""
from __future__ import annotations

import hashlib
import json
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from data import batch, increment_loss, load_split, rolling_loss, training_scales
from model import Postprocessor, load_source


def device_for(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else
                            "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                            else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    return device


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def cpu_state(model: Postprocessor) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def loss_parts(model: Postprocessor, paths: dict, z0: torch.Tensor,
               stress_scale: torch.Tensor, increment_scale: torch.Tensor,
               weights: dict, *, report_dissipation: bool = False) -> dict:
    prediction, z = model.from_z0(paths["eps"], z0, paths["initial_stress"])
    sigma = rolling_loss(prediction, paths, stress_scale)
    increment = increment_loss(prediction, paths, increment_scale)
    if report_dissipation or weights["d_nonnegative"] != 0:
        samples = model.energy.dissipation_samples(paths["eps"], z, z0, model.dynamics)
        valid = (paths["valid"][1:] & paths["valid"][:-1]).unsqueeze(0)
        violation = torch.relu(-samples / model.energy.d_scale).square()
        d_nonnegative = (violation * valid).sum() / (4 * valid.sum()).clamp_min(1)
        negative_count = int(((samples < -1e-6) & valid).sum().detach().cpu())
        negative_fraction = negative_count / max(4 * int(valid.sum().detach().cpu()), 1)
    else:
        d_nonnegative = sigma.new_zeros(())
        negative_count = 0
        negative_fraction = 0.0
    total = (weights["full_sigma"] * sigma + weights["increment"] * increment
             + weights["d_nonnegative"] * d_nonnegative)
    return {"full_sigma": sigma, "increment": increment,
            "d_nonnegative": d_nonnegative, "loss": total,
            "negative_count": negative_count, "negative_fraction": negative_fraction}


def numbers(parts: dict) -> dict:
    result = {key: (float(value.detach().cpu()) if isinstance(value, torch.Tensor) else value)
              for key, value in parts.items()}
    if not all(math.isfinite(float(value)) for value in result.values()):
        raise FloatingPointError(f"Nonfinite metrics: {result}")
    return result


def backtracking_step(optimizer: torch.optim.Optimizer, parameters: list[torch.Tensor],
                      objective, max_backtracking: int) -> tuple[float, float, int]:
    """Accept a whole-objective-improving Adam proposal or shorten/reject it."""
    optimizer.zero_grad(set_to_none=True)
    previous = objective()
    if not bool(torch.isfinite(previous)):
        raise FloatingPointError("Nonfinite pre-step loss")
    previous.backward()
    if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in parameters):
        raise FloatingPointError("Nonfinite or missing gradient")
    before = [p.detach().clone() for p in parameters]
    optimizer.step()
    after = [p.detach().clone() for p in parameters]
    with torch.no_grad():
        candidate = objective()
        if bool(torch.isfinite(candidate)) and bool(candidate <= previous):
            return float(candidate), 1.0, 0
        for power in range(1, max_backtracking + 1):
            fraction = 0.5 ** power
            for parameter, old, new in zip(parameters, before, after):
                parameter.copy_(old + fraction * (new - old))
            candidate = objective()
            if bool(torch.isfinite(candidate)) and bool(candidate <= previous):
                return float(candidate), fraction, power
        for parameter, old in zip(parameters, before):
            parameter.copy_(old)
    return float(previous.detach()), 0.0, max_backtracking


@torch.no_grad()
def enforce_masks(model: Postprocessor) -> None:
    model.energy.coefficient.mul_(model.energy.mask)
    model.dynamics.coefficient.mul_(model.dynamics.mask)
    model.initial_map.coefficient.mul_(model.initial_map.mask)


def score(model: Postprocessor, paths: dict, z0: torch.Tensor,
          stress_scale: torch.Tensor, increment_scale: torch.Tensor, weights: dict) -> dict:
    with torch.no_grad():
        return numbers(loss_parts(model, paths, z0, stress_scale, increment_scale,
                                  weights, report_dissipation=True))


def train(config: dict) -> Path:
    source_path = Path(config["checkpoint"]).expanduser().resolve()
    data_dir = Path(config["data_dir"]).expanduser().resolve()
    output_root = Path(config["output_dir"]).expanduser().resolve()
    for key in ("stage1_epochs", "stage2_epochs", "log_every", "max_backtracking",
                "stage2_prune_every"):
        if int(config[key]) < 1:
            raise ValueError(f"{key} must be positive")
    for key in ("stage1_lr", "stage2_lr", "stage2_prune_threshold", "z0_init_ridge"):
        value = float(config[key])
        if not math.isfinite(value) or value < 0 or (key.endswith("_lr") and value == 0):
            raise ValueError(f"Invalid {key}")
    weights = {key: float(config["loss_weights"][key])
               for key in ("full_sigma", "increment", "d_nonnegative")}
    if any(not math.isfinite(value) or value < 0 for value in weights.values()) or not any(weights.values()):
        raise ValueError("Loss weights must be finite, nonnegative, and not all zero")
    random.seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    torch.manual_seed(int(config["seed"]))
    device = device_for(config["device"])

    train_paths = load_split(data_dir, "train")
    validation_paths = load_split(data_dir, "validation")
    scales = training_scales(train_paths)
    source = load_source(source_path)
    model = Postprocessor(source, scales["feature_mean"], scales["feature_std"]).to(device)
    training = batch(train_paths, device)
    validation = batch(validation_paths, device)
    stress_scale = scales["relative_stress_scale"].to(device)
    increment_scale = scales["relative_increment_scale"].to(device)
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output.mkdir(exist_ok=False)
    source_hash = sha256(source_path)
    saved_config = dict(config)
    saved_config.update({"checkpoint": str(source_path), "data_dir": str(data_dir),
                         "source_sha256": source_hash,
                         "train_ids": [path.name for path in train_paths],
                         "validation_ids": [path.name for path in validation_paths],
                         "source_phase": source.get("phase"), "source_epoch": source.get("epoch")})
    json_save(output / "config.json", saved_config)
    history = {"stage1": [], "stage2": []}

    # Stage 1: train one free z0 per training path. No pruning or initial map.
    free_z0 = torch.nn.Parameter(torch.zeros(len(train_paths), model.dynamics.latent_dim,
                                             device=device))
    parameters1 = [free_z0, model.dynamics.coefficient, model.energy.coefficient]
    optimizer1 = torch.optim.Adam(parameters1, lr=float(config["stage1_lr"]))
    def objective1():
        return loss_parts(model, training, free_z0, stress_scale, increment_scale,
                          weights)["loss"]
    resume = config.get("stage1_checkpoint")
    if resume:
        snapshot = torch.load(Path(resume), map_location="cpu", weights_only=True)
        if (snapshot.get("schema_version") != 1 or snapshot.get("stage") != 1
                or snapshot.get("source_sha256") != source_hash
                or snapshot.get("train_ids") != saved_config["train_ids"]):
            raise ValueError("Stage-one resume checkpoint has a different source or training split")
        model.load_state_dict(snapshot["model_state"])
        with torch.no_grad():
            free_z0.copy_(snapshot["free_z0"].to(device))
        print(f"stage1 restored from {resume}", flush=True)
        history["stage1"].append({"epoch": int(snapshot["epoch"]),
                                  **score(model, training, free_z0, stress_scale,
                                          increment_scale, weights),
                                  "restored": True})
    for epoch in range(1, 1 if resume else int(config["stage1_epochs"]) + 1):
        _, fraction, backtracks = backtracking_step(
            optimizer1, parameters1, objective1, int(config["max_backtracking"]))
        enforce_masks(model)
        if epoch == 1 or epoch % int(config["log_every"]) == 0 or epoch == int(config["stage1_epochs"]):
            metrics = score(model, training, free_z0, stress_scale, increment_scale, weights)
            history["stage1"].append({"epoch": epoch, **metrics,
                                      "step_fraction": fraction, "backtracks": backtracks})
            json_save(output / "history.json", history)
            print(f"stage1 {epoch}/{config['stage1_epochs']} loss={metrics['loss']:.7g} "
                  f"sigma={metrics['full_sigma']:.7g} increment={metrics['increment']:.7g} "
                  f"negative={metrics['negative_fraction']:.5g} fraction={fraction:g}", flush=True)
    torch.save({"schema_version": 1, "stage": 1, "epoch": int(config["stage1_epochs"]),
                "source_sha256": source_hash, "train_ids": saved_config["train_ids"],
                "model_state": cpu_state(model), "free_z0": free_z0.detach().cpu().clone()},
               output / "stage1_last.pt")

    # Stage 2: map e0 and log(p0/100 kPa) to z0, then jointly refine all three equations.
    model.initial_map.initialize(training["features"], free_z0.detach(),
                                 float(config["z0_init_ridge"]))
    parameters2 = [model.initial_map.coefficient, model.dynamics.coefficient,
                   model.energy.coefficient]
    optimizer2 = torch.optim.Adam(parameters2, lr=float(config["stage2_lr"]))
    def objective2():
        z0 = model.initial_map(training["features"])
        return loss_parts(model, training, z0, stress_scale, increment_scale,
                          weights)["loss"]
    best_loss, best_epoch, best_metrics = float("inf"), -1, None
    for epoch in range(int(config["stage2_epochs"]) + 1):
        fraction, backtracks, pruned = 0.0, 0, None
        if epoch > 0:
            _, fraction, backtracks = backtracking_step(
                optimizer2, parameters2, objective2, int(config["max_backtracking"]))
            enforce_masks(model)
            if epoch % int(config["stage2_prune_every"]) == 0:
                threshold = float(config["stage2_prune_threshold"])
                pruned = {"initial_map": model.initial_map.prune(threshold),
                          "dynamics": model.dynamics.prune(threshold),
                          "energy": model.energy.prune(threshold)}
        if (epoch == 0 or epoch == 1 or epoch % int(config["log_every"]) == 0
                or epoch == int(config["stage2_epochs"]) or pruned is not None):
            train_metrics = score(model, training, model.initial_map(training["features"]),
                                  stress_scale, increment_scale, weights)
            val_metrics = score(model, validation, model.initial_map(validation["features"]),
                                stress_scale, increment_scale, weights)
            record = {"epoch": epoch, "train": train_metrics, "validation": val_metrics,
                      "step_fraction": fraction, "backtracks": backtracks,
                      "pruned": pruned,
                      "active_initial_map": int(model.initial_map.mask.sum()),
                      "active_dynamics": int(model.dynamics.mask.sum()),
                      "active_energy": int(model.energy.mask.sum())}
            history["stage2"].append(record)
            print(f"stage2 {epoch}/{config['stage2_epochs']} train={train_metrics['loss']:.7g} "
                  f"val={val_metrics['loss']:.7g} full_sigma={val_metrics['full_sigma']:.7g} "
                  f"increment={val_metrics['increment']:.7g} "
                  f"negative={val_metrics['negative_fraction']:.5g} "
                  f"fraction={fraction:g} pruned={pruned}", flush=True)
            if val_metrics["loss"] < best_loss:
                best_loss, best_epoch, best_metrics = val_metrics["loss"], epoch, val_metrics
                torch.save({"schema_version": 1, "source_checkpoint": str(source_path),
                            "source_sha256": source_hash, "model_state": cpu_state(model),
                            "feature_mean": scales["feature_mean"],
                            "feature_std": scales["feature_std"],
                            "relative_stress_scale": scales["relative_stress_scale"],
                            "relative_increment_scale": scales["relative_increment_scale"],
                            "train_ids": saved_config["train_ids"],
                            "validation_ids": saved_config["validation_ids"],
                            "loss_weights": weights, "best_epoch": epoch,
                            "validation_metrics": val_metrics},
                           output / "best_postprocess.pt")
            json_save(output / "history.json", history)
    json_save(output / "summary.json", {"best_epoch": best_epoch,
                                        "best_validation_loss": best_loss,
                                        "best_validation_metrics": best_metrics,
                                        "best_checkpoint": str(output / "best_postprocess.pt")})
    return output / "best_postprocess.pt"
