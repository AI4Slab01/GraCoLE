"""Prepared triaxial paths and full-rollout p/q losses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


# Training paths may be added; validation and test remain fixed holdouts.
SPLIT_COUNTS = {"train": None, "validation": 4, "test": 4}


@dataclass
class Trajectory:
    name: str
    eps: torch.Tensor
    stress: torch.Tensor
    features: torch.Tensor
    initial_stress: torch.Tensor


def load_split(data_dir: Path, split: str) -> list[Trajectory]:
    if split not in SPLIT_COUNTS:
        raise ValueError(f"Unknown split: {split}")
    files = sorted((data_dir / split).glob("*.pt"))
    expected = SPLIT_COUNTS[split]
    if not files:
        raise FileNotFoundError(f"No {split} .pt paths in {data_dir / split}")
    if expected is not None and len(files) != expected:
        raise ValueError(f"Expected {expected} {split} paths, got {len(files)}")
    paths = []
    for file in files:
        record = torch.load(file, map_location="cpu", weights_only=True)
        if (record["schema_version"] != 1 or record["test_id"] != file.stem
                or record["split"] != split):
            raise ValueError(f"Invalid prepared path: {file}")
        eps = record["eps_log"].to(torch.float32)
        stress = record["stress_Pa"].to(torch.float32)
        if eps.ndim != 2 or eps.shape[1] != 2 or stress.shape != eps.shape or len(eps) < 2:
            raise ValueError(f"Invalid path shape: {file}")
        if not torch.isfinite(eps).all() or not torch.isfinite(stress).all():
            raise ValueError(f"Nonfinite data: {file}")
        if not torch.allclose(eps[0], torch.zeros(2), atol=1e-8):
            raise ValueError(f"The first strain must be zero: {file}")
        initial = record["initial"]
        p0, q0 = float(initial["p0_Pa"]), float(initial["q0_Pa"])
        if p0 <= 0 or not torch.allclose(stress[0], torch.tensor([p0, q0]), atol=0.02, rtol=0):
            raise ValueError(f"Invalid first stress point: {file}")
        features = torch.tensor((float(initial["e0"]),
                                 torch.log(torch.tensor(p0 / 100000.0)).item()),
                                dtype=torch.float32)
        paths.append(Trajectory(file.stem, eps, stress, features, stress[0].clone()))
    return paths


def training_scales(paths: list[Trajectory]) -> dict[str, torch.Tensor]:
    features = torch.stack([path.features for path in paths])
    std = features.std(dim=0, unbiased=False)
    if bool((std <= 0).any()):
        raise ValueError("An initial-state input has zero training variance")
    relative_stress = torch.stack([
        (path.stress / path.initial_stress[0]).square().mean(dim=0)
        for path in paths
    ]).mean(dim=0).sqrt()
    relative_increment = torch.stack([
        ((path.stress[1:] - path.stress[:-1]) / path.initial_stress[0])
        .square().mean(dim=0)
        for path in paths
    ]).mean(dim=0).sqrt()
    if bool((relative_stress <= 0).any()) or bool((relative_increment <= 0).any()):
        raise ValueError("A stress component or increment has zero training RMS")
    return {"feature_mean": features.mean(dim=0), "feature_std": std,
            "relative_stress_scale": relative_stress,
            "relative_increment_scale": relative_increment}


def batch(paths: list[Trajectory], device: torch.device) -> dict[str, torch.Tensor]:
    length = max(len(path.eps) for path in paths)
    eps = torch.empty(length, len(paths), 2, dtype=torch.float32)
    stress = torch.zeros_like(eps)
    valid = torch.zeros(length, len(paths), dtype=torch.bool)
    for column, path in enumerate(paths):
        count = len(path.eps)
        eps[:count, column] = path.eps
        eps[count:, column] = path.eps[-1]
        stress[:count, column] = path.stress
        valid[:count, column] = True
    return {"eps": eps.to(device), "stress": stress.to(device),
            "valid": valid.to(device),
            "features": torch.stack([path.features for path in paths]).to(device),
            "initial_stress": torch.stack([path.initial_stress for path in paths]).to(device)}


def rolling_loss(predicted: torch.Tensor, truth: dict[str, torch.Tensor],
                 relative_stress_scale: torch.Tensor) -> torch.Tensor:
    """Equal path weight; mean normalized p/q error at all observed points."""
    if predicted.shape != truth["stress"].shape:
        raise ValueError("Prediction and truth shapes differ")
    p0 = truth["initial_stress"][:, 0]
    denominator = p0[None, :, None] * relative_stress_scale[None, None, :]
    point_error = ((predicted - truth["stress"]) / denominator).square().mean(dim=-1)
    valid = truth["valid"]
    return ((point_error * valid).sum(dim=0) / valid.sum(dim=0)).mean()


def increment_loss(predicted: torch.Tensor, truth: dict[str, torch.Tensor],
                   relative_increment_scale: torch.Tensor) -> torch.Tensor:
    """Equal path weight; normalized p/q error of each observed step increment."""
    if predicted.shape != truth["stress"].shape:
        raise ValueError("Prediction and truth shapes differ")
    p0 = truth["initial_stress"][:, 0]
    denominator = p0[None, :, None] * relative_increment_scale[None, None, :]
    residual = ((predicted[1:] - predicted[:-1])
                - (truth["stress"][1:] - truth["stress"][:-1]))
    step_error = (residual / denominator).square().mean(dim=-1)
    valid_steps = truth["valid"][1:] & truth["valid"][:-1]
    return ((step_error * valid_steps).sum(dim=0) / valid_steps.sum(dim=0)).mean()
