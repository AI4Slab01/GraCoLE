"""Standalone macroscopic equations initialized from graph FLARE-P."""
from __future__ import annotations

from itertools import combinations_with_replacement
from pathlib import Path
import math
import torch
from torch import nn


def powers_for(count: int, degree: int) -> torch.Tensor:
    rows = [[0] * count]
    for order in range(1, degree + 1):
        for combo in combinations_with_replacement(range(count), order):
            row = [0] * count
            for index in combo:
                row[index] += 1
            rows.append(row)
    return torch.tensor(rows, dtype=torch.int64)


def monomials(x: torch.Tensor, powers: torch.Tensor) -> torch.Tensor:
    base = x.unsqueeze(-2)
    return torch.where(powers == 0, torch.ones_like(base), base).pow(powers).prod(dim=-1)


def load_source(path: Path) -> dict:
    # The supplied stage-one checkpoint contains NumPy scalar values in its
    # normalization dictionary; PyTorch's restricted loader rejects them.
    source = torch.load(path, map_location="cpu", weights_only=False)
    required = ("model_state", "normalization", "config", "graph_schema")
    if not isinstance(source, dict) or any(key not in source for key in required):
        raise ValueError("Expected a graph FLARE-P checkpoint")
    schema = source["graph_schema"]
    if (schema.get("strain") != "compression-positive logarithmic eps_v and eps_q"
            or schema.get("energy_output") != "free_energy_J_m3 - free_energy_initial_J_m3"):
        raise ValueError("Incompatible source strain or energy definition")
    norm = source["normalization"]
    if not math.isclose(float(norm["eps_v_scale"]), float(norm["eps_q_scale"]),
                        rel_tol=1e-7, abs_tol=1e-12):
        raise ValueError("Undrained source must use sv = sq normalization")
    return source


@torch.no_grad()
def prune_parameter(coefficient: torch.Tensor, mask: torch.Tensor, threshold: float) -> int:
    old = mask.bool().clone()
    keep = old & (coefficient.abs() >= threshold)
    matrix = keep.reshape(keep.shape[0], -1)
    previous = old.reshape(old.shape[0], -1)
    magnitude = coefficient.abs().reshape(coefficient.shape[0], -1)
    for output in range(matrix.shape[1]):
        if bool(previous[:, output].any()) and not bool(matrix[:, output].any()):
            eligible = magnitude[:, output].masked_fill(~previous[:, output], -1.0)
            matrix[int(eligible.argmax()), output] = True
    mask.copy_(keep.to(mask.dtype))
    coefficient.mul_(mask)
    return int((old & ~keep).sum())


class Dynamics(nn.Module):
    def __init__(self, source: dict):
        super().__init__()
        config, state, norm = source["config"], source["model_state"], source["normalization"]
        self.latent_dim = int(config["latent_dim"])
        powers = powers_for(self.latent_dim + 2, int(config["dynamics_degree"]))
        coefficient = state["dynamics.sparse.coefficients"]
        mask = state["dynamics.sparse.mask"]
        if tuple(coefficient.shape) != (2 * len(powers), self.latent_dim) or mask.shape != coefficient.shape:
            raise ValueError("Source dynamics library differs from configuration")
        if not bool(mask.any(dim=0).all()):
            raise ValueError("Source dynamics has an empty output")
        self.register_buffer("powers", powers)
        self.coefficient = nn.Parameter((coefficient * mask).detach().clone())
        self.register_buffer("mask", mask.detach().clone())
        self.sv = float(norm["eps_v_scale"])
        self.sq = float(norm["eps_q_scale"])
        self.ss = self.sq

    def forward(self, z: torch.Tensor, eps: torch.Tensor, de: torch.Tensor) -> torch.Tensor:
        theta = monomials(torch.cat((eps[..., :1] / self.sv, eps[..., 1:] / self.sq, z), -1),
                          self.powers)
        feature = torch.cat((theta * de[..., 1:] / self.sq,
                             theta * torch.linalg.vector_norm(de, dim=-1, keepdim=True) / self.ss), -1)
        return feature @ (self.coefficient * self.mask)

    def stages(self, z: torch.Tensor, e0: torch.Tensor, e1: torch.Tensor):
        de, em = e1 - e0, (e0 + e1) * 0.5
        k1 = self(z, e0, de)
        k2 = self(z + 0.5*k1, em, de)
        k3 = self(z + 0.5*k2, em, de)
        k4 = self(z + k3, e1, de)
        return ((e0, z, k1), (em, z + 0.5*k1, k2),
                (em, z + 0.5*k2, k3), (e1, z + k3, k4))

    def rollout(self, z0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        states = [z0]
        for i in range(1, len(eps)):
            stage = self.stages(states[-1], eps[i - 1], eps[i])
            k1, k2, k3, k4 = (s[2] for s in stage)
            states.append(states[-1] + (k1 + 2*k2 + 2*k3 + k4) / 6)
        return torch.stack(states)

    def prune(self, threshold: float) -> int:
        return prune_parameter(self.coefficient, self.mask, threshold)


class Energy(nn.Module):
    """Delta Psi; stress is exp(ev) times its partial strain derivative at fixed z."""
    def __init__(self, source: dict):
        super().__init__()
        config, state, norm = source["config"], source["model_state"], source["normalization"]
        powers = powers_for(int(config["latent_dim"]) + 2, int(config["energy_degree"]))
        coefficient = state["energy.sparse.coefficients"][:, 0]
        mask = state["energy.sparse.mask"][:, 0]
        if len(coefficient) != len(powers) or mask.shape != coefficient.shape:
            raise ValueError("Source energy library differs from configuration")
        if bool(mask[:3].any()):
            raise ValueError("Unanchored constant or linear strain term in source energy")
        self.register_buffer("powers", powers)
        self.coefficient = nn.Parameter((coefficient * mask).detach().clone())
        self.register_buffer("mask", mask.detach().clone())
        self.sv = float(norm["eps_v_scale"])
        self.sq = float(norm["eps_q_scale"])
        self.psi_scale = float(norm["psi_scale"])
        self.d_scale = float(norm["d_increment_scale"])

    def variables(self, eps: torch.Tensor, z: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
        return torch.cat((eps[..., :1] / self.sv, eps[..., 1:] / self.sq, z - z0), -1)

    def partial(self, x: torch.Tensor, col: int) -> torch.Tensor:
        exponent = self.powers[:, col]
        reduced = self.powers.clone()
        reduced[:, col] = (exponent - 1).clamp_min(0)
        return monomials(x, reduced) @ (self.coefficient * self.mask * exponent)

    def free_energy(self, eps: torch.Tensor, z: torch.Tensor, z0: torch.Tensor,
                    initial_stress: torch.Tensor) -> torch.Tensor:
        residual = monomials(self.variables(eps, z, z0), self.powers) @ (self.coefficient * self.mask)
        return (eps * initial_stress).sum(-1) + self.psi_scale * residual

    def stress(self, eps: torch.Tensor, z: torch.Tensor, z0: torch.Tensor,
               initial_stress: torch.Tensor) -> torch.Tensor:
        x = self.variables(eps, z, z0)
        gradient = torch.stack((self.partial(x, 0) / self.sv,
                                self.partial(x, 1) / self.sq), -1)
        return torch.exp(eps[..., :1]) * (initial_stress + self.psi_scale * gradient)

    def gradient_z(self, eps: torch.Tensor, z: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
        x = self.variables(eps, z, z0)
        return self.psi_scale * torch.stack(
            [self.partial(x, col) for col in range(2, self.powers.shape[1])], -1)

    def dissipation_samples(self, eps: torch.Tensor, z: torch.Tensor,
                            z0: torch.Tensor, dynamics: Dynamics) -> torch.Tensor:
        return torch.stack([
            -(self.gradient_z(stage_eps, stage_z, z0) * k).sum(-1)
            for stage_eps, stage_z, k in dynamics.stages(z[:-1], eps[:-1], eps[1:])
        ])  # [four RK4 stages, intervals, paths]

    def prune(self, threshold: float) -> int:
        old_mask = self.mask.bool().clone()
        old_coefficient = self.coefficient.detach().clone()
        removed = prune_parameter(self.coefficient, self.mask, threshold)
        stress_terms = self.powers[:, :2].sum(dim=1) > 0
        if not bool((self.mask.bool() & stress_terms).any()):
            eligible = old_mask & stress_terms
            if bool(eligible.any()):
                best = int(old_coefficient.abs().masked_fill(~eligible, -1.0).argmax())
                with torch.no_grad():
                    self.mask[best] = 1
                    self.coefficient[best] = old_coefficient[best]
                removed -= 1
        return removed


class InitialMap(nn.Module):
    def __init__(self, dimension: int, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("powers", powers_for(2, 2))
        self.register_buffer("feature_mean", mean.detach().clone())
        self.register_buffer("feature_std", std.detach().clone())
        self.coefficient = nn.Parameter(torch.zeros(len(self.powers), dimension))
        self.register_buffer("mask", torch.ones_like(self.coefficient))

    def design(self, feature: torch.Tensor) -> torch.Tensor:
        return monomials((feature - self.feature_mean) / self.feature_std, self.powers)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.design(feature) @ (self.coefficient * self.mask)

    @torch.no_grad()
    def initialize(self, feature: torch.Tensor, free_z0: torch.Tensor, ridge: float) -> None:
        design = self.design(feature).detach().cpu().double()
        target = free_z0.detach().cpu().double()
        penalty = ridge * torch.eye(design.shape[1], dtype=design.dtype)
        penalty[0, 0] = 0
        result = torch.linalg.solve(design.T @ design + penalty, design.T @ target)
        self.coefficient.copy_(result.to(self.coefficient))

    def prune(self, threshold: float) -> int:
        return prune_parameter(self.coefficient, self.mask, threshold)


class Postprocessor(nn.Module):
    def __init__(self, source: dict, feature_mean: torch.Tensor, feature_std: torch.Tensor):
        super().__init__()
        self.dynamics = Dynamics(source)
        self.energy = Energy(source)
        self.initial_map = InitialMap(self.dynamics.latent_dim, feature_mean, feature_std)

    def from_z0(self, eps: torch.Tensor, z0: torch.Tensor,
                initial_stress: torch.Tensor):
        z = self.dynamics.rollout(z0, eps)
        return self.energy.stress(eps, z, z0, initial_stress), z

    def forward(self, eps: torch.Tensor, feature: torch.Tensor,
                initial_stress: torch.Tensor) -> torch.Tensor:
        return self.from_z0(eps, self.initial_map(feature), initial_stress)[0]
