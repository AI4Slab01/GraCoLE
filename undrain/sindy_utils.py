"""Differentiable polynomial libraries and sparse coefficient masks."""

from __future__ import annotations

from itertools import combinations_with_replacement

import torch
from torch import nn


def polynomial_terms(names: list[str], degree: int) -> tuple[torch.Tensor, list[str]]:
    if degree < 1:
        raise ValueError("Polynomial degree must be >= 1")
    powers: list[list[int]] = [[0] * len(names)]
    labels = ["1"]
    for order in range(1, degree + 1):
        for combo in combinations_with_replacement(range(len(names)), order):
            row = [0] * len(names)
            for index in combo:
                row[index] += 1
            powers.append(row)
            labels.append("*".join(names[index] for index in combo))
    return torch.tensor(powers, dtype=torch.int64), labels


class PolynomialLibrary(nn.Module):
    def __init__(self, names: list[str], degree: int):
        super().__init__()
        powers, self.labels = polynomial_terms(names, degree)
        self.register_buffer("powers", powers)

    @property
    def size(self) -> int:
        return int(self.powers.shape[0])

    def forward(self, variables: torch.Tensor) -> torch.Tensor:
        # Exact zero strains occur at t0. Evaluating x**0 with a tensor
        # exponent can create an infinite intermediate in higher derivatives
        # at x=0, even though the monomial and its derivatives are finite.
        # Replace absent factors by 1 before exponentiation, then evaluate
        # all terms at once to avoid thousands of tiny GPU operations in RK4.
        base = variables.unsqueeze(-2)
        safe_base = torch.where(self.powers == 0, torch.ones_like(base), base)
        return torch.prod(safe_base.pow(self.powers), dim=-1)


class SparseCoefficients(nn.Module):
    def __init__(self, n_terms: int, n_outputs: int, init_std: float = 1e-2):
        super().__init__()
        self.coefficients = nn.Parameter(torch.randn(n_terms, n_outputs) * init_std)
        self.register_buffer("mask", torch.ones(n_terms, n_outputs))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features @ (self.coefficients * self.mask)

    def l1(self, protected: torch.Tensor | None = None) -> torch.Tensor:
        active = self.mask if protected is None else self.mask * (1.0 - protected)
        return torch.sum(torch.abs(self.coefficients) * active) / torch.clamp(active.sum(), min=1.0)

    @torch.no_grad()
    def prune(self, threshold: float, protected: torch.Tensor | None = None) -> int:
        old = self.mask.clone()
        keep = (self.coefficients.abs() >= threshold).to(self.mask.dtype)
        if protected is not None:
            keep = torch.maximum(keep, protected)
        self.mask.mul_(keep)
        # Keep at least one active term for each output state coordinate.
        for output in range(self.mask.shape[1]):
            if not bool(self.mask[:, output].any()):
                best = int(torch.argmax(self.coefficients[:, output].abs()).item())
                self.mask[best, output] = 1.0
        return int((old - self.mask).clamp_min(0).sum().item())

