"""Reference-volume free-energy increment, stress and internal dissipation."""

from __future__ import annotations

import torch
from torch import nn

from sindy_utils import PolynomialLibrary, SparseCoefficients


class FreeEnergy(nn.Module):
    """Delta Psi with exact pathwise p0/q0 and zero initial energy.

    Psi_delta = p0*eps_v + q0*eps_q + psi_scale*P(eps_v/sv,eps_q/sq,z-z0).
    Constant and pure linear strain monomials are absent. The subtraction of
    each measured Psi0 is a gauge choice; derivatives and dissipation are
    unchanged. p and q use the current/initial volume Jacobian exp(eps_v).
    """

    def __init__(self, latent_dim, degree, norm):
        super().__init__()
        self.norm = norm
        self.library = PolynomialLibrary(["ev", "eq"] + [f"z{i}" for i in range(latent_dim)], degree)
        self.sparse = SparseCoefficients(self.library.size, 1)
        forbidden = torch.zeros_like(self.sparse.mask)
        for label in ("1", "ev", "eq"):
            forbidden[self.library.labels.index(label), 0] = 1.0
        self.register_buffer("forbidden", forbidden)
        self.sparse.mask.mul_(1.0 - forbidden)

    def _variables(self, eps, z, reference_z):
        if reference_z is None:
            raise ValueError("Pathwise z0 is required")
        return torch.cat((eps[..., 0:1] / self.norm.eps_v_scale,
                          eps[..., 1:2] / self.norm.eps_q_scale,
                          z - reference_z), dim=-1)

    def forward(self, eps, z, reference_z, initial_stress):
        psi = self.norm.psi_scale * self.sparse(self.library(
            self._variables(eps, z, reference_z))).squeeze(-1)
        return psi + initial_stress[..., 0] * eps[..., 0] + initial_stress[..., 1] * eps[..., 1]

    def stress_and_energy(self, eps, z, reference_z, initial_stress, create_graph=True):
        # eps_probe is independent of the strain-driven rollout. This gives a
        # partial derivative at fixed z while preserving gradients to z and Xi.
        with torch.enable_grad():
            eps_probe = eps.detach().requires_grad_(True)
            psi = self.forward(eps_probe, z, reference_z, initial_stress)
            derivative = torch.autograd.grad(
                psi.sum(), eps_probe, create_graph=create_graph, retain_graph=True
            )[0]
        return torch.exp(eps_probe[..., 0:1]) * derivative, psi

    def interval_dissipation(self, eps, z, reference_z, initial_stress, create_graph=True):
        mid_eps = 0.5 * (eps[:-1] + eps[1:])
        mid_z = 0.5 * (z[:-1] + z[1:])
        with torch.enable_grad():
            if not mid_z.requires_grad:
                mid_z = mid_z.detach().requires_grad_(True)
            mid_psi = self.forward(mid_eps, mid_z, reference_z, initial_stress)
            gradient = torch.autograd.grad(
                mid_psi.sum(), mid_z, create_graph=create_graph, retain_graph=True
            )[0]
        return -(gradient * (z[1:] - z[:-1])).sum(dim=-1)

    def sparse_penalty(self):
        return self.sparse.l1()

    @torch.no_grad()
    def prune(self, threshold):
        count = self.sparse.prune(threshold)
        self.sparse.mask.mul_(1.0 - self.forbidden)
        return count
