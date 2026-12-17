"""Contact-graph encoder, initial-template graph decoder, and FLARE-P dynamics."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from data_utils import multi_path_graph_batch, window_indices
from sindy_utils import PolynomialLibrary, SparseCoefficients
from thermodynamics import FreeEnergy


def mlp(widths, activation="elu"):
    act = nn.ELU if activation == "elu" else nn.SiLU
    layers = []
    for i in range(len(widths) - 1):
        layers.append(nn.Linear(widths[i], widths[i + 1]))
        if i < len(widths) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


def scatter_mean(values, destinations, count):
    out = values.new_zeros((count, values.shape[-1]))
    out.index_add_(0, destinations, values)
    size = values.new_zeros((count, 1))
    size.index_add_(0, destinations, values.new_ones((len(destinations), 1)))
    return out / size.clamp_min(1.0)


class ContactMessageLayer(nn.Module):
    """Two directed messages per undirected physical contact."""

    def __init__(self, width, activation="elu"):
        super().__init__()
        self.message = mlp([2 * width + 9, width, width], activation)
        self.update = mlp([2 * width, width, width], activation)
        self.norm = nn.LayerNorm(width)

    def forward(self, h, edge_index, edge_attr):
        a, b = edge_index
        directed_src = torch.cat((a, b))
        directed_dst = torch.cat((b, a))
        # Branch, force and rolling moment are oriented by canonical i<j.
        oriented = torch.cat((edge_attr, -edge_attr), dim=0)
        message = self.message(torch.cat((h[directed_src], h[directed_dst], oriented), dim=-1))
        pooled = scatter_mean(message, directed_dst, len(h))
        return self.norm(h + self.update(torch.cat((h, pooled), dim=-1)))


class ContactGraphEncoder(nn.Module):
    def __init__(self, width, layers, activation="elu"):
        super().__init__()
        self.node = mlp([1, width, width], activation)
        self.layers = nn.ModuleList([ContactMessageLayer(width, activation) for _ in range(layers)])
        self.frame = mlp([width + 1, width, width], activation)

    def forward(self, graph):
        h = self.node(graph["radius"])
        for layer in self.layers:
            h = layer(h, graph["edge_index"], graph["edge_attr"])
        pooled = scatter_mean(h, graph["node_frame"], graph["frames"])
        return self.frame(torch.cat((pooled, graph["void"]), dim=-1))


class ContactGraphDecoder(nn.Module):
    """Decode contact presence and attributes on initial-geometry candidates."""

    def __init__(self, latent_dim, width, layers, activation="elu", candidate_neighbors=40):
        super().__init__()
        self.candidate_neighbors = candidate_neighbors
        self.node = mlp([1 + latent_dim, width, width], activation)
        self.layers = nn.ModuleList([ContactMessageLayer(width, activation) for _ in range(layers)])
        self.edge = mlp([2 * width + 3 + latent_dim, width, width, 10], activation)

    def forward(self, z, path, norm, device):
        path.load_edges()
        path.build_candidates(self.candidate_neighbors)
        n = path.particle_count
        radius = (torch.as_tensor(path.radius, device=device, dtype=z.dtype)
                  / norm.radius_scale).unsqueeze(-1)
        latent = z.unsqueeze(0).expand(n, -1)
        h = self.node(torch.cat((radius, latent), dim=-1))
        end = int(path.edge_offsets[1])
        initial_edges = torch.as_tensor(path.edge_index[:end].T.astype(np.int64), device=device)
        initial_attr = (
            torch.as_tensor(path.edge_features[:end], device=device, dtype=z.dtype)
            / torch.as_tensor(norm.edge_scales, device=device, dtype=z.dtype)
        )
        for layer in self.layers:
            h = layer(h, initial_edges, initial_attr)
        candidates = torch.as_tensor(path.candidate_index.astype(np.int64).T, device=device)
        branch = (torch.as_tensor(path.candidate_branch, device=device, dtype=z.dtype)
                  / norm.branch_scale)
        src, dst = candidates
        y = self.edge(torch.cat((h[src], h[dst], branch,
                                 z.unsqueeze(0).expand(len(src), -1)), dim=-1))
        return y[:, 0], y[:, 1:]


class StrainDrivenSINDy(nn.Module):
    """dz = Gv d(eps_v/sv) + Gq d(eps_q/sq) + H ds/s_arc."""

    def __init__(self, latent_dim, degree, norm):
        super().__init__()
        self.norm = norm
        self.library = PolynomialLibrary(["ev", "eq"] + [f"z{i}" for i in range(latent_dim)], degree)
        self.sparse = SparseCoefficients(self.library.size * 3, latent_dim)

    def forward(self, z, eps, delta_eps):
        x = torch.cat((eps[..., 0:1] / self.norm.eps_v_scale,
                       eps[..., 1:2] / self.norm.eps_q_scale, z), dim=-1)
        theta = self.library(x)
        feature = torch.cat((
            theta * delta_eps[..., 0:1] / self.norm.eps_v_scale,
            theta * delta_eps[..., 1:2] / self.norm.eps_q_scale,
            theta * torch.linalg.vector_norm(delta_eps, dim=-1, keepdim=True) / self.norm.s_scale,
        ), dim=-1)
        return self.sparse(feature)

    def step(self, z, eps0, eps1):
        de = eps1 - eps0
        k1 = self.forward(z, eps0, de)
        k2 = self.forward(z + 0.5 * k1, eps0 + 0.5 * de, de)
        k3 = self.forward(z + 0.5 * k2, eps0 + 0.5 * de, de)
        k4 = self.forward(z + k3, eps1, de)
        return z + (k1 + 2 * k2 + 2 * k3 + k4) / 6

    def rollout(self, z0, eps):
        states = [z0]
        for i in range(1, len(eps)):
            states.append(self.step(states[-1], eps[i - 1], eps[i]))
        return torch.stack(states)

    def sparse_penalty(self):
        return self.sparse.l1()


class FlareP(nn.Module):
    def __init__(self, latent_dim, window_size, graph_width, graph_layers,
                 decoder_width, decoder_layers, energy_degree, dynamics_degree,
                 norm, graph_frame_batch=16, hidden_activation="elu",
                 decoder_candidate_neighbors=40):
        super().__init__()
        self.latent_dim = latent_dim
        self.window_size = window_size
        self.graph_frame_batch = graph_frame_batch
        self.encoder = ContactGraphEncoder(graph_width, graph_layers, hidden_activation)
        self.temporal = mlp([window_size * graph_width, 2 * graph_width,
                             graph_width, latent_dim], hidden_activation)
        self.decoder = ContactGraphDecoder(latent_dim, decoder_width, decoder_layers,
                                           hidden_activation, decoder_candidate_neighbors)
        self.energy = FreeEnergy(latent_dim, energy_degree, norm)
        self.dynamics = StrainDrivenSINDy(latent_dim, dynamics_degree, norm)
        self.norm = norm

    def encode(self, path, indices, device):
        return self.encode_paths([path], indices, device)[:, 0]

    def encode_paths(self, paths, indices, device):
        """Encode equal-index windows for a batch of independent DEM paths."""
        indices = np.asarray(indices, dtype=np.int64)
        windows = window_indices(indices, self.window_size)
        first, last = int(windows.min()), int(windows.max())
        all_frames = np.arange(first, last + 1)
        pairs = [(path, int(frame)) for path in paths for frame in all_frames]
        frame_embeddings = []
        for offset in range(0, len(pairs), self.graph_frame_batch):
            graph = multi_path_graph_batch(
                pairs[offset:offset + self.graph_frame_batch], self.norm, device
            )
            frame_embeddings.append(self.encoder(graph))
        frame_embeddings = torch.cat(frame_embeddings).reshape(len(paths), len(all_frames), -1)
        temporal = frame_embeddings[:, torch.as_tensor(windows - first, device=device)]
        temporal = temporal.permute(1, 0, 2, 3).contiguous()
        return self.temporal(temporal.reshape(len(indices), len(paths), -1))

    def encode_initial(self, path, device):
        return self.encode(path, np.asarray([0]), device)[0]

    def encode_initial_paths(self, paths, device):
        return self.encode_paths(paths, np.asarray([0]), device)[0]

    def decode(self, z, path, device):
        return self.decoder(z, path, self.norm, device)

    def decode_graph(self, z, path, eps_v, device, threshold=0.5):
        """Return one predicted graph using only z, initial geometry, and strain.

        Static grain radii are inherited from G0. The contact set and its nine
        attributes are predicted; the void ratio follows exact volume kinematics.
        """
        logits, attributes = self.decode(z, path, device)
        active = torch.sigmoid(logits) >= threshold
        return {
            "particle_radius_m": torch.as_tensor(path.radius, device=device),
            "edge_index": torch.as_tensor(path.candidate_index[active.detach().cpu().numpy()].T,
                                           dtype=torch.long, device=device),
            "edge_features": attributes[active] * torch.as_tensor(
                self.norm.edge_scales, device=device, dtype=attributes.dtype
            ),
            "void_ratio": (1.0 + float(path.void_ratio[0])) * torch.exp(-eps_v) - 1.0,
        }

    def sparse_penalty(self):
        return 0.5 * (self.energy.sparse_penalty() + self.dynamics.sparse_penalty())
