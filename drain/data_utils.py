"""500-frame DEM contact graphs and train-only RMS scales."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import hypot
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

FAMILIES = ("TMD", "TMCD")
EDGE_FEATURES = (
    "branch_x_m", "branch_y_m", "branch_z_m",
    "total_force_x_N", "total_force_y_N", "total_force_z_N",
    "bending_moment_x_Nm", "bending_moment_y_Nm", "bending_moment_z_Nm",
)


def _rms(values, floor=1e-8):
    total, count = 0.0, 0
    for value in values:
        x = np.asarray(value, np.float64)
        total += float(np.square(x).sum())
        count += x.size
    return max(float(np.sqrt(total / max(count, 1))), floor)


@dataclass
class Normalization:
    eps_v_scale: float
    eps_q_scale: float
    psi_scale: float
    p_reference: float
    stress_p_relative_scale: float
    stress_q_relative_scale: float
    d_increment_scale: float
    radius_scale: float
    branch_scale: float
    force_scale: float
    moment_scale: float
    void_ratio_scale: float

    @property
    def s_scale(self):
        return hypot(self.eps_v_scale, self.eps_q_scale)

    @property
    def edge_scales(self):
        return np.asarray([self.branch_scale] * 3 + [self.force_scale] * 3
                          + [self.moment_scale] * 3, np.float32)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)


@dataclass
class PathRecord:
    filename: Path
    name: str
    t: np.ndarray
    eps: np.ndarray
    stress: np.ndarray
    psi: np.ndarray
    d_rate: np.ndarray
    void_ratio: np.ndarray
    radius: np.ndarray
    pos0: np.ndarray
    cell0: np.ndarray
    edge_offsets: np.ndarray
    psi0: float
    edge_index: np.ndarray | None = field(default=None, repr=False)
    edge_features: np.ndarray | None = field(default=None, repr=False)
    candidate_index: np.ndarray | None = field(default=None, repr=False)
    candidate_branch: np.ndarray | None = field(default=None, repr=False)
    candidate_keys: np.ndarray | None = field(default=None, repr=False)
    candidate_neighbor_count: int | None = None

    @property
    def length(self):
        return len(self.t)

    @property
    def particle_count(self):
        return len(self.radius)

    @property
    def family(self):
        return self.name.split("_", 1)[0]

    def load_edges(self):
        if self.edge_index is None:
            with np.load(self.filename, allow_pickle=False) as raw:
                self.edge_index = raw["edge_index"]
                self.edge_features = raw["edge_features"]
            if self.edge_index.shape != (self.edge_offsets[-1], 2):
                raise ValueError(f"{self.name}: invalid edge_index shape")
            if self.edge_features.shape != (self.edge_offsets[-1], 9):
                raise ValueError(f"{self.name}: invalid edge_features shape")
            if (np.any(self.edge_index[:, 0] >= self.edge_index[:, 1])
                    or np.any(self.edge_index < 0)
                    or np.any(self.edge_index >= self.particle_count)):
                raise ValueError(f"{self.name}: edges must be unique canonical i<j pairs")

    def release_edges(self):
        self.edge_index = None
        self.edge_features = None

    def build_candidates(self, neighbors=40):
        """Initial geometry alone defines the decoder's possible contacts."""
        if self.candidate_index is not None and self.candidate_neighbor_count == neighbors:
            return
        n = self.particle_count
        fractional = np.mod(np.linalg.solve(self.cell0, self.pos0.T).T, 1.0)
        tree = cKDTree(fractional, boxsize=1.0)
        _, nearest = tree.query(fractional, k=min(neighbors + 1, n))
        a = np.repeat(np.arange(n, dtype=np.int32), nearest.shape[1] - 1)
        b = nearest[:, 1:].reshape(-1).astype(np.int32)
        pairs = np.unique(np.stack((np.minimum(a, b), np.maximum(a, b)), axis=-1), axis=0)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        keys = pairs[:, 0].astype(np.int64) * n + pairs[:, 1]
        order = np.argsort(keys)
        pairs, keys = pairs[order], keys[order]
        difference = fractional[pairs[:, 1]] - fractional[pairs[:, 0]]
        difference -= np.round(difference)
        self.candidate_index = pairs
        self.candidate_keys = keys
        self.candidate_branch = (difference @ self.cell0.T).astype(np.float32)
        self.candidate_neighbor_count = neighbors

    def frame_target(self, frame, norm):
        self.load_edges()
        if self.candidate_index is None:
            self.build_candidates()
        left, right = self.edge_offsets[frame:frame + 2]
        pairs = self.edge_index[left:right]
        keys = pairs[:, 0].astype(np.int64) * self.particle_count + pairs[:, 1]
        locations = np.searchsorted(self.candidate_keys, keys)
        inside = locations < len(self.candidate_keys)
        found = np.zeros(len(keys), dtype=bool)
        found[inside] = self.candidate_keys[locations[inside]] == keys[inside]
        hit = np.zeros(len(self.candidate_keys), np.float32)
        attr = np.zeros((len(hit), 9), np.float32)
        hit[locations[found]] = 1.0
        attr[locations[found]] = self.edge_features[left:right][found] / norm.edge_scales
        return torch.from_numpy(hit), torch.from_numpy(attr)


def load_path(filename):
    filename = Path(filename)
    with np.load(filename, allow_pickle=False) as raw:
        required = ("t", "eps_v_log", "eps_q_log", "p_Pa", "q_Pa",
                    "free_energy_J_m3", "dissipation_rate_W_m3", "void_ratio",
                    "particle_radius_m", "particle_position_m", "cell_hSize_m",
                    "edge_offsets")
        missing = set(required) - set(raw.files)
        if missing:
            raise ValueError(f"{filename}: missing {sorted(missing)}")
        t = raw["t"].astype(np.float64)
        eps = np.stack((raw["eps_v_log"], raw["eps_q_log"]), axis=-1).astype(np.float32)
        stress = np.stack((raw["p_Pa"], raw["q_Pa"]), axis=-1).astype(np.float32)
        psi_absolute = raw["free_energy_J_m3"].astype(np.float32)
        psi0 = float(raw["free_energy_initial_J_m3"]) if "free_energy_initial_J_m3" in raw else float(psi_absolute[0])
        psi = psi_absolute - np.float32(psi0)
        d_rate = raw["dissipation_rate_W_m3"].astype(np.float32)
        void = raw["void_ratio"].astype(np.float32)
        radius = raw["particle_radius_m"].astype(np.float32)
        pos0 = raw["particle_position_m"][0].astype(np.float64)
        cell0 = raw["cell_hSize_m"][0].astype(np.float64)
        offsets = raw["edge_offsets"].astype(np.int64)
        if "delta_free_energy_J_m3" in raw and not np.allclose(psi, raw["delta_free_energy_J_m3"], atol=1e-3):
            raise ValueError(f"{filename}: delta free energy disagrees with absolute energy")
        if "volume_m3" in raw:
            volume = raw["volume_m3"]
            if not np.allclose(eps[:, 0], -np.log(volume / volume[0]), atol=2e-6):
                raise ValueError(f"{filename}: volumetric log strain disagrees with volume")
        if "eps_a_log" in raw and not np.allclose(eps[:, 1], raw["eps_a_log"] - eps[:, 0] / 3, atol=2e-6):
            raise ValueError(f"{filename}: deviatoric log strain is inconsistent")
    if filename.stem.split("_", 1)[0] not in FAMILIES:
        raise ValueError(f"{filename}: unknown family")
    if (t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0)
            or eps.shape != (len(t), 2) or stress.shape != (len(t), 2)
            or offsets.shape != (len(t) + 1,) or offsets[0] != 0
            or np.any(np.diff(offsets) < 0) or pos0.shape != (len(radius), 3)
            or cell0.shape != (3, 3) or np.max(np.abs(eps[0])) > 1e-6
            or not np.all(np.isfinite(eps)) or not np.all(np.isfinite(stress))
            or not np.all(np.isfinite(psi)) or not np.all(np.isfinite(d_rate))
            or not np.all(np.isfinite(void)) or np.any(radius <= 0)
            or np.any(void <= 0) or np.max(np.abs(psi[0])) > 1e-3):
        raise ValueError(f"{filename}: invalid macro or geometry data")
    return PathRecord(filename, filename.stem, t, eps, stress, psi, d_rate,
                      void, radius, pos0, cell0, offsets, psi0)


def load_split(data_dir, split):
    files = sorted((Path(data_dir) / split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(Path(data_dir) / split)
    paths = [load_path(file) for file in files]
    if len({path.length for path in paths}) != 1 or len({path.particle_count for path in paths}) != 1:
        raise ValueError(f"{split}: inconsistent path lengths or particle counts")
    return paths


def fit_normalization(paths):
    if not paths:
        raise ValueError("No training paths")
    sv = _rms((p.eps[:, 0] for p in paths), 1e-4)
    sq = _rms((p.eps[:, 1] for p in paths), 1e-4)
    p_ref = float(np.exp(np.mean([np.log(float(p.stress[0, 0])) for p in paths])))
    p_relative = _rms((p.stress[:, 0] / p.stress[0, 0] for p in paths))
    q_relative = _rms((p.stress[:, 1] / p.stress[0, 0] for p in paths))
    radii = _rms((p.radius for p in paths))
    void = _rms((p.void_ratio for p in paths))
    d_inc = _rms((p.d_rate[1:] * np.diff(p.t) for p in paths), 1e-6)
    sums = np.zeros(3, np.float64)
    count = 0
    for path in paths:
        path.load_edges()
        x = path.edge_features.astype(np.float64, copy=False)
        sums += np.sum(x[:, :3] ** 2), np.sum(x[:, 3:6] ** 2), np.sum(x[:, 6:9] ** 2)
        count += len(x)
        path.release_edges()
    edge_scales = np.sqrt(sums / max(count, 1))
    return Normalization(sv, sq, p_ref * np.sqrt(sv * sq), p_ref,
                         p_relative, q_relative, d_inc, radii,
                         *np.maximum(edge_scales, 1e-8), void)


def window_indices(indices, window_size):
    offsets = np.arange(window_size - 1, -1, -1, dtype=np.int64)
    return np.maximum(indices[:, None] - offsets[None, :], 0)


def path_tensors(path, norm, device, start=0, stop=None, anchor_previous=False):
    stop = path.length if stop is None else stop
    anchor = max(start - 1, 0) if anchor_previous else start
    if not 0 <= anchor < stop <= path.length:
        raise ValueError(f"{path.name}: invalid segment {start}:{stop}")
    idx = np.arange(anchor, stop)
    return {
        "indices": idx,
        "eps": torch.as_tensor(path.eps[idx], device=device),
        "t": torch.as_tensor(path.t[idx].astype(np.float32), device=device),
        "stress": torch.as_tensor(path.stress[idx], device=device),
        "psi": torch.as_tensor(path.psi[idx], device=device),
        "d_rate": torch.as_tensor(path.d_rate[idx], device=device),
        "initial_stress": torch.as_tensor(path.stress[0], device=device),
        "target_start": start - anchor,
        "family": path.family,
        "path": path,
        "norm": norm,
    }


def segment_bounds(length, segments):
    if segments < 1 or length < segments:
        raise ValueError("Invalid segments")
    edges = np.linspace(0, length, segments + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(segments)]


def frame_graph_batch(path, frames, norm, device):
    return multi_path_graph_batch([(path, int(frame)) for frame in frames], norm, device)


def multi_path_graph_batch(path_frames, norm, device):
    """Pack frames from any paths as one disconnected graph batch."""
    edges, attrs, radii, node_frames, void = [], [], [], [], []
    node_offset = 0
    for graph_id, (path, frame) in enumerate(path_frames):
        path.load_edges()
        n = path.particle_count
        left, right = path.edge_offsets[frame:frame + 2]
        edges.append(path.edge_index[left:right].astype(np.int64).T + node_offset)
        attrs.append(path.edge_features[left:right] / norm.edge_scales)
        radii.append(path.radius / norm.radius_scale)
        node_frames.append(np.full(n, graph_id, dtype=np.int64))
        void.append(path.void_ratio[frame] / norm.void_ratio_scale)
        node_offset += n
    return {
        "radius": torch.as_tensor(np.concatenate(radii)[:, None],
                                  device=device, dtype=torch.float32),
        "edge_index": torch.as_tensor(np.concatenate(edges, axis=1), device=device),
        "edge_attr": torch.as_tensor(np.concatenate(attrs, axis=0),
                                     device=device, dtype=torch.float32),
        "node_frame": torch.as_tensor(np.concatenate(node_frames), device=device),
        "void": torch.as_tensor(np.asarray(void),
                                device=device, dtype=torch.float32).unsqueeze(-1),
        "frames": len(path_frames),
    }
