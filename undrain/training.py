"""Two-stage FLARE-P training on causal windows of DEM contact graphs."""

from __future__ import annotations

import copy
import json
import random
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from autoencoder import FlareP
from data_utils import EDGE_FEATURES, FAMILIES, Normalization, fit_normalization, load_split, path_tensors, segment_bounds

LOSS_NAMES = ("sigma", "psi", "align", "d_eff", "d_nonnegative", "z_sindy", "rec", "sparse")
VALIDATION_INTERVAL = 10


def select_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def build_model(config, norm):
    return FlareP(
        latent_dim=int(config["latent_dim"]),
        window_size=int(config["window_size"]),
        graph_width=int(config["graph_width"]),
        graph_layers=int(config["graph_layers"]),
        decoder_width=int(config["decoder_width"]),
        decoder_layers=int(config["decoder_layers"]),
        energy_degree=int(config["energy_degree"]),
        dynamics_degree=int(config["dynamics_degree"]),
        norm=norm,
        graph_frame_batch=int(config["graph_frame_batch"]),
        hidden_activation=config.get("hidden_activation", "elu"),
        decoder_candidate_neighbors=int(config.get("decoder_candidate_neighbors", 40)),
    )


def _decoder_loss(model, path, z, frame, norm, device):
    logits, prediction = model.decode(z, path, device)
    target, attr = path.frame_target(int(frame), norm)
    target, attr = target.to(device), attr.to(device)
    positives = target.sum().clamp_min(1.0)
    negatives = len(target) - positives
    topology = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=(negatives / positives).detach()
    )
    features = (((prediction - attr) ** 2).mean(dim=-1) * target).sum() / positives
    return topology + features


def _stack_path_tensors(paths, norm, device, start=0, stop=None, anchor_previous=False):
    items = [path_tensors(path, norm, device, start, stop, anchor_previous)
             for path in paths]
    if not items or any(not np.array_equal(item["indices"], items[0]["indices"])
                        for item in items):
        raise ValueError("Batched paths must share the same frame indices")
    result = {
        key: torch.stack([item[key] for item in items], dim=1)
        for key in ("eps", "t", "stress", "psi", "d_rate")
    }
    result["initial_stress"] = torch.stack(
        [item["initial_stress"] for item in items], dim=0
    )
    result["paths"] = paths
    result["indices"] = items[0]["indices"]
    result["target_start"] = items[0]["target_start"]
    return result


def compute_losses(model, batch, norm, config, *,
                   posttrain=False, macro_only=False, create_graph=True):
    paths = batch["paths"]
    device = batch["eps"].device
    indices = batch["indices"]
    with torch.set_grad_enabled(not posttrain and torch.is_grad_enabled()):
        if macro_only:
            if int(indices[0]) != 0:
                raise ValueError("Full-path macro loss must start at frame zero")
            z_encoded = None
            reference_z = model.encode_initial_paths(paths, device)
            z0 = reference_z
        else:
            z_encoded = model.encode_paths(paths, indices, device)
            reference_z = (z_encoded[0] if int(indices[0]) == 0
                           else model.encode_initial_paths(paths, device))
            z0 = reference_z if int(indices[0]) == 0 else z_encoded[0]
    z_roll = model.dynamics.rollout(z0, batch["eps"])
    stress, psi = model.energy.stress_and_energy(
        batch["eps"], z_roll, reference_z, batch["initial_stress"], create_graph=create_graph
    )
    d_inc = model.energy.interval_dissipation(
        batch["eps"], z_roll, reference_z, batch["initial_stress"], create_graph=create_graph
    )
    target_d_inc = batch["d_rate"][1:] * (batch["t"][1:] - batch["t"][:-1])
    start = int(batch["target_start"])
    p0 = batch["initial_stress"][:, 0].clamp_min(1.0)
    stress_scales = torch.as_tensor(
        [norm.stress_p_relative_scale, norm.stress_q_relative_scale],
        dtype=stress.dtype, device=device
    ).view(1, 1, 2) * p0.view(1, -1, 1)
    losses = {}
    losses["sigma"] = (((stress[start:] - batch["stress"][start:]) / stress_scales) ** 2).mean()
    losses["psi"] = (((psi[start:] - batch["psi"][start:]) / norm.psi_scale) ** 2).mean()
    losses["d_eff"] = (((d_inc - target_d_inc) / norm.d_increment_scale) ** 2).mean()
    losses["d_nonnegative"] = (torch.relu(-d_inc / norm.d_increment_scale) ** 2).mean()
    if macro_only:
        losses["align"] = stress.new_zeros(())
        losses["z_sindy"] = stress.new_zeros(())
    else:
        losses["align"] = ((z_roll[start:] - z_encoded[start:].detach()) ** 2).mean()
        one_step = model.dynamics.step(z_encoded[:-1], batch["eps"][:-1], batch["eps"][1:])
        losses["z_sindy"] = ((one_step - z_encoded[1:]) ** 2).mean()
    if posttrain or macro_only:
        losses["rec"] = stress.new_zeros(())
        losses["sparse"] = stress.new_zeros(())
        weights = config["post_weights"] if posttrain else config["formal_weights"]
    else:
        rec_frames = int(config.get("reconstruction_frames", 2))
        choices = np.linspace(start, len(indices) - 1, min(rec_frames, len(indices) - start),
                              dtype=int)
        rec = [_decoder_loss(model, path, z_encoded[j, path_index], indices[j], norm, device)
               for path_index, path in enumerate(paths) for j in np.unique(choices)]
        losses["rec"] = torch.stack(rec).mean() if rec else stress.new_zeros(())
        losses["sparse"] = model.sparse_penalty()
        weights = config["formal_weights"]
    total = sum(float(weights.get(key, 0.0)) * losses[key] for key in LOSS_NAMES)
    return total, losses


def _numeric_metrics(total, losses):
    record = {key: float(value.detach().cpu()) for key, value in losses.items()}
    record["total"] = float(total.detach().cpu())
    if not all(np.isfinite(value) for value in record.values()):
        raise FloatingPointError(f"Non-finite losses: {record}")
    return record


def _mean_metrics(records):
    return {key: float(np.mean([record[key] for record in records]))
            for key in records[0]}


def _family_summary(by_family):
    family_metrics = {family: _mean_metrics(rows)
                      for family, rows in by_family.items() if rows}
    result = _mean_metrics(list(family_metrics.values()))
    result["by_family"] = family_metrics
    return result


def evaluate_local_paths(model, paths, norm, config, device, *, posttrain=False):
    model.eval()
    by_family = {family: [] for family in FAMILIES}
    for path in paths:
        records = []
        for start, stop in segment_bounds(path.length, int(config["segments"])):
            batch = _stack_path_tensors(
                [path], norm, device, start, stop, anchor_previous=(start > 0)
            )
            with torch.no_grad():
                total, losses = compute_losses(
                    model, batch, norm, config, posttrain=posttrain, create_graph=False
                )
            records.append(_numeric_metrics(total, losses))
        by_family[path.family].append(_mean_metrics(records))
        path.release_edges()
    return _family_summary(by_family)


def evaluate_full_paths(model, paths, norm, config, device, *, posttrain=False):
    model.eval()
    by_family = {family: [] for family in FAMILIES}
    for path in paths:
        batch = _stack_path_tensors([path], norm, device)
        # Energy and stress helpers turn local autograd back on to obtain
        # partial derivatives; the graph encoder and rollout stay detached.
        with torch.no_grad():
            total, losses = compute_losses(model, batch, norm, config,
                                           posttrain=posttrain, macro_only=True,
                                           create_graph=False)
        by_family[path.family].append(_numeric_metrics(total, losses))
        path.release_edges()
    return _family_summary(by_family)


def _new_run_directory(base):
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    for _ in range(10):
        path = base.with_name(f"{base.name}_{stamp}_{uuid.uuid4().hex[:8]}")
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path.resolve()
        except FileExistsError:
            pass
    raise RuntimeError("Unable to create unique run directory")


def _save_checkpoint(filename, model, config, norm, paths, phase, epoch, metrics):
    torch.save({
        "model_state": model.state_dict(),
        "config": config,
        "normalization": norm.to_dict(),
        "particle_count": paths[0].particle_count,
        "graph_schema": {
            "node_input": ["particle_radius_m"],
            "edge_input": list(EDGE_FEATURES),
            "graph_input": ["void_ratio"],
            "decoder_template": "initial particle geometry and initial contact graph",
            "decoder_candidate_neighbors": int(config.get("decoder_candidate_neighbors", 40)),
            "decoder_void_ratio": "(1+e0)*exp(-eps_v_log)-1",
            "energy_output": "free_energy_J_m3 - free_energy_initial_J_m3",
            "strain": "compression-positive logarithmic eps_v and eps_q",
        },
        "initial_references": {
            p.name: {"e0": float(p.void_ratio[0]), "p0_Pa": float(p.stress[0, 0]),
                     "q0_Pa": float(p.stress[0, 1]), "psi0_J_m3": p.psi0}
            for p in paths
        },
        "phase": phase, "epoch": epoch, "metrics": metrics,
    }, filename)


def _write_history(history, filename):
    filename.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")


def _path_batches(paths, batch_size):
    if batch_size < 1:
        raise ValueError("Path batch size must be positive")
    return [paths[i:i + batch_size] for i in range(0, len(paths), batch_size)]


def _weighted_metrics(records):
    count = sum(weight for _, weight in records)
    return {key: sum(record[key] * weight for record, weight in records) / count
            for key in records[0][0]}


def _train_batch(model, paths, norm, config, device, optimizer, start, stop,
                 posttrain, *, macro_only=False):
    """One optimizer update over a disconnected batch of DEM paths."""
    optimizer.zero_grad(set_to_none=True)
    batch = _stack_path_tensors(
        paths, norm, device, start, stop, anchor_previous=(start > 0)
    )
    total, losses = compute_losses(
        model, batch, norm, config, posttrain=posttrain, macro_only=macro_only
    )
    record = _numeric_metrics(total, losses)
    total.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(config["max_grad_norm"]), error_if_nonfinite=True
    )
    optimizer.step()
    return record


def _run_epoch(model, paths, norm, config, device, optimizer, *,
               posttrain):
    model.train()
    order = list(paths)
    random.shuffle(order)
    local_records, full_records = [], []
    local_batch_size = int(config["posttrain_batch_size"] if posttrain
                           else config["formal_batch_size"])
    full_batch_size = int(config["posttrain_batch_size"] if posttrain
                          else config["formal_full_batch_size"])
    for group in _path_batches(order, local_batch_size):
        bounds = segment_bounds(group[0].length, int(config["segments"]))
        random.shuffle(bounds)
        for start, stop in bounds:
            local_records.append((
                _train_batch(model, group, norm, config, device, optimizer,
                             start, stop, posttrain),
                len(group),
            ))
        for full_group in _path_batches(group, full_batch_size):
            full_records.append((
                _train_batch(model, full_group, norm, config, device, optimizer,
                             0, full_group[0].length, posttrain,
                             macro_only=True),
                len(full_group),
            ))
        for path in group:
            path.release_edges()
    return _weighted_metrics(local_records), _weighted_metrics(full_records)


def _collapse_ratio(current, previous):
    return current / max(previous, 1e-12)


def _is_collapse_update(metrics, safe, config):
    if safe is None:
        return False
    return (
        _collapse_ratio(metrics["rec"], safe["rec"]) >= config["collapse_guard_dec_increase"]
        and _collapse_ratio(metrics["sigma"], safe["sigma"]) >= config["collapse_guard_rollout_increase"]
        and safe["z_sindy"] > config["collapse_guard_min_sindy_ref"]
        and _collapse_ratio(metrics["z_sindy"], safe["z_sindy"]) >= config["collapse_guard_sindy_increase"]
    )


def _formal_train(model, train_paths, val_paths, config, norm, device, out, history):
    optimizer = torch.optim.Adam([
        {"params": list(model.encoder.parameters()) + list(model.temporal.parameters())
         + list(model.decoder.parameters()), "lr": float(config["formal_lr"])},
        {"params": [model.energy.sparse.coefficients, model.dynamics.sparse.coefficients],
         "lr": float(config["sindy_lr"])},
    ])
    best_sigma = float("inf")
    safe_state = copy.deepcopy(model.state_dict())
    safe_optimizer = copy.deepcopy(optimizer.state_dict())
    safe_metrics = None
    safe_best_sigma = best_sigma
    safe_pruning_started = False
    safe_epoch = 0
    rejects = 0
    pruning_started = False
    for epoch in range(int(config["formal_epochs"])):
        tick = time.perf_counter()
        pruning_due = (config["sequential_thresholding"]
                       and epoch >= int(config["threshold_warmup"])
                       and epoch % int(config["threshold_frequency"]) == 0)
        due = ((epoch + 1) % VALIDATION_INTERVAL == 0
               or epoch + 1 == int(config["formal_epochs"]))
        pruned = 0
        if pruning_due:
            pruned = model.energy.prune(float(config["energy_threshold"]))
            pruned += model.dynamics.sparse.prune(float(config["dynamics_threshold"]))
            if not pruning_started:
                best_sigma = float("inf")
                pruning_started = True
        try:
            local, full = _run_epoch(model, train_paths, norm, config, device, optimizer,
                                     posttrain=False)
            if pruning_due:
                evaluate_full_paths(model, train_paths, norm, config, device)
            if due:
                val_local = evaluate_local_paths(model, val_paths, norm, config, device)
                val_full = evaluate_full_paths(model, val_paths, norm, config, device)
                val_loss = ((int(config["segments"]) * val_local["total"] + val_full["total"])
                            / (int(config["segments"]) + 1))
                guard_metrics = {
                    "rec": val_local["rec"],
                    "sigma": val_full["sigma"],
                    "z_sindy": val_local["z_sindy"],
                }
                if (config["collapse_guard_enabled"] and pruned == 0
                        and _is_collapse_update(guard_metrics, safe_metrics, config)):
                    raise FloatingPointError("Concurrent reconstruction, stress and z-SINDy collapse")
            else:
                val_local = val_full = None
                val_loss = None
        except (FloatingPointError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "out of memory" not in str(exc).lower() and "non-finite" not in str(exc).lower():
                raise
            rejects += 1
            restored_epoch = safe_epoch
            reduced_lrs = [group["lr"] * float(config["collapse_guard_lr_decay"])
                           for group in optimizer.param_groups]
            model.load_state_dict(safe_state)
            optimizer.load_state_dict(safe_optimizer)
            best_sigma = safe_best_sigma
            pruning_started = safe_pruning_started
            for group, lr in zip(optimizer.param_groups, reduced_lrs):
                group["lr"] = lr
            history["formal_rejected"].append({
                "epoch": epoch, "restored_epoch": restored_epoch,
                "reason": f"{type(exc).__name__}: {exc}",
                "learning_rates": [group["lr"] for group in optimizer.param_groups],
            })
            _write_history(history, out / "history.json")
            print(
                f"formal {epoch + 1}/{config['formal_epochs']} "
                f"status=rollback restored_epoch={restored_epoch} "
                f"reason={type(exc).__name__}: {exc} "
                f"elapsed={time.perf_counter() - tick:.1f}s",
                flush=True,
            )
            if rejects >= int(config["collapse_guard_max_consecutive"]):
                raise FloatingPointError(f"{rejects} consecutive formal rollbacks") from exc
            continue
        rejects = 0
        history["formal_train"].append({"epoch": epoch, "local": local, "full_path": full})
        if val_full is not None:
            history["formal"].append({"epoch": epoch, "val_local": val_local,
                                      "val_full": val_full, "val_loss": val_loss,
                                      "pruned": pruned,
                                      "active_energy_terms": int(model.energy.sparse.mask.sum()),
                                      "active_dynamics_terms": int(model.dynamics.sparse.mask.sum())})
            safe_metrics = guard_metrics
            if val_full["sigma"] < best_sigma:
                best_sigma = val_full["sigma"]
                _save_checkpoint(out / "formal_best.pt", model, config, norm,
                                 train_paths + val_paths, "formal", epoch, val_full)
                _save_checkpoint(out / "best.pt", model, config, norm,
                                 train_paths + val_paths, "formal", epoch, val_full)
        # A rollback point must be checked after the optimizer updates.
        if due or pruning_due:
            safe_state = copy.deepcopy(model.state_dict())
            safe_optimizer = copy.deepcopy(optimizer.state_dict())
            safe_best_sigma = best_sigma
            safe_pruning_started = pruning_started
            safe_epoch = epoch + 1
        _write_history(history, out / "history.json")
        segments = int(config["segments"])
        train_loss = (segments * local["total"] + full["total"]) / (segments + 1)
        line = (f"formal {epoch + 1}/{config['formal_epochs']} "
                f"loss={train_loss:.6g} local_sigma={local['sigma']:.6g} "
                f"full_sigma={full['sigma']:.6g} sparse={local['sparse']:.6g}")
        if val_full is not None:
            line += (f" val_loss={val_loss:.6g}"
                     f" val_local_sigma={val_local['sigma']:.6g}"
                     f" val_full_sigma={val_full['sigma']:.6g}")
        print(f"{line} elapsed={time.perf_counter() - tick:.1f}s", flush=True)
    if not (out / "formal_best.pt").exists():
        raise RuntimeError("Formal training produced no checkpoint")
    formal = torch.load(out / "formal_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(formal["model_state"])


def _posttrain(model, train_paths, val_paths, config, norm, device, out, history):
    for module in (model.encoder, model.temporal, model.decoder):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(
        [model.energy.sparse.coefficients, model.dynamics.sparse.coefficients],
        lr=float(config["posttrain_lr"]),
    )
    formal = torch.load(out / "formal_best.pt", map_location=device, weights_only=False)
    best_post = float("inf")
    best_overall = float(formal["metrics"]["sigma"])
    for epoch in range(int(config["posttrain_epochs"])):
        tick = time.perf_counter()
        due = ((epoch + 1) % VALIDATION_INTERVAL == 0
               or epoch + 1 == int(config["posttrain_epochs"]))
        local, full = _run_epoch(model, train_paths, norm, config, device, optimizer,
                                 posttrain=True)
        history["posttrain_train"].append(
            {"epoch": epoch, "local": local, "full_path": full}
        )
        if due:
            val_local = evaluate_local_paths(
                model, val_paths, norm, config, device, posttrain=True
            )
            val_full = evaluate_full_paths(
                model, val_paths, norm, config, device, posttrain=True
            )
            val_loss = ((int(config["segments"]) * val_local["total"] + val_full["total"])
                        / (int(config["segments"]) + 1))
            history["posttrain"].append(
                {"epoch": epoch, "val_local": val_local,
                 "val_full": val_full, "val_loss": val_loss}
            )
            if val_full["sigma"] < best_post:
                best_post = val_full["sigma"]
                _save_checkpoint(out / "posttrain_best.pt", model, config, norm,
                                 train_paths + val_paths, "posttrain", epoch, val_full)
            if val_full["sigma"] < best_overall:
                best_overall = val_full["sigma"]
                _save_checkpoint(out / "best.pt", model, config, norm,
                                 train_paths + val_paths, "posttrain", epoch, val_full)
        else:
            val_local = val_full = None
            val_loss = None
        _write_history(history, out / "history.json")
        segments = int(config["segments"])
        train_loss = (segments * local["total"] + full["total"]) / (segments + 1)
        line = (f"posttrain {epoch + 1}/{config['posttrain_epochs']} "
                f"loss={train_loss:.6g} local_sigma={local['sigma']:.6g}"
                f" full_sigma={full['sigma']:.6g} sparse={local['sparse']:.6g}")
        if val_full is not None:
            line += (f" val_loss={val_loss:.6g}"
                     f" val_local_sigma={val_local['sigma']:.6g}"
                     f" val_full_sigma={val_full['sigma']:.6g}")
        print(f"{line} elapsed={time.perf_counter() - tick:.1f}s", flush=True)


def train(config):
    config = dict(config)
    random.seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    torch.manual_seed(int(config["seed"]))
    device = select_device(config["device"])
    train_paths = load_split(config["data_dir"], "train")
    val_paths = load_split(config["data_dir"], "validation")
    if set(p.family for p in train_paths) != set(FAMILIES) or set(p.family for p in val_paths) != set(FAMILIES):
        raise ValueError("Both splits must contain TMU and TCUE paths")
    norm = fit_normalization(train_paths)
    if int(config["latent_dim"]) < 1 or int(config["window_size"]) < 1:
        raise ValueError("latent_dim and window_size must be positive")
    out = _new_run_directory(Path(config["output_dir"]))
    config["output_base_dir"] = config["output_dir"]
    config["output_dir"] = str(out)
    model = build_model(config, norm).to(device)
    history = {"formal_train": [], "formal": [], "formal_rejected": [],
               "posttrain_train": [], "posttrain": []}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "normalization.json").write_text(json.dumps(norm.to_dict(), indent=2), encoding="utf-8")
    print(f"FLARE-P graph: {len(train_paths)} train, {len(val_paths)} validation, "
          f"{train_paths[0].length} frames, {train_paths[0].particle_count} grains, device={device}",
          flush=True)
    _formal_train(model, train_paths, val_paths, config, norm, device, out, history)
    if int(config["posttrain_epochs"]) > 0:
        _posttrain(model, train_paths, val_paths, config, norm, device, out, history)
    return out / "best.pt"
