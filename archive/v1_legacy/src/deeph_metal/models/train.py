"""Unified campaign-compatible JAX/Flax training & evaluation CLI for Routes A/B/D/E/F/G.

Operational contract (`tools/campaign.py`, §6.1.2):
- Writes `metrics.jsonl` every log/validation step.
- Writes atomic `heartbeat.json` every `--heartbeat-sec` (default 60s) with GPU/RAM/disk/step/loss.
- Saves atomic checkpoints `last.ckpt` & `best.ckpt` every `--checkpoint-min` (default 20 min),
  after every validation pass, and cleanly before `--wall-limit-sec`.
  Restores exact `(params, opt_state, rng_key, global_step, sampler_position, best_val_metric,
  k_sampler_state, lr_state, model_config)` on `--resume`.
- Steady-state benchmarking via `--benchmark-steps 100` with `jax.block_until_ready` device sync.
- Distinct exit codes:
  - `0`: clean completion with valid `result.json`
  - `42`: NaN / Inf detected (hard-blocks dependents per `monitor.py`)
  - `43`: OOM detected (triggers `max_oom_reconfigs=1` per `monitor.py`)
- Exports predicted `hamiltonians_pred.h5` via `export_predicted_hamiltonian_h5` for direct
  evaluation by `deeph_metal.physics.evaluator`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
import zipfile

import flax.serialization as flax_ser
import jax
import jax.numpy as jnp
import numpy as np
import optax

from deeph_metal.campaign.monitor import write_heartbeat_atomic, write_json_atomic
from deeph_metal.physics.io import DeepHStructure
from .graph_data import (
    GraphSample,
    build_graph_sample,
    export_predicted_hamiltonian_h5,
    load_dataset_from_split,
    pad_graph_to_bucket,
)
from .hamiltonian_net import (
    HamiltonianNet,
    HamiltonianNetConfig,
    compute_mulliken_occupations_jax,
    count_parameters,
    hive_euler_inference,
    hive_fixed_grid_prefix_inference,
    make_route_e_config,
    shuffle_atom_occupations,
    strip_aux_params,
)
from .losses import (
    KPointSampler,
    compute_route_b_loss,
    masked_block_mse,
)

EXIT_OK = 0
EXIT_NAN = 42
EXIT_OOM = 43


@dataclass
class TrainConfig:
    """Full configuration for a training/eval run."""

    task: str = "T08"
    output_dir: str = "runs/debug"
    # Data
    data_dir: str = ""
    split_json: str = ""
    manifest_csv: str = ""
    train_role: str = "backbone_train"
    val_role: str = "router_dev"
    allow_locked_test: bool = False
    max_train_structures: int | None = None
    max_val_structures: int | None = None
    synthetic_demo: bool = False
    # Architecture
    mode: str = "direct"  # "direct" | "hive"
    hidden_dim: int = 192
    edge_dim: int = 192
    n_unique_blocks: int = 4
    n_repeats: int = 1
    route_e_config: str = ""  # e.g. "4x1", "2x2", "1x4", "2x2_wide"
    route_e_match_params: bool = False
    max_orb: int = 24
    grad_checkpoint: bool = False
    # HIVE
    sigma_H: float = 2.0
    hive_k_eval: tuple[int, ...] = (2, 4, 8)
    hive_prefix_grid: int = 8
    # Route B & D
    loss_type: str = "pure_H"
    lambda_resp: float = 0.1
    eta_band: float = 0.1
    tau_eV: float = 0.05
    window_eV: float = 0.25
    include_delta_mu: bool = True
    remove_global_gauge: bool = False
    k_sampler: str = "uniform"
    n_train_k: int = 4
    kmesh: tuple[int, int, int] = (4, 4, 4)
    # Route F
    feedback_mode: str = "none"
    feedback_dim: int = 64
    feedback_rounds: int = 1
    freeze_backbone: bool = False
    # Route G
    aux_mode: str = "none"
    aux_dim: int = 128
    aux_weight: float = 0.1
    # Optimization & schedule
    seed: int = 0
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    max_steps: int = 100
    benchmark_steps: int = 0
    val_every: int = 50
    log_every: int = 10
    heartbeat_sec: float = 60.0
    checkpoint_min: float = 20.0
    wall_limit_sec: float = 0.0
    resume: bool = False
    resume_from: str = ""
    init_backbone_from: str = ""
    export_preds: bool = False
    export_use_npz: bool = False
    # Optional fault injection for unit testing NaN exit code 42
    inject_nan_step: int = -1


# ---------------------------------------------------------------------------
# System telemetry for heartbeat.json
# ---------------------------------------------------------------------------


def _query_system_telemetry(output_dir: Path) -> dict[str, Any]:
    """Collect lightweight GPU VRAM/util, RAM, and disk metrics for heartbeat.json."""
    info: dict[str, Any] = {
        "vram_used_mb": 0.0,
        "vram_total_mb": 0.0,
        "gpu_util_pct": 0.0,
        "ram_used_pct": 0.0,
        "free_disk_gb": 0.0,
        "gpu_uuid": None,
    }
    try:
        usage = shutil.disk_usage(output_dir if output_dir.exists() else output_dir.parent)
        info["free_disk_gb"] = round(usage.free / (1024.0**3), 2)
    except OSError:
        pass

    # Query nvidia-smi only if CUDA devices present
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0].split(",")
            if len(first) >= 4:
                info["gpu_uuid"] = first[0].strip()
                info["vram_used_mb"] = float(first[1].strip())
                info["vram_total_mb"] = float(first[2].strip())
                info["gpu_util_pct"] = float(first[3].strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass

    return info


# ---------------------------------------------------------------------------
# Atomic ZIP+Msgpack Checkpoint I/O (readable by monitor.verify_checkpoint_readable)
# ---------------------------------------------------------------------------


def save_training_checkpoint_atomic(
    ckpt_path: Path,
    *,
    params: Any,
    opt_state: Any,
    rng_key: jax.Array,
    global_step: int,
    sampler_position: int,
    best_val_metric: float,
    model_config: HamiltonianNetConfig,
    lr_value: float,
    k_sampler_state: Mapping[str, Any] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write resumable checkpoint (ZIP with `meta.json`, `params.msgpack`, `opt_state.msgpack`).

    Starts with `PK\\x03\\x04` magic bytes, passing `deeph_metal.campaign.monitor.verify_checkpoint_readable`.
    """
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_name(f".{ckpt_path.name}.{os.getpid()}.{time.time_ns()}.tmp")

    # Convert JAX arrays to host numpy before msgpack serialization
    params_np = jax.device_get(params)
    opt_np = jax.device_get(opt_state)
    rng_arr = np.asarray(jax.device_get(rng_key), dtype=np.uint32)

    meta: dict[str, Any] = {
        "format": "deeph_metal_jax_ckpt_v1",
        "saved_at": time.time(),
        "global_step": int(global_step),
        "sampler_position": int(sampler_position),
        "best_val_metric": float(best_val_metric),
        "lr_state": {"lr": float(lr_value)},
        "rng_key_u32": rng_arr.tolist(),
        "amp_state": {"precision": "fp32"},
        "model_config": model_config.to_dict(),
        "k_sampler_state": dict(k_sampler_state) if k_sampler_state else {},
    }
    if extra_meta:
        meta["extra"] = dict(extra_meta)

    params_bytes = flax_ser.to_bytes(params_np)
    opt_bytes = flax_ser.to_bytes(opt_np)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("meta.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")
        zf.writestr("params.msgpack", params_bytes)
        zf.writestr("opt_state.msgpack", opt_bytes)

    with open(tmp, "wb") as fh:
        fh.write(buf.getvalue())
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, ckpt_path)
    return ckpt_path


def _tree_l2_norm(tree: Any) -> jnp.ndarray:
    """Optax 0.2.6 / 0.2.8 compatible global L2 norm without deprecation warnings."""
    if hasattr(optax, "tree") and hasattr(optax.tree, "norm"):
        return optax.tree.norm(tree)
    return optax.global_norm(tree)


def load_backbone_params_into_template(
    ckpt_path: Path,
    params_template: Any,
) -> tuple[Any, list[str]]:
    """Warm-start matching top-level parameter subtrees from `ckpt_path` into `params_template`.

    Enables T21 frozen-backbone feedback (loading `T08_direct_base/best.ckpt` into a model
    that adds `feedback_head`) and T10/T24 fine-tuning without PyTree key mismatch and while
    keeping `global_step = 0` and fresh optimizer state.
    """
    with zipfile.ZipFile(ckpt_path, mode="r") as zf:
        raw_tree = flax_ser.msgpack_restore(zf.read("params.msgpack"))

    def _merge(tmpl: Any, src: Any, path_prefix: str = "") -> tuple[Any, list[str]]:
        if isinstance(tmpl, Mapping) and isinstance(src, Mapping):
            merged: dict[str, Any] = {}
            loaded_keys: list[str] = []
            for k, v_tmpl in tmpl.items():
                sk = str(k)
                if sk in src:
                    v_new, sub_loaded = _merge(v_tmpl, src[sk], f"{path_prefix}.{sk}" if path_prefix else sk)
                    merged[k] = v_new
                    loaded_keys.extend(sub_loaded)
                else:
                    merged[k] = v_tmpl
            return merged, loaded_keys
        # Leaf array: load only when shape matches template strictly
        tmpl_arr = jnp.asarray(tmpl)
        src_arr = np.asarray(src)
        if tuple(src_arr.shape) == tuple(tmpl_arr.shape):
            return jnp.asarray(src_arr, dtype=tmpl_arr.dtype), [path_prefix]
        return tmpl, []

    merged_params, loaded_leaves = _merge(params_template, raw_tree)
    return merged_params, loaded_leaves


def load_training_checkpoint(
    ckpt_path: Path,
    *,
    params_template: Any,
    opt_state_template: Any,
) -> dict[str, Any]:
    """Load checkpoint saved by `save_training_checkpoint_atomic` and restore exact state."""
    with zipfile.ZipFile(ckpt_path, mode="r") as zf:
        meta = json.loads(zf.read("meta.json").decode("utf-8"))
        params = flax_ser.from_bytes(params_template, zf.read("params.msgpack"))
        opt_state = flax_ser.from_bytes(opt_state_template, zf.read("opt_state.msgpack"))

    # Put restored arrays on JAX device cleanly
    params = jax.tree_util.tree_map(jnp.asarray, params)
    opt_state = jax.tree_util.tree_map(
        lambda x: jnp.asarray(x) if isinstance(x, (np.ndarray, jnp.ndarray)) else x,
        opt_state,
    )
    rng_key = jnp.asarray(meta["rng_key_u32"], dtype=jnp.uint32)
    return {
        "meta": meta,
        "params": params,
        "opt_state": opt_state,
        "rng_key": rng_key,
        "global_step": int(meta["global_step"]),
        "sampler_position": int(meta["sampler_position"]),
        "best_val_metric": float(meta["best_val_metric"]),
        "k_sampler_state": meta.get("k_sampler_state", {}),
    }


# ---------------------------------------------------------------------------
# Synthetic crystal generator (for self-contained CLI / resume smoke tests)
# ---------------------------------------------------------------------------


def make_synthetic_metal_structure(
    seed: int = 0,
    n_atoms: int = 2,
    orbitals_per_atom: Sequence[int] = (0, 1),
    n_electrons: float | None = None,
    spinful: bool = False,
) -> DeepHStructure:
    """Create a physically valid non-orthogonal periodic metallic DeepHStructure for testing."""
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    ls_per_atom = [list(orbitals_per_atom) for _ in range(n_atoms)]
    orb_counts = [sum(2 * int(lv) + 1 for lv in ls) for ls in ls_per_atom]
    counts = [c * (2 if spinful else 1) for c in orb_counts]
    n_ao = int(sum(counts))

    a_lat = 3.6 + 0.05 * float(rng.standard_normal())
    lattice = a_lat * np.eye(3, dtype=np.float64)
    rlat = 2.0 * np.pi * np.linalg.inv(lattice).T
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])[:n_atoms]
    if n_atoms > 4:
        extra = rng.uniform(0.0, 1.0, size=(n_atoms - 4, 3))
        frac = np.vstack([frac, extra])
    frac = frac + 0.02 * rng.standard_normal(frac.shape)
    site_positions = (lattice @ frac.T).astype(np.float64)

    # Strictly PD Hermitian overlap S(0) + small Hermitian nearest-neighbor hopping S(±e_x)
    base_s = np.eye(n_ao, dtype=np.complex128)
    off_s = 0.04 * rng.standard_normal((n_ao, n_ao))
    if spinful:
        off_s = off_s + 0.01j * rng.standard_normal((n_ao, n_ao))
    S0 = base_s + 0.5 * (off_s + off_s.conj().T)
    np.fill_diagonal(S0, 1.0)
    S_hop = 0.015 * rng.standard_normal((n_ao, n_ao))
    if spinful:
        S_hop = S_hop + 0.005j * rng.standard_normal((n_ao, n_ao))

    # Metallic Hamiltonian with bands crossing 0 eV
    diag_h = np.linspace(-1.5, 1.5, n_ao) + 0.1 * rng.standard_normal(n_ao)
    raw_h0 = 0.25 * rng.standard_normal((n_ao, n_ao))
    if spinful:
        raw_h0 = raw_h0 + 0.05j * rng.standard_normal((n_ao, n_ao))
    H0 = 0.5 * (raw_h0 + raw_h0.conj().T)
    np.fill_diagonal(H0, diag_h)
    H_hop = 0.18 * rng.standard_normal((n_ao, n_ao))
    if spinful:
        H_hop = H_hop + 0.04j * rng.standard_normal((n_ao, n_ao))

    H_R = {
        (0, 0, 0): sp.csc_matrix(H0),
        (1, 0, 0): sp.csc_matrix(H_hop),
        (-1, 0, 0): sp.csc_matrix(H_hop.conj().T),
    }
    S_R = {
        (0, 0, 0): sp.csc_matrix(S0),
        (1, 0, 0): sp.csc_matrix(S_hop),
        (-1, 0, 0): sp.csc_matrix(S_hop.conj().T),
    }

    ne = float(n_electrons) if n_electrons is not None else float(n_ao)  # half filling for spinless (g_s=2)
    return DeepHStructure(
        n_ao=n_ao,
        counts=counts,
        ls_per_atom=ls_per_atom,
        species_per_atom=["Cu" if i % 2 == 0 else "Al" for i in range(n_atoms)],
        lattice=lattice,
        rlat=rlat,
        site_positions=site_positions,
        H_R=H_R,
        S_R=S_R,
        spinful=spinful,
        orthogonal_basis=False,
        n_electrons=ne,
        source_format="synthetic",
        orbital_order="wiki",
    )


# ---------------------------------------------------------------------------
# Route G auxiliary loss computation
# ---------------------------------------------------------------------------


def _compute_route_g_aux_loss(
    aux_preds: Mapping[str, jnp.ndarray],
    graph_jax: Mapping[str, jnp.ndarray],
    aux_mode: str,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Compute Route G auxiliary loss (separate diagonal/off-diagonal density reporting per §4.G)."""
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    info: dict[str, jnp.ndarray] = {}
    if aux_mode == "none" or not aux_preds:
        return zero, info

    total_aux = zero
    if "orbital_occ" in aux_preds and "ref_node_orb_occ" in graph_jax:
        mask = graph_jax["orb_mask"]
        diff = (aux_preds["orbital_occ"] - graph_jax["ref_node_orb_occ"]) * mask
        l_orb = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask), 1.0)
        total_aux = total_aux + l_orb
        info["aux_orbital_occ_loss"] = l_orb

    if "density_block" in aux_preds and "ref_density_blocks" in graph_jax:
        bmask = graph_jax["block_mask"][..., None] * graph_jax["edge_mask"][:, None, None, None]
        diff = aux_preds["density_block"] - graph_jax["ref_density_blocks"]
        is_self = graph_jax["is_self_edge"][:, None, None, None]
        diag_mask = bmask * is_self
        off_mask = bmask * (1.0 - is_self)
        l_diag = jnp.sum((diff * diff) * diag_mask) / jnp.maximum(jnp.sum(diag_mask) * diff.shape[-1], 1.0)
        l_off = jnp.sum((diff * diff) * off_mask) / jnp.maximum(jnp.sum(off_mask) * diff.shape[-1], 1.0)
        l_dens = l_diag + l_off
        total_aux = total_aux + l_dens
        info["aux_density_diag_loss"] = l_diag
        info["aux_density_offdiag_loss"] = l_off

    if "nonphys_node" in aux_preds and "nonphys_node_target" in graph_jax:
        mask = graph_jax["orb_mask"]
        diff = (aux_preds["nonphys_node"] - graph_jax["nonphys_node_target"]) * mask
        l_np_n = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(mask), 1.0)
        total_aux = total_aux + l_np_n
        info["aux_nonphys_node_loss"] = l_np_n

    if "nonphys_edge" in aux_preds and "nonphys_edge_target" in graph_jax:
        bmask = graph_jax["block_mask"][..., None] * graph_jax["edge_mask"][:, None, None, None]
        diff = (aux_preds["nonphys_edge"] - graph_jax["nonphys_edge_target"]) * bmask
        l_np_e = jnp.sum(diff * diff) / jnp.maximum(jnp.sum(bmask) * diff.shape[-1], 1.0)
        total_aux = total_aux + l_np_e
        info["aux_nonphys_edge_loss"] = l_np_e

    info["aux_loss"] = total_aux
    return total_aux, info


# ---------------------------------------------------------------------------
# Core Trainer
# ---------------------------------------------------------------------------


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("resource_exhausted", "out of memory", "cuda_error_out_of_memory", "oom"))


def _check_finite_tree(tree: Any) -> bool:
    for leaf in jax.tree_util.tree_leaves(tree):
        arr = np.asarray(leaf)
        if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
            if not np.all(np.isfinite(arr)):
                return False
    return True


def _build_model_config(cfg: TrainConfig, max_orb: int, n_comp: int, geom_dim: int) -> HamiltonianNetConfig:
    if cfg.route_e_config:
        return make_route_e_config(
            cfg.route_e_config,
            base_hidden_dim=cfg.hidden_dim,
            max_orb=max_orb,
            n_comp=n_comp,
            mode=cfg.mode,
            match_params=cfg.route_e_match_params,
            geom_dim=geom_dim,
            sigma_H=cfg.sigma_H,
            feedback_mode=cfg.feedback_mode,
            feedback_dim=cfg.feedback_dim,
            freeze_backbone_for_feedback=cfg.freeze_backbone,
            aux_mode=cfg.aux_mode,
            aux_dim=cfg.aux_dim,
            grad_checkpoint=cfg.grad_checkpoint,
        )
    return HamiltonianNetConfig(
        hidden_dim=cfg.hidden_dim,
        edge_dim=cfg.edge_dim,
        n_unique_blocks=cfg.n_unique_blocks,
        n_repeats=cfg.n_repeats,
        max_orb=max_orb,
        n_comp=n_comp,
        mode=cfg.mode,
        sigma_H=cfg.sigma_H,
        feedback_mode=cfg.feedback_mode,
        feedback_dim=cfg.feedback_dim,
        freeze_backbone_for_feedback=cfg.freeze_backbone,
        aux_mode=cfg.aux_mode,
        aux_dim=cfg.aux_dim,
        grad_checkpoint=cfg.grad_checkpoint,
    )


def _make_freeze_backbone_mask(params: Any) -> Any:
    """Boolean PyTree mask selecting ONLY `feedback_head` leaves for frozen-backbone T21 training."""
    def _recurse(node: Any, in_feedback: bool) -> Any:
        if isinstance(node, Mapping):
            return {
                k: _recurse(v, in_feedback or (str(k) == "feedback_head"))
                for k, v in node.items()
            }
        return in_feedback

    return _recurse(params, False)


def _unify_orbital_buckets(
    train_samples: list[GraphSample],
    val_samples: list[GraphSample],
) -> tuple[list[GraphSample], list[GraphSample]]:
    """Ensure train and val splits share an identical `max_orb` bucket so `model.apply` never mismatches."""
    all_samps = list(train_samples) + list(val_samples)
    if not all_samps:
        return train_samples, val_samples
    common_orb = max(int(s.max_orb) for s in all_samps)
    new_train = [
        s if int(s.max_orb) == common_orb else pad_graph_to_bucket(
            s, node_bucket=s.atom_z.shape[0], edge_bucket=s.src_idx.shape[0], orb_bucket=common_orb
        )
        for s in train_samples
    ]
    new_val = [
        s if int(s.max_orb) == common_orb else pad_graph_to_bucket(
            s, node_bucket=s.atom_z.shape[0], edge_bucket=s.src_idx.shape[0], orb_bucket=common_orb
        )
        for s in val_samples
    ]
    return new_train, new_val


def run_training(
    cfg: TrainConfig,
    *,
    train_samples: list[GraphSample] | None = None,
    val_samples: list[GraphSample] | None = None,
    dataset_meta: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run training/benchmarking/eval with full checkpoint, heartbeat, and exit-code contract."""
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    result_path = out_dir / "result.json"

    t_wall_start = time.monotonic()
    last_hb_wall = 0.0
    last_ckpt_wall = t_wall_start
    global_step = 0

    def _emit_heartbeat(step: int, loss_val: float | None, phase: str) -> None:
        nonlocal last_hb_wall
        telem = _query_system_telemetry(out_dir)
        telem.update({"step": int(step), "loss": loss_val, "phase": phase})
        write_heartbeat_atomic(out_dir, telem)
        last_hb_wall = time.monotonic()

    def _append_metrics(record: Mapping[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(record), sort_keys=True) + "\n")
            fh.flush()

    def _write_failure(category: str, reason: str, exit_code: int, step: int) -> tuple[int, dict[str, Any]]:
        payload = {
            "status": "failed",
            "task_id": cfg.task,
            "failure_category": category,
            "failure_reason": reason,
            "exit_code": exit_code,
            "global_step": int(step),
            "split_hash": str((dataset_meta or {}).get("split_hash", "")),
            "data_hash": str((dataset_meta or {}).get("data_hash", "")),
            "metrics": {},
        }
        write_json_atomic(result_path, payload)
        print(f"[{category.upper()}] {reason}", file=sys.stderr, flush=True)
        return exit_code, payload

    try:
        _emit_heartbeat(0, None, "compile")

        # 1. Load or construct dataset
        need_spectral = (
            cfg.loss_type != "pure_H"
            or cfg.feedback_mode in ("mulliken_occ", "shuffled_occ_control")
            or cfg.aux_mode in ("orbital_occ", "density_block", "band_and_density")
        )
        meta: dict[str, str] = dict(dataset_meta or {})
        if train_samples is None or val_samples is None:
            if cfg.synthetic_demo:
                raw_train = [
                    build_graph_sample(
                        make_synthetic_metal_structure(seed=100 + i),
                        structure_id=f"synth_train_{i}",
                        compute_spectral_cache=need_spectral,
                        kmesh=cfg.kmesh,
                        smearing_eV=cfg.tau_eV,
                    )
                    for i in range(4)
                ]
                raw_val = [
                    build_graph_sample(
                        make_synthetic_metal_structure(seed=200 + i),
                        structure_id=f"synth_val_{i}",
                        compute_spectral_cache=need_spectral,
                        kmesh=cfg.kmesh,
                        smearing_eV=cfg.tau_eV,
                    )
                    for i in range(2)
                ]
                orb_b = max(max(s.max_orb for s in raw_train), max(s.max_orb for s in raw_val))
                train_samples = [pad_graph_to_bucket(s, orb_bucket=orb_b) for s in raw_train]
                val_samples = [pad_graph_to_bucket(s, orb_bucket=orb_b) for s in raw_val]
                meta.setdefault("split_hash", "synthetic_demo_split")
                meta.setdefault("data_hash", "synthetic_demo_data")
            else:
                if not cfg.data_dir or not cfg.split_json:
                    raise ValueError("Provide --data-dir and --split-json (or --synthetic-demo)")
                train_samples, train_meta = load_dataset_from_split(
                    cfg.data_dir,
                    cfg.split_json,
                    cfg.train_role,
                    manifest_csv=cfg.manifest_csv or None,
                    allow_locked_test=cfg.allow_locked_test,
                    max_structures=cfg.max_train_structures,
                    compute_spectral_cache=need_spectral,
                    kmesh=cfg.kmesh,
                    smearing_eV=cfg.tau_eV,
                )
                val_samples, val_meta = load_dataset_from_split(
                    cfg.data_dir,
                    cfg.split_json,
                    cfg.val_role,
                    manifest_csv=cfg.manifest_csv or None,
                    allow_locked_test=cfg.allow_locked_test,
                    max_structures=cfg.max_val_structures,
                    compute_spectral_cache=need_spectral,
                    kmesh=cfg.kmesh,
                    smearing_eV=cfg.tau_eV,
                )
                meta.setdefault("split_hash", train_meta["split_hash"])
                meta.setdefault("data_hash", train_meta["data_hash"])

        if not train_samples:
            raise ValueError("Empty training dataset")
        if not val_samples:
            val_samples = list(train_samples[:1])

        # Unify orbital buckets across train & val splits so BlockReadoutHead / edge_s_fc shapes match
        train_samples, val_samples = _unify_orbital_buckets(train_samples, val_samples)

        # Pre-convert graphs to JAX dicts
        train_jax = [s.to_jax_dict() for s in train_samples]
        val_jax = [s.to_jax_dict() for s in val_samples]

        sample0 = train_samples[0]
        model_cfg = _build_model_config(
            cfg,
            max_orb=sample0.max_orb,
            n_comp=sample0.n_comp,
            geom_dim=int(sample0.edge_geom_feats.shape[-1]),
        )
        model = HamiltonianNet(model_cfg)

        # Initialize parameters & Optax optimizer
        rng = jax.random.PRNGKey(int(cfg.seed))
        rng, init_key = jax.random.split(rng)
        init_occ = jnp.zeros((sample0.node_mask.shape[0],), dtype=jnp.float32)
        params = model.init(
            init_key,
            train_jax[0],
            X_t=jnp.zeros_like(train_jax[0]["H_target"]) if model_cfg.mode == "hive" else None,
            t=jnp.asarray(0.5, dtype=jnp.float32) if model_cfg.mode == "hive" else None,
            feedback_atom_occ=init_occ if model_cfg.feedback_mode != "none" else None,
            return_aux=(model_cfg.aux_mode != "none"),
        )
        n_params = count_parameters(params)

        base_opt = optax.chain(
            optax.clip_by_global_norm(float(cfg.grad_clip)),
            optax.adamw(learning_rate=float(cfg.lr), weight_decay=float(cfg.weight_decay)),
        )
        if cfg.freeze_backbone and model_cfg.feedback_mode != "none":
            # Mask BOTH gradient updates AND weight decay so frozen backbone stays bit-identical!
            fb_mask = _make_freeze_backbone_mask(params)
            optimizer = optax.masked(base_opt, fb_mask)
        else:
            optimizer = base_opt
        opt_state = optimizer.init(params)

        k_sampler = KPointSampler(
            strategy=cfg.k_sampler,
            n_samples=cfg.n_train_k,
            seed=cfg.seed,
        )

        # Resume from checkpoint if requested
        sampler_pos = 0
        best_val_loss = float("inf")
        resume_path: Path | None = None
        if cfg.resume_from:
            resume_path = Path(cfg.resume_from)
        elif cfg.resume and (out_dir / "last.ckpt").is_file():
            resume_path = out_dir / "last.ckpt"

        if resume_path is not None and resume_path.is_file():
            restored = load_training_checkpoint(
                resume_path, params_template=params, opt_state_template=opt_state
            )
            params = restored["params"]
            opt_state = restored["opt_state"]
            rng = restored["rng_key"]
            global_step = restored["global_step"]
            sampler_pos = restored["sampler_position"]
            best_val_loss = restored["best_val_metric"]
            if restored.get("k_sampler_state"):
                k_sampler.load_state_dict(restored["k_sampler_state"])
        elif cfg.init_backbone_from:
            init_ckpt = Path(cfg.init_backbone_from)
            if not init_ckpt.is_file():
                raise FileNotFoundError(f"--init-backbone-from checkpoint not found: {init_ckpt}")
            params, loaded_leaves = load_backbone_params_into_template(init_ckpt, params)
            if not loaded_leaves:
                raise ValueError(f"No matching backbone parameters found in {init_ckpt}")
            # Re-init optimizer cleanly for fine-tuning / frozen-backbone probe from step 0
            opt_state = optimizer.init(params)

        # 2. Define per-step loss & update function
        def _forward_with_feedback(
            p: Any,
            g_jax: Mapping[str, jnp.ndarray],
            samp: GraphSample,
            fb_rng: jax.Array,
            *,
            use_aux: bool = False,
        ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray], jnp.ndarray]:
            """Run forward pass with optional multi-round Route F feedback."""
            e_res = jnp.asarray(0.0, dtype=jnp.float32)
            if model_cfg.feedback_mode in ("mulliken_occ", "shuffled_occ_control"):
                occ = jnp.zeros((samp.node_mask.shape[0],), dtype=jnp.float32)
                aux_out: dict[str, jnp.ndarray] = {}
                H_curr = model.apply(p, g_jax, feedback_atom_occ=occ, return_aux=False)
                for _ in range(max(1, int(cfg.feedback_rounds))):
                    occ, e_res = compute_mulliken_occupations_jax(
                        H_curr, samp, smearing_eV=cfg.tau_eV
                    )
                    if model_cfg.feedback_mode == "shuffled_occ_control":
                        fb_rng, shuf_k = jax.random.split(fb_rng)
                        occ = shuffle_atom_occupations(occ, samp.n_atoms, shuf_k)
                    if use_aux:
                        H_curr, aux_out = model.apply(
                            p, g_jax, feedback_atom_occ=occ, return_aux=True
                        )
                    else:
                        H_curr = model.apply(p, g_jax, feedback_atom_occ=occ, return_aux=False)
                return H_curr, aux_out, e_res

            if use_aux:
                H_pred, aux_out = model.apply(p, g_jax, return_aux=True)
                return H_pred, aux_out, e_res
            H_pred = model.apply(p, g_jax, return_aux=False)
            return H_pred, {}, e_res

        def _train_step_impl(
            p: Any,
            o_state: Any,
            g_jax: Mapping[str, jnp.ndarray],
            samp: GraphSample,
            step_rng: jax.Array,
            k_indices: jnp.ndarray | None,
            k_weights: jnp.ndarray | None,
        ) -> tuple[Any, Any, jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray]]:
            t_rng, fb_rng = jax.random.split(step_rng)

            def loss_fn(curr_p: Any) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
                if model_cfg.mode == "hive":
                    # [R1] Eq. 2-4: Q = H* / sigma_H, X_t = t Q, L = ||f_theta(tQ, t) - Q||_M^2
                    t_val = jax.random.uniform(t_rng, shape=(), minval=0.0, maxval=1.0, dtype=jnp.float32)
                    Q = g_jax["H_target"] / float(model_cfg.sigma_H)
                    X_t = t_val * Q
                    if model_cfg.aux_mode != "none":
                        q_pred, aux_preds = model.apply(curr_p, g_jax, X_t=X_t, t=t_val, return_aux=True)
                    else:
                        q_pred = model.apply(curr_p, g_jax, X_t=X_t, t=t_val, return_aux=False)
                        aux_preds = {}
                    l_hive = masked_block_mse(
                        q_pred, Q, g_jax["block_mask"], g_jax["edge_mask"]
                    )
                    l_aux, aux_info = _compute_route_g_aux_loss(aux_preds, g_jax, model_cfg.aux_mode)
                    total = l_hive + float(cfg.aux_weight) * l_aux
                    info = {"loss_hive": l_hive, "loss_H": l_hive * (float(model_cfg.sigma_H) ** 2), **aux_info}
                    return total, info

                H_pred, aux_preds, e_res = _forward_with_feedback(
                    curr_p, g_jax, samp, fb_rng, use_aux=(model_cfg.aux_mode != "none")
                )
                l_main, main_info = compute_route_b_loss(
                    H_pred,
                    samp,
                    loss_type=cfg.loss_type,
                    k_indices=k_indices,
                    k_weights_override=k_weights,
                    lambda_resp=cfg.lambda_resp,
                    eta_band=cfg.eta_band,
                    tau_eV=cfg.tau_eV,
                    window_eV=cfg.window_eV,
                    include_delta_mu=cfg.include_delta_mu,
                    remove_global_gauge=cfg.remove_global_gauge,
                )
                l_aux, aux_info = _compute_route_g_aux_loss(aux_preds, g_jax, model_cfg.aux_mode)
                total = l_main + float(cfg.aux_weight) * l_aux
                info = {**main_info, **aux_info, "electron_count_residual": e_res}
                return total, info

            (loss_val, aux_info), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            grad_norm = _tree_l2_norm(grads)
            updates, next_opt = optimizer.update(grads, o_state, p)
            next_p = optax.apply_updates(p, updates)
            return next_p, next_opt, loss_val, grad_norm, aux_info

        # 3. Validation routine
        def _evaluate_val(curr_p: Any, step_num: int) -> dict[str, Any]:
            _emit_heartbeat(step_num, None, "val")
            eval_p = strip_aux_params(curr_p) if model_cfg.aux_mode != "none" else curr_p
            losses: list[float] = []
            hive_k_metrics: dict[str, list[float]] = {}
            hive_dm_metrics: dict[str, list[float]] = {}
            e_residuals: list[float] = []

            for v_samp, v_jax in zip(val_samples, val_jax):
                if model_cfg.mode == "hive":
                    # Track BOTH independent K and fixed-K=8 prefix means separately!
                    q0_cache = None
                    for K in cfg.hive_k_eval:
                        res = hive_euler_inference(
                            model.apply, eval_p, v_jax, K=int(K), sigma_H=model_cfg.sigma_H, q0_cached=q0_cache
                        )
                        if q0_cache is None:
                            q0_cache = res["q0"]
                        mse_k = float(
                            masked_block_mse(
                                res["H_pred"], v_jax["H_target"], v_jax["block_mask"], v_jax["edge_mask"]
                            )
                        )
                        hive_k_metrics.setdefault(res["action"], []).append(mse_k)
                        hive_dm_metrics.setdefault(res["action"], []).append(float(res["D_M"]))
                    # Fixed-grid prefix means (strictly separate from independent K!)
                    p_lens = tuple(m for m in (1, 2, 4, cfg.hive_prefix_grid) if m <= cfg.hive_prefix_grid)
                    pref_res = hive_fixed_grid_prefix_inference(
                        model.apply, eval_p, v_jax, K_grid=cfg.hive_prefix_grid, prefix_lens=p_lens, sigma_H=model_cfg.sigma_H
                    )
                    for m, pres in pref_res.items():
                        mse_p = float(
                            masked_block_mse(
                                pres["H_pred"], v_jax["H_target"], v_jax["block_mask"], v_jax["edge_mask"]
                            )
                        )
                        hive_k_metrics.setdefault(pres["action"], []).append(mse_p)
                        hive_dm_metrics.setdefault(pres["action"], []).append(float(pres["D_M"]))
                    # Primary val loss: highest independent K MSE
                    primary_k = f"hive_K{max(cfg.hive_k_eval)}"
                    losses.append(hive_k_metrics[primary_k][-1])
                else:
                    H_pred, _, e_res = _forward_with_feedback(
                        eval_p, v_jax, v_samp, jax.random.PRNGKey(cfg.seed + 999)
                    )
                    mse = float(
                        masked_block_mse(
                            H_pred, v_jax["H_target"], v_jax["block_mask"], v_jax["edge_mask"]
                        )
                    )
                    losses.append(mse)
                    e_residuals.append(float(e_res))

            val_out: dict[str, Any] = {
                "val_loss_H": float(np.mean(losses)),
                "val_rmse_meV": 1000.0 * float(np.sqrt(max(float(np.mean(losses)), 0.0))),
            }
            for act, vals in hive_k_metrics.items():
                val_out[f"val_mse_{act}"] = float(np.mean(vals))
                val_out[f"val_dm_{act}"] = float(np.mean(hive_dm_metrics[act]))
            if e_residuals:
                val_out["val_electron_count_residual_max"] = float(np.max(e_residuals))
            return val_out

        # 4. Training loop (supports --max-steps and --benchmark-steps steady-state timing)
        target_steps = int(cfg.benchmark_steps) if cfg.benchmark_steps > 0 else int(cfg.max_steps)
        compile_sec = 0.0
        step_times_ms: list[float] = []
        last_train_loss = float("nan")
        stopped_by_wall_limit = False

        # Cache JIT-compiled step functions keyed by bucket shape signature!
        # - For pure_H & HIVE (without Mulliken feedback), step depends ONLY on (N_pad, E_pad, O_pad),
        #   so 444 MP-12k structures share just ~4-8 XLA compilations instead of 444!
        # - For spectral / Mulliken losses, cache per structure's spectral-scatter signature.
        use_pure_bucket_jit = (
            (model_cfg.mode == "hive")
            or (
                cfg.loss_type == "pure_H"
                and model_cfg.feedback_mode not in ("mulliken_occ", "shuffled_occ_control")
            )
        )
        jitted_steps: dict[Any, Any] = {}

        if use_pure_bucket_jit:
            @jax.jit
            def _pure_bucket_step(p, o_state, g_jax, step_rng):
                t_rng, _ = jax.random.split(step_rng)

                def loss_fn(curr_p: Any) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
                    if model_cfg.mode == "hive":
                        t_val = jax.random.uniform(
                            t_rng, shape=(), minval=0.0, maxval=1.0, dtype=jnp.float32
                        )
                        Q = g_jax["H_target"] / float(model_cfg.sigma_H)
                        X_t = t_val * Q
                        if model_cfg.aux_mode != "none":
                            q_pred, aux_preds = model.apply(
                                curr_p, g_jax, X_t=X_t, t=t_val, return_aux=True
                            )
                        else:
                            q_pred = model.apply(
                                curr_p, g_jax, X_t=X_t, t=t_val, return_aux=False
                            )
                            aux_preds = {}
                        l_hive = masked_block_mse(
                            q_pred, Q, g_jax["block_mask"], g_jax["edge_mask"]
                        )
                        l_aux, aux_info = _compute_route_g_aux_loss(
                            aux_preds, g_jax, model_cfg.aux_mode
                        )
                        total = l_hive + float(cfg.aux_weight) * l_aux
                        info = {
                            "loss_hive": l_hive,
                            "loss_H": l_hive * (float(model_cfg.sigma_H) ** 2),
                            **aux_info,
                        }
                        return total, info

                    if model_cfg.aux_mode != "none":
                        H_pred, aux_preds = model.apply(curr_p, g_jax, return_aux=True)
                    else:
                        H_pred = model.apply(curr_p, g_jax, return_aux=False)
                        aux_preds = {}
                    l_h = masked_block_mse(
                        H_pred,
                        g_jax["H_target"],
                        g_jax["block_mask"],
                        g_jax["edge_mask"],
                        S_blocks=g_jax["S_blocks"],
                        remove_global_gauge=cfg.remove_global_gauge,
                    )
                    l_aux, aux_info = _compute_route_g_aux_loss(
                        aux_preds, g_jax, model_cfg.aux_mode
                    )
                    total = l_h + float(cfg.aux_weight) * l_aux
                    return total, {"loss_H": l_h, **aux_info}

                (loss_val, aux_info), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
                grad_norm = _tree_l2_norm(grads)
                updates, next_opt = optimizer.update(grads, o_state, p)
                next_p = optax.apply_updates(p, updates)
                return next_p, next_opt, loss_val, grad_norm, aux_info

        while global_step < target_steps:
            idx = sampler_pos % len(train_samples)
            samp = train_samples[idx]
            g_jax = train_jax[idx]
            sampler_pos += 1
            global_step += 1

            rng, step_rng = jax.random.split(rng)

            # Optional Route D k-point sampling
            k_idx_j: jnp.ndarray | None = None
            k_w_j: jnp.ndarray | None = None
            k_idx_np: np.ndarray | None = None
            if cfg.loss_type != "pure_H" and samp.spectral_cache is not None and model_cfg.mode == "direct":
                k_idx_np, k_w_np, _ = k_sampler.sample(samp.structure_id, samp.spectral_cache)
                k_idx_j = jnp.asarray(k_idx_np, dtype=jnp.int32)
                k_w_j = jnp.asarray(k_w_np, dtype=jnp.float32)

            t0 = time.perf_counter()
            if use_pure_bucket_jit:
                # Bucket-keyed JIT: JAX automatically caches by (N_pad, E_pad, O_pad) shapes only!
                params, opt_state, loss_arr, gnorm_arr, aux_info = _pure_bucket_step(
                    params, opt_state, g_jax, step_rng
                )
            else:
                if samp.structure_id not in jitted_steps:
                    def _make_step(bound_samp: GraphSample):
                        @jax.jit
                        def _step(p, o, gj, sr, ki, kw):
                            return _train_step_impl(p, o, gj, bound_samp, sr, ki, kw)
                        return _step
                    jitted_steps[samp.structure_id] = _make_step(samp)

                params, opt_state, loss_arr, gnorm_arr, aux_info = jitted_steps[samp.structure_id](
                    params, opt_state, g_jax, step_rng, k_idx_j, k_w_j
                )
            # Explicit JAX device synchronization for accurate step/compile timing!
            jax.block_until_ready((loss_arr, gnorm_arr))
            dt_sec = time.perf_counter() - t0

            if global_step == 1 and compile_sec == 0.0:
                compile_sec = dt_sec
            else:
                step_times_ms.append(1000.0 * dt_sec)

            loss_val = float(loss_arr)
            gnorm_val = float(gnorm_arr)

            # Optional fault injection for unit testing NaN exit code 42
            if cfg.inject_nan_step > 0 and global_step == cfg.inject_nan_step:
                loss_val = float("nan")

            # NaN / Inf early exit with exit code 42 (hard-blocks dependents!)
            if (not math.isfinite(loss_val)) or (not math.isfinite(gnorm_val)) or (not _check_finite_tree(params)):
                return _write_failure(
                    "nan",
                    f"NaN detected: non-finite loss ({loss_val}) or grad norm ({gnorm_val}) at step {global_step}",
                    EXIT_NAN,
                    global_step,
                )

            last_train_loss = loss_val

            # Update Route D residual-weighted k-point sampler history
            if (
                k_idx_np is not None
                and "per_k_loss" in aux_info
                and samp.spectral_cache is not None
            ):
                k_sampler.update_residuals(
                    samp.structure_id,
                    k_idx_np,
                    np.asarray(jax.device_get(aux_info["per_k_loss"])),
                    int(samp.spectral_cache.kpoints.shape[0]),
                )

            # Periodic logging
            if global_step == 1 or global_step % max(int(cfg.log_every), 1) == 0 or global_step == target_steps:
                rec = {
                    "step": global_step,
                    "phase": "train",
                    "train_loss": loss_val,
                    "grad_norm": gnorm_val,
                    "lr": float(cfg.lr),
                    "step_ms": 1000.0 * dt_sec,
                    "wall_sec": time.monotonic() - t_wall_start,
                }
                _append_metrics(rec)

            # Periodic heartbeat (every 60s default)
            now_wall = time.monotonic()
            if (now_wall - last_hb_wall) >= float(cfg.heartbeat_sec):
                _emit_heartbeat(global_step, loss_val, "train")

            # Periodic validation + post-val atomic checkpoint
            if cfg.benchmark_steps == 0 and (
                global_step % max(int(cfg.val_every), 1) == 0 or global_step == target_steps
            ):
                val_metrics = _evaluate_val(params, global_step)
                if not all(math.isfinite(float(v)) for v in val_metrics.values()):
                    return _write_failure(
                        "nan",
                        f"NaN detected in validation metrics at step {global_step}: {val_metrics}",
                        EXIT_NAN,
                        global_step,
                    )
                val_loss = float(val_metrics["val_loss_H"])
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                _append_metrics({"step": global_step, "phase": "val", **val_metrics})
                save_training_checkpoint_atomic(
                    out_dir / "last.ckpt",
                    params=params,
                    opt_state=opt_state,
                    rng_key=rng,
                    global_step=global_step,
                    sampler_position=sampler_pos,
                    best_val_metric=best_val_loss,
                    model_config=model_cfg,
                    lr_value=cfg.lr,
                    k_sampler_state=k_sampler.state_dict(),
                )
                if is_best:
                    save_training_checkpoint_atomic(
                        out_dir / "best.ckpt",
                        params=params,
                        opt_state=opt_state,
                        rng_key=rng,
                        global_step=global_step,
                        sampler_position=sampler_pos,
                        best_val_metric=best_val_loss,
                        model_config=model_cfg,
                        lr_value=cfg.lr,
                        k_sampler_state=k_sampler.state_dict(),
                    )
                last_ckpt_wall = time.monotonic()

            # Time-based atomic checkpoint every 20 min (default)
            elif (now_wall - last_ckpt_wall) >= float(cfg.checkpoint_min) * 60.0:
                save_training_checkpoint_atomic(
                    out_dir / "last.ckpt",
                    params=params,
                    opt_state=opt_state,
                    rng_key=rng,
                    global_step=global_step,
                    sampler_position=sampler_pos,
                    best_val_metric=best_val_loss,
                    model_config=model_cfg,
                    lr_value=cfg.lr,
                    k_sampler_state=k_sampler.state_dict(),
                )
                last_ckpt_wall = time.monotonic()

            # Clean wall-limit exit with atomic checkpoint
            if cfg.wall_limit_sec > 0.0 and (time.monotonic() - t_wall_start) >= float(cfg.wall_limit_sec):
                save_training_checkpoint_atomic(
                    out_dir / "last.ckpt",
                    params=params,
                    opt_state=opt_state,
                    rng_key=rng,
                    global_step=global_step,
                    sampler_position=sampler_pos,
                    best_val_metric=best_val_loss,
                    model_config=model_cfg,
                    lr_value=cfg.lr,
                    k_sampler_state=k_sampler.state_dict(),
                )
                stopped_by_wall_limit = True
                break

        # Ensure last.ckpt exists even in benchmark mode
        if not (out_dir / "last.ckpt").is_file():
            save_training_checkpoint_atomic(
                out_dir / "last.ckpt",
                params=params,
                opt_state=opt_state,
                rng_key=rng,
                global_step=global_step,
                sampler_position=sampler_pos,
                best_val_metric=best_val_loss,
                model_config=model_cfg,
                lr_value=cfg.lr,
                k_sampler_state=k_sampler.state_dict(),
            )

        # Final validation metrics if benchmark_steps skipped val
        final_val = _evaluate_val(params, global_step)

        # 5. Export predicted hamiltonians_pred.h5 for deeph_metal.physics.evaluator
        exported_paths: list[str] = []
        if cfg.export_preds:
            _emit_heartbeat(global_step, last_train_loss, "export")
            eval_p = strip_aux_params(params) if model_cfg.aux_mode != "none" else params
            export_root = out_dir / "exported_preds"
            for v_samp, v_jax in zip(val_samples, val_jax):
                if model_cfg.mode == "hive":
                    k_fin = max(cfg.hive_k_eval)
                    H_pred = hive_euler_inference(
                        model.apply, eval_p, v_jax, K=int(k_fin), sigma_H=model_cfg.sigma_H
                    )["H_pred"]
                else:
                    H_pred, _, _ = _forward_with_feedback(
                        eval_p, v_jax, v_samp, jax.random.PRNGKey(cfg.seed + 999)
                    )
                safe_sid = v_samp.structure_id.replace("/", "__")
                h_name = "hamiltonians_pred.npz" if cfg.export_use_npz else "hamiltonians_pred.h5"
                epath = export_predicted_hamiltonian_h5(
                    np.asarray(jax.device_get(H_pred)),
                    v_samp,
                    export_root / safe_sid,
                    h_filename=h_name,
                    include_overlap=True,
                    use_npz=cfg.export_use_npz,
                )
                exported_paths.append(str(epath))

        # 6. Write standard result.json compatible with monitor.validate_attempt_output
        steady_ms = float(np.median(step_times_ms)) if step_times_ms else 1000.0 * compile_sec
        wall_total_sec = time.monotonic() - t_wall_start
        ckpt_ref = "best.ckpt" if (out_dir / "best.ckpt").is_file() else "last.ckpt"
        result_payload: dict[str, Any] = {
            "status": "succeeded",
            "task_id": cfg.task,
            "mode": model_cfg.mode,
            "loss_type": cfg.loss_type,
            "feedback_mode": model_cfg.feedback_mode,
            "aux_mode": model_cfg.aux_mode,
            "global_step": int(global_step),
            "stopped_by_wall_limit": stopped_by_wall_limit,
            "param_count": int(n_params),
            "model_config": model_cfg.to_dict(),
            "split_hash": str(meta.get("split_hash", "")),
            "data_hash": str(meta.get("data_hash", "")),
            "expected_samples": int(len(val_samples)),
            "completed_samples": int(len(val_samples)),
            "checkpoint_path": ckpt_ref,
            "exported_pred_dirs": exported_paths,
            "timing": {
                "compile_sec": float(compile_sec),
                "steady_step_ms": float(steady_ms),
                "wall_total_sec": float(wall_total_sec),
                "n_timed_steps": int(len(step_times_ms)),
            },
            "metrics": {
                "train_loss": float(last_train_loss) if math.isfinite(last_train_loss) else 0.0,
                "best_val_loss_H": float(best_val_loss) if math.isfinite(best_val_loss) else float(final_val["val_loss_H"]),
                **final_val,
            },
        }
        write_json_atomic(result_path, result_payload)
        _emit_heartbeat(global_step, last_train_loss if math.isfinite(last_train_loss) else 0.0, "done")
        return EXIT_OK, result_payload

    except BaseException as exc:
        if _is_oom_error(exc):
            return _write_failure(
                "oom",
                f"OutOfMemoryError / RESOURCE_EXHAUSTED: {exc}",
                EXIT_OOM,
                global_step,
            )
        raise


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DeepH Metal JAX/Flax Model Training & Evaluation CLI")
    p.add_argument("--task", type=str, default="T08")
    p.add_argument("--output-dir", type=str, default="runs/train_out")
    p.add_argument("--data-dir", type=str, default="")
    p.add_argument("--split-json", type=str, default="")
    p.add_argument("--manifest-csv", type=str, default="")
    p.add_argument("--train-role", type=str, default="backbone_train")
    p.add_argument("--val-role", type=str, default="router_dev")
    p.add_argument("--allow-locked-test", action="store_true")
    p.add_argument("--max-train-structures", type=int, default=None)
    p.add_argument("--max-val-structures", type=int, default=None)
    p.add_argument("--synthetic-demo", action="store_true")

    p.add_argument("--mode", type=str, default="direct", choices=["direct", "hive"])
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--edge-dim", type=int, default=192)
    p.add_argument("--n-unique-blocks", type=int, default=4)
    p.add_argument("--n-repeats", type=int, default=1)
    p.add_argument("--route-e-config", type=str, default="")
    p.add_argument("--route-e-match-params", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")

    p.add_argument("--sigma-h", type=float, default=2.0)
    p.add_argument("--hive-k-eval", type=str, default="2,4,8")
    p.add_argument("--hive-prefix-grid", type=int, default=8)

    p.add_argument(
        "--loss-type",
        type=str,
        default="pure_H",
        choices=["pure_H", "H_band", "H_nextham_blocks", "H_occ_direct", "H_response", "H_response_band"],
    )
    p.add_argument("--lambda-resp", type=float, default=0.1)
    p.add_argument("--eta-band", type=float, default=0.1)
    p.add_argument("--tau-ev", type=float, default=0.05)
    p.add_argument("--window-ev", type=float, default=0.25)
    p.add_argument("--no-delta-mu", action="store_true")
    p.add_argument("--remove-global-gauge", action="store_true")
    p.add_argument(
        "--k-sampler",
        type=str,
        default="uniform",
        choices=["uniform", "fermi_importance", "residual_weighted", "mixed"],
    )
    p.add_argument("--n-train-k", type=int, default=4)
    p.add_argument("--kmesh", type=int, nargs=3, default=[4, 4, 4])

    p.add_argument(
        "--feedback-mode",
        type=str,
        default="none",
        choices=["none", "geom_residual", "hidden_feedback", "mulliken_occ", "shuffled_occ_control"],
    )
    p.add_argument("--feedback-dim", type=int, default=64)
    p.add_argument("--feedback-rounds", type=int, default=1)
    p.add_argument("--freeze-backbone", action="store_true")

    p.add_argument(
        "--aux-mode",
        type=str,
        default="none",
        choices=["none", "orbital_occ", "density_block", "band_and_density", "nonphys_matched_control"],
    )
    p.add_argument("--aux-dim", type=int, default=128)
    p.add_argument("--aux-weight", type=float, default=0.1)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--benchmark-steps", type=int, default=0)
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--heartbeat-sec", type=float, default=60.0)
    p.add_argument("--checkpoint-min", type=float, default=20.0)
    p.add_argument("--wall-limit-sec", type=float, default=0.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-from", type=str, default="")
    p.add_argument("--init-backbone-from", type=str, default="")
    p.add_argument("--export-preds", action="store_true")
    p.add_argument("--export-use-npz", action="store_true")
    p.add_argument("--inject-nan-step", type=int, default=-1)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    k_eval = tuple(int(x.strip()) for x in args.hive_k_eval.split(",") if x.strip())
    cfg = TrainConfig(
        task=args.task,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        split_json=args.split_json,
        manifest_csv=args.manifest_csv,
        train_role=args.train_role,
        val_role=args.val_role,
        allow_locked_test=bool(args.allow_locked_test),
        max_train_structures=args.max_train_structures,
        max_val_structures=args.max_val_structures,
        synthetic_demo=bool(args.synthetic_demo),
        mode=args.mode,
        hidden_dim=args.hidden_dim,
        edge_dim=args.edge_dim,
        n_unique_blocks=args.n_unique_blocks,
        n_repeats=args.n_repeats,
        route_e_config=args.route_e_config,
        route_e_match_params=bool(args.route_e_match_params),
        grad_checkpoint=bool(args.grad_checkpoint),
        sigma_H=args.sigma_h,
        hive_k_eval=k_eval,
        hive_prefix_grid=args.hive_prefix_grid,
        loss_type=args.loss_type,
        lambda_resp=args.lambda_resp,
        eta_band=args.eta_band,
        tau_eV=args.tau_ev,
        window_eV=args.window_ev,
        include_delta_mu=not bool(args.no_delta_mu),
        remove_global_gauge=bool(args.remove_global_gauge),
        k_sampler=args.k_sampler,
        n_train_k=args.n_train_k,
        kmesh=(int(args.kmesh[0]), int(args.kmesh[1]), int(args.kmesh[2])),
        feedback_mode=args.feedback_mode,
        feedback_dim=args.feedback_dim,
        feedback_rounds=args.feedback_rounds,
        freeze_backbone=bool(args.freeze_backbone),
        aux_mode=args.aux_mode,
        aux_dim=args.aux_dim,
        aux_weight=args.aux_weight,
        seed=args.seed,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        max_steps=args.max_steps,
        benchmark_steps=args.benchmark_steps,
        val_every=args.val_every,
        log_every=args.log_every,
        heartbeat_sec=args.heartbeat_sec,
        checkpoint_min=args.checkpoint_min,
        wall_limit_sec=args.wall_limit_sec,
        resume=bool(args.resume),
        resume_from=args.resume_from,
        init_backbone_from=args.init_backbone_from,
        export_preds=bool(args.export_preds),
        export_use_npz=bool(args.export_use_npz),
        inject_nan_step=args.inject_nan_step,
    )
    rc, _ = run_training(cfg)
    return rc


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
