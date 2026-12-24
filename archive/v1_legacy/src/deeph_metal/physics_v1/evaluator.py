"""Offline physics evaluator for paired (ref, pred) DeepH structures and §6.3 `results.csv` output.

Memory-bounded streaming design (§6.1.4 / §6.3):
- Pass 1 streams over k-points one at a time computing eigenvalues only (`O(n_ao^2)` RAM)
  to solve full-BZ Fermi levels mu_ref and mu_pred.
- Pass 2 streams over k-points one at a time computing eigenvectors, projectors P = U_I U_I^H,
  smooth-window operators g(A - mu I), and ||Delta A_k||_2, discarding per-k matrices immediately.
- Failed structures are NEVER silently dropped: they emit a complete row with `failure_reason`.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.linalg as la

from .io import (
    DeepHIOError,
    DeepHStructure,
    HermiticityError,
    load_deeph_structure,
)
from .spectral import (
    IllConditionedOverlapError,
    assemble_bloch_matrix,
    compute_cluster_gaps,
    compute_dos_error,
    compute_kpoint_subspace_metrics,
    compute_near_fermi_energy_metrics,
    compute_overlap_inv_sqrt,
    compute_realspace_h_mae,
    compute_robustness_sweep,
    generate_kmesh,
    infer_electron_count_from_fermi,
    orthogonalize_hamiltonian,
    solve_fermi_level,
    solve_generalized_eigen,
)

# Exact column schema from §6.3 (34 columns in canonical order)
RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    "structure_id",
    "parent_id",
    "split",
    "material",
    "domain",
    "model_hash",
    "seed",
    "action",
    "K",
    "prefix_len",
    "n_orb",
    "kmesh",
    "smearing_eV",
    "cond_S_max",
    "H_MAE_raw_meV",
    "H_MAE_aligned_meV",
    "E_W_meV",
    "E95_meV",
    "rank_delta",
    "projector_error",
    "occupation_mismatch",
    "D_M",
    "D_PP",
    "D_PQ",
    "geometry_ms",
    "model_ms",
    "probe_ms",
    "solver_ms",
    "total_ms",
    "peak_GiB",
    "accept",
    "fallback",
    "dft_core_hours",
    "failure_reason",
)


@dataclass
class EvaluationMetadata:
    """Optional contextual metadata copied directly into the `results.csv` row."""

    structure_id: str = "unknown"
    parent_id: str = ""
    split: str = "dev"
    material: str = "unknown"
    domain: str = "unknown"
    model_hash: str = ""
    seed: int = 0
    action: str = "direct"
    K: int = 1
    prefix_len: int = 0
    D_M: float = float("nan")
    D_PP: float = float("nan")
    D_PQ: float = float("nan")
    geometry_ms: float = 0.0
    model_ms: float = 0.0
    probe_ms: float = 0.0
    dft_core_hours: float = 0.0


@dataclass
class EvaluationConfig:
    """Numerical & physics settings for `evaluate_structures` / `evaluate_pair`."""

    kmesh: tuple[int, int, int] = (6, 6, 6)
    kshift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    smearing_eV: float = 0.05
    window_eV: float = 0.25
    tolerance_meV: float = 10.0
    smooth_width_eV: float = 0.025
    dos_broadening_eV: float = 0.05
    dos_grid_points: int = 201
    robustness_windows_eV: tuple[float, ...] = (0.1, 0.25, 0.5)
    robustness_tolerances_meV: tuple[float, ...] = (5.0, 10.0, 20.0)
    min_eig_tol: float = 1e-10
    cond_warn_tol: float = 1e6
    fail_on_ill_conditioned: bool = False
    hermitian_tol: float | None = 1e-4
    symmetrize: bool = False
    n_electrons_override: float | None = None
    compute_subspace: bool = True
    compute_dos: bool = True


@dataclass
class EvaluationResult:
    """Combined CSV row (exact §6.3 schema) and rich diagnostic dictionary."""

    row: dict[str, Any]
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return str(self.row.get("failure_reason", "")).strip() == ""


def _base_row(meta: EvaluationMetadata, cfg: EvaluationConfig, n_orb: int = 0) -> dict[str, Any]:
    kmesh_str = f"{cfg.kmesh[0]}x{cfg.kmesh[1]}x{cfg.kmesh[2]}"
    return {
        "structure_id": meta.structure_id,
        "parent_id": meta.parent_id or meta.structure_id,
        "split": meta.split,
        "material": meta.material,
        "domain": meta.domain,
        "model_hash": meta.model_hash,
        "seed": int(meta.seed),
        "action": meta.action,
        "K": int(meta.K),
        "prefix_len": int(meta.prefix_len),
        "n_orb": int(n_orb),
        "kmesh": kmesh_str,
        "smearing_eV": float(cfg.smearing_eV),
        "cond_S_max": float("nan"),
        "H_MAE_raw_meV": float("nan"),
        "H_MAE_aligned_meV": float("nan"),
        "E_W_meV": float("nan"),
        "E95_meV": float("nan"),
        "rank_delta": float("nan"),
        "projector_error": float("nan"),
        "occupation_mismatch": float("nan"),
        "D_M": float(meta.D_M),
        "D_PP": float(meta.D_PP),
        "D_PQ": float(meta.D_PQ),
        "geometry_ms": float(meta.geometry_ms),
        "model_ms": float(meta.model_ms),
        "probe_ms": float(meta.probe_ms),
        "solver_ms": 0.0,
        "total_ms": 0.0,
        "peak_GiB": 0.0,
        "accept": False,
        "fallback": True,
        "dft_core_hours": float(meta.dft_core_hours),
        "failure_reason": "",
    }


def _check_s_consistency(ref: DeepHStructure, pred: DeepHStructure) -> float:
    """Max entry difference between ref.S_R and pred.S_R (0.0 if identical)."""
    all_cells = set(ref.S_R.keys()) | set(pred.S_R.keys())
    max_diff = 0.0
    for r in all_cells:
        sr = ref.S_R.get(r)
        sp_m = pred.S_R.get(r)
        if sr is None and sp_m is None:
            continue
        if sr is None:
            diff = sp_m
        elif sp_m is None:
            diff = sr
        else:
            diff = (sr - sp_m).tocsc()
            diff.eliminate_zeros()
        if diff.nnz > 0:
            max_diff = max(max_diff, float(np.max(np.abs(diff.data))))
    return max_diff


def evaluate_structures(
    ref: DeepHStructure,
    pred: DeepHStructure,
    *,
    config: EvaluationConfig | None = None,
    meta: EvaluationMetadata | None = None,
    kpoints: np.ndarray | None = None,
    k_weights: np.ndarray | None = None,
) -> EvaluationResult:
    """Evaluate a paired `(ref, pred)` DeepHStructure using streaming FP64 Bloch diagonalization."""
    cfg = config or EvaluationConfig()
    m = meta or EvaluationMetadata(structure_id=Path(ref.source_dir).name if ref.source_dir else "structure")
    row = _base_row(m, cfg, n_orb=ref.n_ao)
    details: dict[str, Any] = {
        "raw_h_hermitian_residual_ref_eV": ref.raw_h_hermitian_residual_eV,
        "raw_h_hermitian_residual_pred_eV": pred.raw_h_hermitian_residual_eV,
        "raw_s_hermitian_residual_ref": ref.raw_s_hermitian_residual,
        "symmetrized_ref": ref.symmetrized,
        "symmetrized_pred": pred.symmetrized,
        "orbital_order_ref": ref.orbital_order,
        "orbital_order_pred": pred.orbital_order,
        "spinful": ref.spinful,
        "overlap_spin_layout_ref": ref.overlap_spin_layout,
        "fermi_energy_is_zero_sentinel_ref": ref.fermi_energy_is_zero_sentinel,
    }

    t_total_start = time.perf_counter()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    try:
        # 1. Basic structural & convention compatibility checks
        if ref.n_ao != pred.n_ao:
            raise ValueError(f"n_ao_mismatch: ref={ref.n_ao} vs pred={pred.n_ao}")
        if ref.spinful != pred.spinful:
            raise ValueError(f"spinful_mismatch: ref={ref.spinful} vs pred={pred.spinful}")
        if (
            ref.orbital_order != "unknown"
            and pred.orbital_order != "unknown"
            and ref.orbital_order != pred.orbital_order
        ):
            raise ValueError(f"orbital_order_mismatch: ref={ref.orbital_order} vs pred={pred.orbital_order}")

        # Raw Hermiticity checks (never silently ignored if tolerance is set)
        if cfg.hermitian_tol is not None:
            if ref.raw_h_hermitian_residual_eV > cfg.hermitian_tol:
                raise HermiticityError(
                    f"non_hermitian_H_ref: residual={ref.raw_h_hermitian_residual_eV:.3e} eV > {cfg.hermitian_tol:.3e}"
                )
            if pred.raw_h_hermitian_residual_eV > cfg.hermitian_tol:
                raise HermiticityError(
                    f"non_hermitian_H_pred: residual={pred.raw_h_hermitian_residual_eV:.3e} eV > {cfg.hermitian_tol:.3e}"
                )
            if ref.raw_s_hermitian_residual > cfg.hermitian_tol:
                raise HermiticityError(
                    f"non_hermitian_S_ref: residual={ref.raw_s_hermitian_residual:.3e} > {cfg.hermitian_tol:.3e}"
                )

        # Always enforce SAME S(R) for both ref and pred (§3.2)
        s_diff = _check_s_consistency(ref, pred)
        details["s_ref_pred_max_diff"] = s_diff
        S_R = ref.S_R

        # Real-space raw & global-gauge-aligned H-MAE
        hmae = compute_realspace_h_mae(ref.H_R, pred.H_R, S_R)
        row["H_MAE_raw_meV"] = hmae["H_MAE_raw_meV"]
        row["H_MAE_aligned_meV"] = hmae["H_MAE_aligned_meV"]
        details["realspace_h_mae"] = hmae

        # K-mesh
        if kpoints is None or k_weights is None:
            kpts, weights = generate_kmesh(cfg.kmesh, cfg.kshift)
        else:
            kpts = np.asarray(kpoints, dtype=np.float64)
            weights = np.asarray(k_weights, dtype=np.float64).ravel()
            weights = weights / float(np.sum(weights))
            row["kmesh"] = f"custom_{kpts.shape[0]}"
        n_k = kpts.shape[0]
        n_ao = ref.n_ao

        # Pass 1 (streaming): eigenvalues only + overlap conditioning
        t_solver_start = time.perf_counter()
        eps_ref = np.empty((n_k, n_ao), dtype=np.float64)
        eps_pred = np.empty((n_k, n_ao), dtype=np.float64)
        cond_max = 0.0
        lambda_min_global = float("inf")
        ill_cond_k_count = 0

        for ik in range(n_k):
            kpt = kpts[ik]
            S_k = assemble_bloch_matrix(S_R, kpt, n_ao)
            H_ref_k = assemble_bloch_matrix(ref.H_R, kpt, n_ao)
            H_pred_k = assemble_bloch_matrix(pred.H_R, kpt, n_ao)

            ev_r, _, cond_info = solve_generalized_eigen(
                H_ref_k,
                S_k,
                min_eig_tol=cfg.min_eig_tol,
                cond_warn_tol=cfg.cond_warn_tol,
                eigvals_only=True,
            )
            ev_p, _, _ = solve_generalized_eigen(
                H_pred_k,
                S_k,
                min_eig_tol=cfg.min_eig_tol,
                cond_warn_tol=cfg.cond_warn_tol,
                eigvals_only=True,
            )
            eps_ref[ik] = ev_r
            eps_pred[ik] = ev_p
            cond_max = max(cond_max, cond_info.cond)
            lambda_min_global = min(lambda_min_global, cond_info.lambda_min)
            if cond_info.is_ill_conditioned:
                ill_cond_k_count += 1
            del S_k, H_ref_k, H_pred_k

        row["cond_S_max"] = float(cond_max)
        details["lambda_min_S"] = float(lambda_min_global)
        details["ill_conditioned_S"] = bool(ill_cond_k_count > 0)
        details["ill_conditioned_k_fraction"] = float(ill_cond_k_count / max(n_k, 1))

        if cfg.fail_on_ill_conditioned and ill_cond_k_count > 0:
            raise IllConditionedOverlapError(
                f"ill_conditioned_S: cond_S_max={cond_max:.3e} >= {cfg.cond_warn_tol:.3e}"
            )

        # Resolve valence electron count and solve mu_ref, mu_pred separately on full k-mesh
        n_elec = cfg.n_electrons_override if cfg.n_electrons_override is not None else ref.n_electrons
        n_elec_source = "explicit_or_info"
        if n_elec is None:
            if ref.fermi_energy_eV is not None and not ref.fermi_energy_is_zero_sentinel:
                n_elec = infer_electron_count_from_fermi(
                    eps_ref,
                    weights,
                    ref.fermi_energy_eV,
                    smearing_eV=cfg.smearing_eV,
                    spinful=ref.spinful,
                )
                n_elec_source = "inferred_from_ref_fermi"
            else:
                raise ValueError("missing_n_electrons_and_fermi_level")

        mu_ref = solve_fermi_level(
            eps_ref, weights, float(n_elec), smearing_eV=cfg.smearing_eV, spinful=ref.spinful
        )
        mu_pred = solve_fermi_level(
            eps_pred, weights, float(n_elec), smearing_eV=cfg.smearing_eV, spinful=ref.spinful
        )
        e_ref = eps_ref - mu_ref
        e_pred = eps_pred - mu_pred

        details["n_electrons"] = float(n_elec)
        details["n_electrons_source"] = n_elec_source
        details["mu_ref_eV"] = float(mu_ref)
        details["mu_pred_eV"] = float(mu_pred)
        details["mu_diff_meV"] = 1000.0 * float(mu_pred - mu_ref)

        # Near-Fermi energy metrics + robustness sweep + cluster gaps + DOS
        nf = compute_near_fermi_energy_metrics(
            e_ref,
            e_pred,
            weights,
            window_eV=cfg.window_eV,
            tolerance_meV=cfg.tolerance_meV,
        )
        row["E_W_meV"] = nf["E_W_meV"]
        row["E95_meV"] = nf["E95_meV"]
        row["rank_delta"] = nf["rank_delta"]
        row["occupation_mismatch"] = nf["occupation_mismatch"]
        details["near_fermi"] = nf
        details["robustness"] = compute_robustness_sweep(
            e_ref,
            e_pred,
            weights,
            windows_eV=cfg.robustness_windows_eV,
            tolerances_meV=cfg.robustness_tolerances_meV,
        )
        details["cluster_gaps"] = compute_cluster_gaps(e_ref, weights, window_eV=cfg.window_eV)

        if cfg.compute_dos:
            details["dos"] = compute_dos_error(
                e_ref,
                e_pred,
                weights,
                window_eV=cfg.window_eV,
                broadening_eV=cfg.dos_broadening_eV,
                n_grid=cfg.dos_grid_points,
                spinful=ref.spinful,
            )

        # Pass 2 (streaming): eigenvectors, projectors, smooth-window g(A - mu I), and ||Delta A_k||_2
        if cfg.compute_subspace:
            proj_w_sum = 0.0
            proj_val_sum = 0.0
            smooth_w_sum = 0.0
            smooth_val_sum = 0.0
            both_empty_w = 0.0
            unequal_rank_w = 0.0
            sin_theta_max_global = 0.0
            delta_A_norm_max = 0.0
            delta_A_norm_wsum = 0.0

            for ik in range(n_k):
                kpt = kpts[ik]
                wk = float(weights[ik])
                S_k = assemble_bloch_matrix(S_R, kpt, n_ao)
                H_ref_k = assemble_bloch_matrix(ref.H_R, kpt, n_ao)
                H_pred_k = assemble_bloch_matrix(pred.H_R, kpt, n_ao)

                S_half, S_inv_half, _ = compute_overlap_inv_sqrt(
                    S_k, min_eig_tol=cfg.min_eig_tol, cond_warn_tol=cfg.cond_warn_tol
                )
                A_ref_k = orthogonalize_hamiltonian(H_ref_k, S_inv_half)
                A_pred_k = orthogonalize_hamiltonian(H_pred_k, S_inv_half)

                # Spectral norm ||Delta A_k||_2 (and gauge-aligned ||Delta A_k - dmu I||_2)
                dA_k = A_pred_k - A_ref_k
                dA_norm = float(np.max(np.abs(la.eigvalsh(0.5 * (dA_k + dA_k.conj().T)))))
                delta_A_norm_max = max(delta_A_norm_max, dA_norm)
                delta_A_norm_wsum += wk * dA_norm

                ev_r_k, U_ref_k = la.eigh(A_ref_k)
                ev_p_k, U_pred_k = la.eigh(A_pred_k)
                sub = compute_kpoint_subspace_metrics(
                    U_ref_k,
                    ev_r_k - mu_ref,
                    U_pred_k,
                    ev_p_k - mu_pred,
                    window_eV=cfg.window_eV,
                    smooth_width_eV=cfg.smooth_width_eV,
                )
                if sub["both_empty"]:
                    both_empty_w += wk
                else:
                    proj_w_sum += wk
                    proj_val_sum += wk * float(sub["projector_error"])
                    if not sub["equal_rank"]:
                        unequal_rank_w += wk
                    if np.isfinite(sub["sin_theta_max"]):
                        sin_theta_max_global = max(sin_theta_max_global, float(sub["sin_theta_max"]))
                if np.isfinite(sub["smooth_projector_error"]):
                    smooth_w_sum += wk
                    smooth_val_sum += wk * float(sub["smooth_projector_error"])

                del S_k, H_ref_k, H_pred_k, S_half, S_inv_half, A_ref_k, A_pred_k, dA_k, U_ref_k, U_pred_k

            proj_err = float(proj_val_sum / proj_w_sum) if proj_w_sum > 0.0 else float("nan")
            smooth_err = float(smooth_val_sum / smooth_w_sum) if smooth_w_sum > 0.0 else float("nan")
            row["projector_error"] = proj_err
            details["subspace"] = {
                "projector_error": proj_err,
                "smooth_projector_error": smooth_err,
                "both_empty_k_fraction": float(both_empty_w),
                "unequal_rank_k_fraction": float(unequal_rank_w),
                "sin_theta_max": float(sin_theta_max_global) if proj_w_sum > 0.0 else float("nan"),
                "delta_A_norm_max_eV": float(delta_A_norm_max),
                "delta_A_norm_mean_eV": float(delta_A_norm_wsum),
            }

        solver_ms = 1000.0 * (time.perf_counter() - t_solver_start)
        row["solver_ms"] = float(solver_ms)
        row["accept"] = bool(not nf["exceeds_tol"])
        row["fallback"] = bool(nf["exceeds_tol"])
        row["failure_reason"] = ""

    except (DeepHIOError, HermiticityError, IllConditionedOverlapError, ValueError, RuntimeError, FileNotFoundError) as exc:
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
        row["accept"] = False
        row["fallback"] = True
        details["error"] = str(exc)
    finally:
        total_ms = 1000.0 * (time.perf_counter() - t_total_start)
        row["total_ms"] = float(m.geometry_ms + m.model_ms + m.probe_ms + row["solver_ms"]) if row["solver_ms"] > 0 else float(total_ms)
        if tracemalloc.is_tracing():
            _, peak_bytes = tracemalloc.get_traced_memory()
            row["peak_GiB"] = float(peak_bytes / (1024.0**3))
            if not was_tracing:
                tracemalloc.stop()

    return EvaluationResult(row=row, details=details)


def evaluate_pair(
    ref_dir: str | Path,
    pred_dir: str | Path,
    *,
    ref_h_file: str | None = None,
    pred_h_file: str | None = None,
    config: EvaluationConfig | None = None,
    meta: EvaluationMetadata | None = None,
    kpoints: np.ndarray | None = None,
    k_weights: np.ndarray | None = None,
) -> EvaluationResult:
    """Load `(ref_dir, pred_dir)` from disk and run full physics evaluation without dropping failures."""
    cfg = config or EvaluationConfig()
    m = meta or EvaluationMetadata(structure_id=Path(ref_dir).name)
    try:
        ref = load_deeph_structure(
            ref_dir,
            h_file=ref_h_file,
            symmetrize=cfg.symmetrize,
            hermitian_tol=cfg.hermitian_tol,
            n_electrons_override=cfg.n_electrons_override,
        )
        # If pred_dir lacks overlap.h5/overlaps.h5, share ref's overlap file automatically (§3.2)
        ref_s_path = str(Path(ref_dir) / ref.s_filename) if ref.s_filename else None
        pred_path = Path(pred_dir)
        has_pred_s = any(
            (pred_path / fn).is_file() for fn in ("overlap.h5", "overlaps.h5", "overlap.npz", "overlaps.npz")
        )
        pred = load_deeph_structure(
            pred_dir,
            h_file=pred_h_file,
            s_file=None if has_pred_s else ref_s_path,
            symmetrize=cfg.symmetrize,
            hermitian_tol=cfg.hermitian_tol,
            n_electrons_override=cfg.n_electrons_override,
        )
    except Exception as exc:
        row = _base_row(m, cfg, n_orb=0)
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
        row["accept"] = False
        row["fallback"] = True
        return EvaluationResult(row=row, details={"error": str(exc)})

    return evaluate_structures(ref, pred, config=cfg, meta=m, kpoints=kpoints, k_weights=k_weights)


def _format_csv_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (float, np.floating)):
        if np.isnan(val):
            return "NaN"
        if np.isinf(val):
            return "Inf" if val > 0 else "-Inf"
        return f"{float(val):.8g}"
    return str(val)


def write_results_csv(rows: Sequence[Mapping[str, Any]], out_path: str | Path) -> Path:
    """Write rows to `results.csv` using the exact §6.3 column schema."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(RESULTS_CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({col: _format_csv_value(r.get(col, "")) for col in RESULTS_CSV_COLUMNS})
    return p


def append_result_row(row: Mapping[str, Any], out_path: str | Path) -> Path:
    """Append a single row to `results.csv`, writing the §6.3 header if the file does not exist."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not p.is_file()) or p.stat().st_size == 0
    with p.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(RESULTS_CSV_COLUMNS), extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({col: _format_csv_value(row.get(col, "")) for col in RESULTS_CSV_COLUMNS})
    return p


def evaluate_batch(
    pairs: Sequence[Mapping[str, Any]],
    out_csv: str | Path,
    *,
    config: EvaluationConfig | None = None,
    out_details_json: str | Path | None = None,
) -> list[EvaluationResult]:
    """Stream-evaluate a list of `(ref_dir, pred_dir, ...)` specs and write `results.csv`."""
    cfg = config or EvaluationConfig()
    results: list[EvaluationResult] = []
    rows: list[dict[str, Any]] = []
    details_map: dict[str, Any] = {}

    for item in pairs:
        meta = EvaluationMetadata(
            structure_id=str(item.get("structure_id", Path(item["ref_dir"]).name)),
            parent_id=str(item.get("parent_id", item.get("structure_id", ""))),
            split=str(item.get("split", "dev")),
            material=str(item.get("material", "unknown")),
            domain=str(item.get("domain", "unknown")),
            model_hash=str(item.get("model_hash", "")),
            seed=int(item.get("seed", 0)),
            action=str(item.get("action", "direct")),
            K=int(item.get("K", 1)),
            prefix_len=int(item.get("prefix_len", 0)),
            D_M=float(item.get("D_M", float("nan"))),
            D_PP=float(item.get("D_PP", float("nan"))),
            D_PQ=float(item.get("D_PQ", float("nan"))),
            geometry_ms=float(item.get("geometry_ms", 0.0)),
            model_ms=float(item.get("model_ms", 0.0)),
            probe_ms=float(item.get("probe_ms", 0.0)),
            dft_core_hours=float(item.get("dft_core_hours", 0.0)),
        )
        item_cfg = cfg
        if "n_electrons" in item and item["n_electrons"] is not None:
            item_cfg = EvaluationConfig(
                **{**cfg.__dict__, "n_electrons_override": float(item["n_electrons"])}
            )
        res = evaluate_pair(
            item["ref_dir"],
            item["pred_dir"],
            ref_h_file=item.get("ref_h_file"),
            pred_h_file=item.get("pred_h_file"),
            config=item_cfg,
            meta=meta,
        )
        results.append(res)
        rows.append(res.row)
        key = f"{meta.structure_id}__{meta.action}__K{meta.K}__s{meta.seed}"
        details_map[key] = {"row": res.row, "details": res.details}

    write_results_csv(rows, out_csv)
    if out_details_json is not None:
        dp = Path(out_details_json)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text(json.dumps(details_map, indent=2, default=str) + "\n", encoding="utf-8")
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DeepH Metal Offline Physics Evaluator (§3.2, §3.3, §6.3)")
    p.add_argument("--ref-dir", type=str, default=None, help="Reference DeepH structure directory")
    p.add_argument("--pred-dir", type=str, default=None, help="Predicted DeepH structure directory")
    p.add_argument("--ref-h-file", type=str, default=None, help="Override ref Hamiltonian filename")
    p.add_argument("--pred-h-file", type=str, default=None, help="Override pred Hamiltonian filename")
    p.add_argument("--pairs-json", type=str, default=None, help="JSON list of {ref_dir, pred_dir, ...} specs")
    p.add_argument("--out-csv", type=str, required=True, help="Output results.csv path (§6.3 schema)")
    p.add_argument("--out-json", type=str, default=None, help="Optional detailed diagnostics JSON path")
    p.add_argument("--structure-id", type=str, default=None)
    p.add_argument("--material", type=str, default="unknown")
    p.add_argument("--domain", type=str, default="unknown")
    p.add_argument("--split", type=str, default="dev")
    p.add_argument("--action", type=str, default="direct")
    p.add_argument("--K", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kmesh", type=int, nargs=3, default=[6, 6, 6], metavar=("KX", "KY", "KZ"))
    p.add_argument("--smearing", type=float, default=0.05, help="Fermi-Dirac smearing in eV")
    p.add_argument("--window", type=float, default=0.25, help="Near-Fermi energy window W in eV")
    p.add_argument("--tolerance-mev", type=float, default=10.0, help="Primary tolerance delta in meV")
    p.add_argument("--n-electrons", type=float, default=None, help="Override valence electron count")
    p.add_argument("--hermitian-tol", type=float, default=1e-4, help="Raw Hermiticity tolerance (set <0 to disable)")
    p.add_argument("--symmetrize", action="store_true", help="Explicitly symmetrize after recording raw residual")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = EvaluationConfig(
        kmesh=(int(args.kmesh[0]), int(args.kmesh[1]), int(args.kmesh[2])),
        smearing_eV=float(args.smearing),
        window_eV=float(args.window),
        tolerance_meV=float(args.tolerance_mev),
        n_electrons_override=args.n_electrons,
        hermitian_tol=None if args.hermitian_tol < 0 else float(args.hermitian_tol),
        symmetrize=bool(args.symmetrize),
    )

    if args.pairs_json:
        pairs = json.loads(Path(args.pairs_json).read_text(encoding="utf-8"))
        results = evaluate_batch(pairs, args.out_csv, config=cfg, out_details_json=args.out_json)
        n_ok = sum(1 for r in results if r.ok)
        print(f"Evaluated {len(results)} pairs ({n_ok} ok, {len(results) - n_ok} failed) -> {args.out_csv}")
        return 0

    if not args.ref_dir or not args.pred_dir:
        raise SystemExit("Provide either --pairs-json or both --ref-dir and --pred-dir")

    meta = EvaluationMetadata(
        structure_id=args.structure_id or Path(args.ref_dir).name,
        material=args.material,
        domain=args.domain,
        split=args.split,
        action=args.action,
        K=args.K,
        seed=args.seed,
    )
    res = evaluate_pair(
        args.ref_dir,
        args.pred_dir,
        ref_h_file=args.ref_h_file,
        pred_h_file=args.pred_h_file,
        config=cfg,
        meta=meta,
    )
    write_results_csv([res.row], args.out_csv)
    if args.out_json:
        dp = Path(args.out_json)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text(json.dumps({"row": res.row, "details": res.details}, indent=2, default=str) + "\n", encoding="utf-8")
    status = "OK" if res.ok else f"FAILED ({res.row['failure_reason']})"
    print(f"[{status}] {meta.structure_id}: E_W={res.row['E_W_meV']} meV -> {args.out_csv}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
