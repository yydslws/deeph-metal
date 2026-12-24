"""T06 spectral sensitivity analysis, controlled A_k perturbations, counterexamples, and mechanism regression.

Implements §3.3 and §5 T06:
- Real residual scaling `alpha * (H_pred - H_ref)`
- Equal-norm diagonal / intra-cluster (PP) / cross-cluster (PQ) perturbations in orthogonalized A_k basis
- Low-H-MAE / high-E_W counterexample gallery with ill-conditioned S separation
- Standardized multiple OLS regression separating intra-cluster gap, inter-cluster gap,
  kappa(S), ||Delta A||_2, near-Fermi DOS, and atom count.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.stats as stats

from ..physics.evaluator import EvaluationConfig, evaluate_structures
from ..physics.io import DeepHStructure, check_hermiticity
from ..physics.spectral import (
    assemble_bloch_matrix,
    compute_kpoint_subspace_metrics,
    compute_near_fermi_energy_metrics,
    compute_overlap_inv_sqrt,
    generate_kmesh,
    infer_electron_count_from_fermi,
    orthogonalize_hamiltonian,
    solve_fermi_level,
)


def run_residual_scaling_experiment(
    ref: DeepHStructure,
    pred: DeepHStructure,
    *,
    alphas: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    config: EvaluationConfig | None = None,
) -> list[dict[str, Any]]:
    """Scale real residual H_alpha(R) = H_ref(R) + alpha * (H_pred(R) - H_ref(R)) and evaluate metrics."""
    cfg = config or EvaluationConfig()
    all_cells = sorted(set(ref.H_R.keys()) | set(pred.H_R.keys()))
    n_ao = ref.n_ao
    dH_R: dict[tuple[int, int, int], sp.csc_matrix] = {}
    for r in all_cells:
        hr = ref.H_R.get(r, sp.csc_matrix((n_ao, n_ao), dtype=np.complex128))
        hp = pred.H_R.get(r, sp.csc_matrix((n_ao, n_ao), dtype=np.complex128))
        diff = (hp - hr).tocsc()
        diff.eliminate_zeros()
        if diff.nnz > 0:
            dH_R[r] = diff

    records: list[dict[str, Any]] = []
    for alpha in alphas:
        a = float(alpha)
        H_scaled: dict[tuple[int, int, int], sp.csc_matrix] = {}
        for r in all_cells:
            hr = ref.H_R.get(r, sp.csc_matrix((n_ao, n_ao), dtype=np.complex128))
            dh = dH_R.get(r)
            mat = (hr + a * dh).tocsc() if dh is not None else hr.copy()
            mat.eliminate_zeros()
            if mat.nnz > 0 or r == (0, 0, 0):
                H_scaled[r] = mat
        scaled_struct = DeepHStructure(
            **{
                **ref.__dict__,
                "H_R": H_scaled,
                "raw_h_hermiticity": check_hermiticity(H_scaled),
            }
        )
        res = evaluate_structures(ref, scaled_struct, config=cfg)
        sub = res.details.get("subspace", {})
        records.append(
            {
                "alpha": a,
                "ok": res.ok,
                "H_MAE_raw_meV": res.row["H_MAE_raw_meV"],
                "H_MAE_aligned_meV": res.row["H_MAE_aligned_meV"],
                "E_W_meV": res.row["E_W_meV"],
                "E95_meV": res.row["E95_meV"],
                "rank_delta": res.row["rank_delta"],
                "projector_error": res.row["projector_error"],
                "smooth_projector_error": sub.get("smooth_projector_error", float("nan")),
                "occupation_mismatch": res.row["occupation_mismatch"],
                "delta_A_norm_max_eV": sub.get("delta_A_norm_max_eV", float("nan")),
                "failure_reason": res.row["failure_reason"],
            }
        )
    return records


def _make_structured_eigenbasis_perturbation(
    n_orb: int,
    window_idx: np.ndarray,
    mode: str,
    target_frob_norm: float,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Build a Hermitian matrix in reference eigenbasis with exact Frobenius norm `target_frob_norm`.

    Modes:
    - `diagonal`: zero-mean real diagonal entries
    - `intra_cluster`: strictly off-diagonal Hermitian block inside `window_idx x window_idx`
    - `cross_cluster`: strictly off-diagonal Hermitian block coupling `window_idx` to its complement
    """
    mat = np.zeros((n_orb, n_orb), dtype=np.complex128)
    win = np.asarray(window_idx, dtype=np.int64)
    out = np.setdiff1d(np.arange(n_orb, dtype=np.int64), win)

    if mode == "diagonal":
        if n_orb < 2:
            return None
        d = rng.normal(0.0, 1.0, size=n_orb)
        d = d - float(np.mean(d))
        if np.linalg.norm(d) < 1e-12:
            d = np.linspace(-1.0, 1.0, n_orb)
        mat = np.diag(d).astype(np.complex128)
    elif mode == "intra_cluster":
        if win.size < 2:
            return None
        blk = rng.normal(0.0, 1.0, size=(win.size, win.size)) + 1j * rng.normal(0.0, 1.0, size=(win.size, win.size))
        blk = 0.5 * (blk + blk.conj().T)
        np.fill_diagonal(blk, 0.0)
        mat[np.ix_(win, win)] = blk
    elif mode == "cross_cluster":
        if win.size == 0 or out.size == 0:
            return None
        blk = rng.normal(0.0, 1.0, size=(win.size, out.size)) + 1j * rng.normal(0.0, 1.0, size=(win.size, out.size))
        mat[np.ix_(win, out)] = blk
        mat[np.ix_(out, win)] = blk.conj().T
    else:
        raise ValueError(f"Unknown perturbation mode: {mode!r}")

    frob = float(la.norm(mat, ord="fro"))
    if frob < 1e-15:
        return None
    return mat * (float(target_frob_norm) / frob)


def run_equal_norm_perturbation_study(
    ref: DeepHStructure,
    *,
    norm_meV: float = 10.0,
    modes: Sequence[str] = ("diagonal", "intra_cluster", "cross_cluster"),
    config: EvaluationConfig | None = None,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Run controlled equal-Frobenius-norm perturbations in A_k eigenbasis (§5 T06).

    Compares `diagonal`, `intra_cluster` (PP off-diag), and `cross_cluster` (PQ off-diag)
    perturbations of identical norm `norm_meV` at every k-point where the subspace exists.
    """
    cfg = config or EvaluationConfig()
    kpts, weights = generate_kmesh(cfg.kmesh, cfg.kshift)
    n_k = kpts.shape[0]
    n_ao = ref.n_ao

    # Reference eigendecomposition in A_k basis (streaming per k; store only needed eigenpairs if small)
    eps_ref = np.empty((n_k, n_ao), dtype=np.float64)
    A_ref_list: list[np.ndarray] = []
    U_ref_list: list[np.ndarray] = []
    for ik in range(n_k):
        S_k = assemble_bloch_matrix(ref.S_R, kpts[ik], n_ao)
        H_k = assemble_bloch_matrix(ref.H_R, kpts[ik], n_ao)
        _, S_inv_half, _ = compute_overlap_inv_sqrt(
            S_k, min_eig_tol=cfg.min_eig_tol, cond_warn_tol=cfg.cond_warn_tol
        )
        A_k = orthogonalize_hamiltonian(H_k, S_inv_half)
        ev, U = la.eigh(A_k)
        eps_ref[ik] = ev
        A_ref_list.append(A_k)
        U_ref_list.append(U)

    n_elec = cfg.n_electrons_override if cfg.n_electrons_override is not None else ref.n_electrons
    if n_elec is None:
        if ref.fermi_energy_eV is not None and not ref.fermi_energy_is_zero_sentinel:
            n_elec = infer_electron_count_from_fermi(
                eps_ref, weights, ref.fermi_energy_eV, smearing_eV=cfg.smearing_eV, spinful=ref.spinful
            )
        else:
            raise ValueError("Missing n_electrons and valid fermi_energy_eV for perturbation study")

    mu_ref = solve_fermi_level(eps_ref, weights, float(n_elec), smearing_eV=cfg.smearing_eV, spinful=ref.spinful)
    e_ref = eps_ref - mu_ref
    target_norm_eV = float(norm_meV) * 1e-3

    results: dict[str, dict[str, Any]] = {}
    for m_idx, mode in enumerate(modes):
        rng = np.random.default_rng(int(seed) + 1009 * m_idx)
        eps_pert = np.empty((n_k, n_ao), dtype=np.float64)
        U_pert_list: list[np.ndarray] = []
        applied_k = 0

        for ik in range(n_k):
            win_idx = np.flatnonzero(np.abs(e_ref[ik]) <= cfg.window_eV)
            B_pert = _make_structured_eigenbasis_perturbation(n_ao, win_idx, mode, target_norm_eV, rng)
            if B_pert is None:
                eps_pert[ik] = eps_ref[ik]
                U_pert_list.append(U_ref_list[ik])
                continue
            applied_k += 1
            A_p = A_ref_list[ik] + U_ref_list[ik] @ B_pert @ U_ref_list[ik].conj().T
            A_p = 0.5 * (A_p + A_p.conj().T)
            ev_p, U_p = la.eigh(A_p)
            eps_pert[ik] = ev_p
            U_pert_list.append(U_p)

        mu_pert = solve_fermi_level(
            eps_pert, weights, float(n_elec), smearing_eV=cfg.smearing_eV, spinful=ref.spinful
        )
        e_pert = eps_pert - mu_pert
        nf = compute_near_fermi_energy_metrics(
            e_ref, e_pert, weights, window_eV=cfg.window_eV, tolerance_meV=cfg.tolerance_meV
        )

        proj_w = 0.0
        proj_sum = 0.0
        smooth_w = 0.0
        smooth_sum = 0.0
        for ik in range(n_k):
            wk = float(weights[ik])
            sub = compute_kpoint_subspace_metrics(
                U_ref_list[ik],
                e_ref[ik],
                U_pert_list[ik],
                e_pert[ik],
                window_eV=cfg.window_eV,
                smooth_width_eV=cfg.smooth_width_eV,
            )
            if not sub["both_empty"]:
                proj_w += wk
                proj_sum += wk * float(sub["projector_error"])
            if np.isfinite(sub["smooth_projector_error"]):
                smooth_w += wk
                smooth_sum += wk * float(sub["smooth_projector_error"])

        results[mode] = {
            "mode": mode,
            "perturbation_frob_norm_meV": float(norm_meV),
            "applied_k_fraction": float(applied_k / max(n_k, 1)),
            "E_W_meV": nf["E_W_meV"],
            "E95_meV": nf["E95_meV"],
            "rank_delta": nf["rank_delta"],
            "occupation_mismatch": nf["occupation_mismatch"],
            "projector_error": float(proj_sum / proj_w) if proj_w > 0.0 else float("nan"),
            "smooth_projector_error": float(smooth_sum / smooth_w) if smooth_w > 0.0 else float("nan"),
            "mu_shift_meV": 1000.0 * float(mu_pert - mu_ref),
        }

    return results


def extract_counterexamples(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance_meV: float = 10.0,
    low_hmae_meV: float | None = None,
    low_hmae_quantile: float = 0.5,
    cond_ill_threshold: float = 1e6,
) -> dict[str, Any]:
    """Identify low-H-MAE / high-E_W counterexamples and separate ill-conditioned S cases (§3.3, T06)."""
    valid: list[dict[str, Any]] = []
    for r in rows:
        if str(r.get("failure_reason", "")).strip():
            continue
        ew = float(r.get("E_W_meV", float("nan")))
        hmae = float(r.get("H_MAE_aligned_meV", float("nan")))
        if not np.isfinite(hmae):
            hmae = float(r.get("H_MAE_raw_meV", float("nan")))
        cond = float(r.get("cond_S_max", float("nan")))
        if np.isfinite(ew) and np.isfinite(hmae):
            valid.append(
                {
                    "structure_id": str(r.get("structure_id", "")),
                    "parent_id": str(r.get("parent_id", "")),
                    "material": str(r.get("material", "unknown")),
                    "H_MAE_aligned_meV": hmae,
                    "E_W_meV": ew,
                    "cond_S_max": cond,
                    "ill_conditioned_S": bool(np.isfinite(cond) and cond >= cond_ill_threshold),
                    "amplification_ratio": float(ew / max(hmae, 1e-6)),
                }
            )

    if not valid:
        return {
            "n_valid": 0,
            "low_hmae_threshold_meV": float("nan"),
            "counterexamples": [],
            "well_conditioned_counterexamples": [],
            "ill_conditioned_counterexamples": [],
            "spearman_hmae_ew": float("nan"),
        }

    hmae_arr = np.array([v["H_MAE_aligned_meV"] for v in valid], dtype=np.float64)
    ew_arr = np.array([v["E_W_meV"] for v in valid], dtype=np.float64)
    thresh = float(low_hmae_meV) if low_hmae_meV is not None else float(np.quantile(hmae_arr, low_hmae_quantile))

    ce = [v for v in valid if v["H_MAE_aligned_meV"] <= thresh and v["E_W_meV"] > tolerance_meV]
    ce.sort(key=lambda x: x["amplification_ratio"], reverse=True)
    ce_well = [v for v in ce if not v["ill_conditioned_S"]]
    ce_ill = [v for v in ce if v["ill_conditioned_S"]]

    rho = float(stats.spearmanr(hmae_arr, ew_arr).statistic) if len(valid) >= 3 else float("nan")
    return {
        "n_valid": len(valid),
        "tolerance_meV": float(tolerance_meV),
        "low_hmae_threshold_meV": thresh,
        "n_counterexamples": len(ce),
        "n_well_conditioned_counterexamples": len(ce_well),
        "n_ill_conditioned_counterexamples": len(ce_ill),
        "counterexamples": ce,
        "well_conditioned_counterexamples": ce_well,
        "ill_conditioned_counterexamples": ce_ill,
        "spearman_hmae_ew": rho,
    }


DEFAULT_MECHANISM_FEATURES: tuple[str, ...] = (
    "intra_gap_min_meV",
    "inter_gap_min_meV",
    "log10_cond_S_max",
    "delta_A_norm_eV",
    "dos_at_ef",
    "n_atoms",
)


def fit_mechanism_regression(
    records: Sequence[Mapping[str, Any]],
    *,
    target: str = "E_W_meV",
    features: Sequence[str] = DEFAULT_MECHANISM_FEATURES,
) -> dict[str, Any]:
    """Fit standardized multiple OLS regression separating physical error mechanisms (§3.3).

    Separately estimates standardized effect sizes, p-values, and partial R^2 for
    intra-cluster gap, inter-cluster gap, log10(cond_S_max), error norm, DOS(E_F), and atom count.
    """
    # Derive log10_cond_S_max automatically if cond_S_max is provided
    usable_rows: list[dict[str, float]] = []
    for rec in records:
        y_val = float(rec.get(target, float("nan")))
        if not np.isfinite(y_val):
            continue
        parsed: dict[str, float] = {target: y_val}
        ok = True
        for col in features:
            if col == "log10_cond_S_max" and col not in rec and "cond_S_max" in rec:
                c = float(rec.get("cond_S_max", float("nan")))
                val = float(np.log10(max(c, 1e-15))) if np.isfinite(c) and c > 0 else float("nan")
            else:
                val = float(rec.get(col, float("nan")))
            if not np.isfinite(val):
                ok = False
                break
            parsed[col] = val
        if ok:
            usable_rows.append(parsed)

    n = len(usable_rows)
    if n < 3:
        return {
            "target": target,
            "n_samples": n,
            "status": "insufficient_samples",
            "features": {},
            "r2": float("nan"),
            "adj_r2": float("nan"),
        }

    y = np.array([r[target] for r in usable_rows], dtype=np.float64)
    y_std = float(np.std(y))
    if y_std < 1e-15:
        return {
            "target": target,
            "n_samples": n,
            "status": "constant_target",
            "features": {},
            "r2": 0.0,
            "adj_r2": 0.0,
        }
    y_z = (y - float(np.mean(y))) / y_std

    active_feats: list[str] = []
    X_cols: list[np.ndarray] = []
    for col in features:
        arr = np.array([r[col] for r in usable_rows], dtype=np.float64)
        s = float(np.std(arr))
        if s > 1e-15:
            active_feats.append(col)
            X_cols.append((arr - float(np.mean(arr))) / s)

    p = len(active_feats)
    if p == 0 or n <= p + 1:
        return {
            "target": target,
            "n_samples": n,
            "status": "insufficient_dof",
            "active_features": active_feats,
            "features": {},
            "r2": float("nan"),
            "adj_r2": float("nan"),
        }

    X = np.column_stack([np.ones(n, dtype=np.float64)] + X_cols)
    beta, _, _, _ = la.lstsq(X, y_z)
    y_hat = X @ beta
    resid = y_z - y_hat
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum(y_z**2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    dof = n - p - 1
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / dof
    sigma2 = ss_res / dof

    xtx_inv = la.pinv(X.T @ X)
    se = np.sqrt(np.maximum(sigma2 * np.diag(xtx_inv), 1e-30))

    feat_summary: dict[str, dict[str, float]] = {}
    for j, col in enumerate(active_feats, start=1):
        coef = float(beta[j])
        t_stat = float(coef / se[j])
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=dof))
        # Partial R^2 via dropping feature j
        X_drop = np.delete(X, j, axis=1)
        b_drop, _, _, _ = la.lstsq(X_drop, y_z)
        ss_res_drop = float(np.sum((y_z - X_drop @ b_drop) ** 2))
        partial_r2 = float((ss_res_drop - ss_res) / ss_res_drop) if ss_res_drop > 1e-15 else 0.0
        sp_r = float(stats.spearmanr(X_cols[j - 1], y).statistic)
        feat_summary[col] = {
            "std_beta": coef,
            "std_err": float(se[j]),
            "t_stat": t_stat,
            "p_value": p_val,
            "partial_r2": max(0.0, partial_r2),
            "spearman_r": sp_r,
        }

    return {
        "target": target,
        "n_samples": n,
        "status": "ok",
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "features": feat_summary,
    }
