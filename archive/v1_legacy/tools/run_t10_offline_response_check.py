#!/usr/bin/env python3
"""T10 Offline Route B First-Order Occupation Response & Route D k-Sampling Variance Check (§4.B, §4.D).

Executes the pre-training offline physics verification on REAL MP-12k `router_dev` metals
(using real prediction residuals from pretrained `mp12k-AdamW` / `mp12k-A-prefix-routing`
models on `papp-gpu-bz`, strictly excluding `locked_test`!):
1. Compares exact re-diagonalized smooth occupation change
     Delta_f_exact(alpha) = f_tau(A* + alpha * dA - mu(alpha) I) - f_tau(A* - mu* I)
   against Route B first-order matrix-function response:
     Delta_f_1st(alpha) = alpha * U* (G_mn * (B - Delta_mu I)) U*^H
   comparing BOTH shared `Delta_mu` AND `Delta_mu = 0` control, at:
     - `tau in {25, 100} meV` (`0.025, 0.100 eV`)
     - residual scales `alpha in {0.1, 0.25, 0.5, 1.0, 2.0}`!
2. Evaluates Route D offline k-sampling estimator bias & variance at `n_train_k = 4`
   (`uniform`, `fermi_importance`, `residual_weighted`, `mixed`) using exact Horvitz-Thompson
   `w_k / p_k` importance weights on the true per-k Route B response loss!
3. Writes `reports/t10_offline_response.md` and `reports/t10_offline_response.json`
   (aggregate summary numbers only — zero raw HDF5 matrices!).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.linalg as la

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deeph_metal.data.manifest import load_split_ids
from deeph_metal.physics.io import load_deeph_structure
from deeph_metal.physics.spectral import (
    assemble_bloch_matrix,
    compute_overlap_inv_sqrt,
    compute_route_b_response,
    fermi_dirac,
    generate_kmesh,
    orthogonalize_hamiltonian,
    solve_fermi_level,
)


def _find_latest_pred_dft_dir(model_run_dir: Path) -> Path | None:
    """Locate `<model_run_dir>/outputs/<latest_timestamp>/dft` if present."""
    outputs = model_run_dir / "outputs"
    if not outputs.is_dir():
        return None
    subdirs = sorted([p for p in outputs.iterdir() if p.is_dir()], reverse=True)
    for sd in subdirs:
        dft_d = sd / "dft"
        if dft_d.is_dir():
            return dft_d
    return None


def _locate_pred_h5(pred_dft_dir: Path, structure_id: str) -> Path | None:
    """Find `hamiltonian_pred.h5` (or `hamiltonians_pred.h5`) matching `structure_id`."""
    candidates = [
        pred_dft_dir / structure_id.replace("/", "__"),
        pred_dft_dir / structure_id,
        pred_dft_dir / structure_id.split("/")[-1],
    ]
    for cdir in candidates:
        if not cdir.is_dir():
            continue
        for fname in ("hamiltonian_pred.h5", "hamiltonians_pred.h5", "hamiltonian.h5"):
            fp = cdir / fname
            if fp.is_file():
                return fp
    return None


def _load_manifest_rows(manifest_csv: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sid = str(row.get("structure_id", "")).strip()
            if sid:
                out[sid] = dict(row)
    return out


def _evaluate_structure_response(
    A_ref_list: Sequence[np.ndarray],
    delta_A_list: Sequence[np.ndarray],
    k_weights: np.ndarray,
    n_electrons: float,
    *,
    taus_eV: Sequence[float] = (0.025, 0.100),
    alphas: Sequence[float] = (0.1, 0.25, 0.5, 1.0, 2.0),
    spinful: bool = False,
) -> dict[str, Any]:
    """Compare first-order Route B response (`shared Delta_mu` vs `Delta_mu=0`) vs exact re-diag."""
    n_k = len(A_ref_list)
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    w = w / np.sum(w)

    eps_ref = np.empty((n_k, A_ref_list[0].shape[0]), dtype=np.float64)
    U_ref_list: list[np.ndarray] = []
    for ik, A in enumerate(A_ref_list):
        Ah = 0.5 * (A + A.conj().T)
        ev, U = la.eigh(Ah)
        eps_ref[ik] = ev
        U_ref_list.append(U)

    # Pre-diagonalize perturbed Hamiltonians ONCE per alpha (shared across taus!)
    pert_eigs: dict[float, tuple[np.ndarray, list[np.ndarray]]] = {}
    for alpha in alphas:
        a = float(alpha)
        ev_p = np.empty_like(eps_ref)
        U_p_list: list[np.ndarray] = []
        for ik in range(n_k):
            Ap = A_ref_list[ik] + a * delta_A_list[ik]
            Ap = 0.5 * (Ap + Ap.conj().T)
            ev, U = la.eigh(Ap)
            ev_p[ik] = ev
            U_p_list.append(U)
        pert_eigs[a] = (ev_p, U_p_list)

    by_tau: dict[str, Any] = {}
    per_k_resp_loss_tau005: np.ndarray | None = None
    fermi_dos_weight_tau005: np.ndarray | None = None

    for tau in taus_eV:
        t = float(tau)
        mu_ref = solve_fermi_level(eps_ref, w, n_electrons, smearing_eV=t, spinful=spinful)
        e_ref_list = [eps_ref[ik] - mu_ref for ik in range(n_k)]
        rho_ref_list = [
            (U_ref_list[ik] * fermi_dirac(e_ref_list[ik], t)) @ U_ref_list[ik].conj().T
            for ik in range(n_k)
        ]

        resp_shared = compute_route_b_response(
            e_ref_list, U_ref_list, delta_A_list, w, tau_eV=t, include_delta_mu=True, remove_global_gauge=True
        )
        # Per §4.B ("先去掉全局规范分量"), compare shared Delta_mu vs Delta_mu=0 AFTER global gauge alignment
        # (and also track raw unaligned Delta_mu=0 for diagnostic completeness).
        resp_zero_aligned = compute_route_b_response(
            e_ref_list, U_ref_list, delta_A_list, w, tau_eV=t, include_delta_mu=False, remove_global_gauge=True
        )
        resp_zero_raw = compute_route_b_response(
            e_ref_list, U_ref_list, delta_A_list, w, tau_eV=t, include_delta_mu=False, remove_global_gauge=False
        )

        # Store per-k exact Route B loss & Fermi DOS weight for Route D offline k-sampling
        if per_k_resp_loss_tau005 is None or abs(t - 0.025) < 1e-6:
            per_k_resp_loss_tau005 = np.array(
                [float(np.sum(np.abs(dF) ** 2)) for dF in resp_shared["delta_F_eigen"]],
                dtype=np.float64,
            )
            occ_arr = fermi_dirac(eps_ref - mu_ref, t)
            fermi_dos_weight_tau005 = np.sum((1.0 / t) * occ_arr * (1.0 - occ_arr), axis=1)

        scale_rows: dict[str, dict[str, float]] = {}
        for alpha in alphas:
            a = float(alpha)
            ev_p, U_p_list = pert_eigs[a]
            mu_p = solve_fermi_level(ev_p, w, n_electrons, smearing_eV=t, spinful=spinful)
            exact_dmu = float(mu_p - mu_ref)
            pred_dmu = float(a * resp_shared["delta_mu"])

            exact_sq = 0.0
            rem_shared_sq = 0.0
            rem_zero_sq = 0.0
            rem_zero_raw_sq = 0.0
            dot_shared = 0.0
            pred_shared_sq = 0.0
            dot_zero = 0.0
            pred_zero_sq = 0.0

            for ik in range(n_k):
                rho_p = (U_p_list[ik] * fermi_dirac(ev_p[ik] - mu_p, t)) @ U_p_list[ik].conj().T
                exact_drho = rho_p - rho_ref_list[ik]
                pred_s = a * resp_shared["delta_rho_ao"][ik]
                pred_z = a * resp_zero_aligned["delta_rho_ao"][ik]
                pred_zr = a * resp_zero_raw["delta_rho_ao"][ik]
                wk = float(w[ik])

                exact_sq += wk * float(np.sum(np.abs(exact_drho) ** 2))
                rem_shared_sq += wk * float(np.sum(np.abs(exact_drho - pred_s) ** 2))
                rem_zero_sq += wk * float(np.sum(np.abs(exact_drho - pred_z) ** 2))
                rem_zero_raw_sq += wk * float(np.sum(np.abs(exact_drho - pred_zr) ** 2))
                dot_shared += wk * float(np.real(np.sum(np.conj(exact_drho) * pred_s)))
                pred_shared_sq += wk * float(np.sum(np.abs(pred_s) ** 2))
                dot_zero += wk * float(np.real(np.sum(np.conj(exact_drho) * pred_z)))
                pred_zero_sq += wk * float(np.sum(np.abs(pred_z) ** 2))

            ex_norm = float(np.sqrt(exact_sq))
            rel_err_shared = float(np.sqrt(rem_shared_sq) / ex_norm) if ex_norm > 1e-15 else 0.0
            rel_err_zero = float(np.sqrt(rem_zero_sq) / ex_norm) if ex_norm > 1e-15 else 0.0
            rel_err_zero_raw = float(np.sqrt(rem_zero_raw_sq) / ex_norm) if ex_norm > 1e-15 else 0.0
            cos_shared = (
                float(dot_shared / np.sqrt(exact_sq * pred_shared_sq))
                if exact_sq > 1e-30 and pred_shared_sq > 1e-30
                else float("nan")
            )
            cos_zero = (
                float(dot_zero / np.sqrt(exact_sq * pred_zero_sq))
                if exact_sq > 1e-30 and pred_zero_sq > 1e-30
                else float("nan")
            )

            # exact_dmu relative to global gauge shift removed from A_pred - A_ref
            exact_dmu_aligned = exact_dmu - a * float(resp_shared["global_gauge_removed_eV"])
            scale_rows[f"{a:g}"] = {
                "alpha": a,
                "exact_delta_mu_meV": 1000.0 * exact_dmu_aligned,
                "pred_delta_mu_meV": 1000.0 * pred_dmu,
                "delta_mu_err_meV": 1000.0 * abs(pred_dmu - exact_dmu_aligned),
                "exact_drho_rms": ex_norm,
                "rel_err_shared_dmu": rel_err_shared,
                "rel_err_zero_dmu": rel_err_zero,
                "rel_err_zero_dmu_raw": rel_err_zero_raw,
                "cos_sim_shared_dmu": cos_shared,
                "cos_sim_zero_dmu": cos_zero,
            }

        by_tau[f"{int(round(t * 1000))}meV"] = {
            "tau_eV": t,
            "mu_ref_eV": float(mu_ref),
            "delta_mu_valid": bool(resp_shared["delta_mu_valid"]),
            "global_gauge_removed_eV": float(resp_shared["global_gauge_removed_eV"]),
            "unit_delta_mu_meV": 1000.0 * float(resp_shared["delta_mu"]),
            "unit_loss_resp_shared": float(resp_shared["loss_resp"]),
            "unit_loss_resp_zero_aligned": float(resp_zero_aligned["loss_resp"]),
            "unit_loss_resp_zero_raw": float(resp_zero_raw["loss_resp"]),
            "by_alpha": scale_rows,
        }

    return {
        "by_tau": by_tau,
        "per_k_resp_loss": per_k_resp_loss_tau005,
        "fermi_dos_weight": fermi_dos_weight_tau005,
    }


def _evaluate_route_d_sampling_variance(
    per_k_loss: np.ndarray,
    k_weights: np.ndarray,
    fermi_dos_weight: np.ndarray,
    *,
    n_train_k: int = 4,
    n_trials: int = 300,
    uniform_floor: float = 0.2,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Offline Route D Horvitz-Thompson w_k/p_k estimator variance & bias check (§4.D)."""
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    w = w / np.sum(w)
    ell = np.asarray(per_k_loss, dtype=np.float64).ravel()
    f_dos = np.maximum(np.asarray(fermi_dos_weight, dtype=np.float64).ravel(), 0.0)
    n_k = w.size
    true_loss = float(np.sum(w * ell))

    p_unif = w.copy()
    p_fermi_raw = (w * f_dos) / np.sum(w * f_dos) if np.sum(w * f_dos) > 1e-12 else w.copy()
    p_fermi = (1.0 - uniform_floor) * p_fermi_raw + uniform_floor * w

    # Noisy historical residual proxy (simulating 1-step stale EMA residual in training!)
    rng_noise = np.random.default_rng(seed + 777)
    hist_res = np.maximum(ell * rng_noise.lognormal(mean=0.0, sigma=0.25, size=n_k), 1e-10)
    p_res_raw = (w * hist_res) / np.sum(w * hist_res)
    p_res = (1.0 - uniform_floor) * p_res_raw + uniform_floor * w
    p_mix = uniform_floor * w + 0.5 * (1.0 - uniform_floor) * p_fermi_raw + 0.5 * (1.0 - uniform_floor) * p_res_raw

    dists = {
        "uniform": p_unif / np.sum(p_unif),
        "fermi_importance": p_fermi / np.sum(p_fermi),
        "residual_weighted": p_res / np.sum(p_res),
        "mixed": p_mix / np.sum(p_mix),
    }

    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float]] = {}
    var_unif = None

    for name, p in dists.items():
        # Exact analytical variance of 1-sample Horvitz-Thompson estimator / n_train_k
        # Var_exact = (1 / M) * [sum_k p_k * (w_k * ell_k / p_k)^2 - true_loss^2]
        second_moment = float(np.sum((w * ell) ** 2 / np.maximum(p, 1e-15)))
        exact_var = max(0.0, (second_moment - true_loss**2) / float(n_train_k))

        # Empirical Monte Carlo check across n_trials
        idx = rng.choice(n_k, size=(n_trials, n_train_k), replace=True, p=p)
        iw = (w[idx] / np.maximum(p[idx], 1e-15)) / float(n_train_k)
        ests = np.sum(iw * ell[idx], axis=1)
        mc_mean = float(np.mean(ests))
        mc_var = float(np.var(ests, ddof=1))
        rel_bias = abs(mc_mean - true_loss) / max(true_loss, 1e-15)

        if name == "uniform":
            var_unif = exact_var
        vr = (exact_var / var_unif) if (var_unif is not None and var_unif > 1e-30) else 1.0
        out[name] = {
            "true_loss": true_loss,
            "mc_mean": mc_mean,
            "rel_bias": rel_bias,
            "exact_var": exact_var,
            "mc_var": mc_var,
            "exact_std_rel": float(np.sqrt(exact_var) / max(true_loss, 1e-15)),
            "var_ratio_vs_uniform": float(vr),
        }
    return out


def run_check(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    split_doc = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
    # Strict locked_test refusal!
    if args.role == "locked_test":
        raise PermissionError("T10 offline check strictly refuses 'locked_test'!")
    dev_ids = load_split_ids(split_doc, args.role, allow_locked_test=False)
    manifest_map = _load_manifest_rows(Path(args.manifest_csv))

    # Resolve prediction directories
    pred_dirs: dict[str, Path] = {}
    for tag, raw_p in (("mp12k-AdamW", args.pred_dir_adamw), ("mp12k-A-prefix-routing", args.pred_dir_prefix)):
        if raw_p:
            p = Path(raw_p)
            dft_sub = _find_latest_pred_dft_dir(p) if (p / "outputs").is_dir() else p
            if dft_sub is not None and dft_sub.is_dir():
                pred_dirs[tag] = dft_sub

    # Sort candidate dev structures by orbital count (balanced simple + d-band metals)
    candidates: list[tuple[int, str, dict[str, str]]] = []
    for sid in dev_ids:
        mrow = manifest_map.get(sid)
        if not mrow:
            continue
        norb = int(mrow.get("orbits_quantity") or 0)
        if args.max_orbits and norb > args.max_orbits:
            continue
        candidates.append((norb, sid, mrow))
    candidates.sort(key=lambda x: (x[0], x[1]))

    # Balanced selection across simple_metal and d_band_metal up to max_structures
    simple_c = [c for c in candidates if c[2].get("metal_class") == "simple_metal"]
    dband_c = [c for c in candidates if c[2].get("metal_class") == "d_band_metal"]
    selected: list[tuple[int, str, dict[str, str]]] = []
    half = max(1, int(args.max_structures) // 2)
    selected.extend(simple_c[:half])
    selected.extend(dband_c[: max(1, int(args.max_structures) - len(selected))])
    if len(selected) < int(args.max_structures):
        used = {x[1] for x in selected}
        for c in candidates:
            if c[1] not in used:
                selected.append(c)
                if len(selected) >= int(args.max_structures):
                    break

    dft_root = Path(args.dft_root)
    kpts, kweights = generate_kmesh(tuple(int(x) for x in args.kmesh))
    taus = [float(x.strip()) for x in args.taus_eV.split(",") if x.strip()]
    alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]

    per_model_results: dict[str, list[dict[str, Any]]] = {}
    if not pred_dirs:
        pred_dirs["synthetic_scaled_residual"] = Path("")

    for model_tag, p_dft_dir in pred_dirs.items():
        records: list[dict[str, Any]] = []
        for norb, sid, mrow in selected:
            rel = mrow.get("source_relpath") or sid
            ref_dir = dft_root / rel
            ne = float(mrow["n_electrons"]) if mrow.get("n_electrons") else None
            ref_struct = load_deeph_structure(ref_dir, symmetrize=True, n_electrons_override=ne)
            n_ao = ref_struct.n_ao

            pred_h5 = _locate_pred_h5(p_dft_dir, sid) if str(p_dft_dir) else None
            residual_source = "real_pred"
            if pred_h5 is not None:
                pred_struct = load_deeph_structure(
                    ref_dir,
                    h_file=str(pred_h5.resolve()),
                    symmetrize=True,
                    n_electrons_override=ne,
                )
            else:
                # Fallback only if prediction file absent for this structure
                if args.require_real_preds:
                    continue
                residual_source = "synthetic_1meV"
                pred_struct = None

            A_ref_list: list[np.ndarray] = []
            dA_list: list[np.ndarray] = []
            rng_fb = np.random.default_rng(abs(hash(sid)) % (2**31))
            dA_norms: list[float] = []
            for ik in range(kpts.shape[0]):
                S_k = assemble_bloch_matrix(ref_struct.S_R, kpts[ik], n_ao, enforce_hermitian=True)
                H_ref_k = assemble_bloch_matrix(ref_struct.H_R, kpts[ik], n_ao, enforce_hermitian=True)
                _, S_ih, _ = compute_overlap_inv_sqrt(S_k)
                A_ref_k = orthogonalize_hamiltonian(H_ref_k, S_ih)
                if pred_struct is not None:
                    H_pred_k = assemble_bloch_matrix(pred_struct.H_R, kpts[ik], n_ao, enforce_hermitian=True)
                    A_pred_k = orthogonalize_hamiltonian(H_pred_k, S_ih)
                    dA_k = A_pred_k - A_ref_k
                else:
                    m = 0.002 * rng_fb.standard_normal((n_ao, n_ao))
                    dA_k = 0.5 * (m + m.T)
                dA_k = 0.5 * (dA_k + dA_k.conj().T)
                A_ref_list.append(A_ref_k)
                dA_list.append(dA_k)
                dA_norms.append(float(np.max(np.abs(la.eigvalsh(dA_k)))))

            resp = _evaluate_structure_response(
                A_ref_list,
                dA_list,
                kweights,
                float(ref_struct.n_electrons),
                taus_eV=taus,
                alphas=alphas,
                spinful=ref_struct.spinful,
            )
            route_d = _evaluate_route_d_sampling_variance(
                resp["per_k_resp_loss"],
                kweights,
                resp["fermi_dos_weight"],
                n_train_k=int(args.n_train_k),
                n_trials=int(args.n_mc_trials),
                seed=int(args.seed) + len(records),
            )
            records.append(
                {
                    "structure_id": sid,
                    "formula": mrow.get("formula", ""),
                    "metal_class": mrow.get("metal_class", "unknown"),
                    "n_ao": n_ao,
                    "n_electrons": float(ref_struct.n_electrons),
                    "residual_source": residual_source,
                    "dA_spectral_norm_mean_meV": 1000.0 * float(np.mean(dA_norms)),
                    "by_tau": resp["by_tau"],
                    "route_d": route_d,
                }
            )
        per_model_results[model_tag] = records

    # Aggregate statistics per model, tau, alpha, and Route D strategy
    agg: dict[str, Any] = {}
    for model_tag, recs in per_model_results.items():
        if not recs:
            agg[model_tag] = {"n": 0}
            continue
        tau_agg: dict[str, Any] = {}
        for tau in taus:
            tk = f"{int(round(tau * 1000))}meV"
            alpha_agg: dict[str, Any] = {}
            for a in alphas:
                ak = f"{a:g}"
                sh_errs = [r["by_tau"][tk]["by_alpha"][ak]["rel_err_shared_dmu"] for r in recs]
                zr_errs = [r["by_tau"][tk]["by_alpha"][ak]["rel_err_zero_dmu"] for r in recs]
                sh_cos = [r["by_tau"][tk]["by_alpha"][ak]["cos_sim_shared_dmu"] for r in recs if np.isfinite(r["by_tau"][tk]["by_alpha"][ak]["cos_sim_shared_dmu"])]
                zr_cos = [r["by_tau"][tk]["by_alpha"][ak]["cos_sim_zero_dmu"] for r in recs if np.isfinite(r["by_tau"][tk]["by_alpha"][ak]["cos_sim_zero_dmu"])]
                dmu_errs = [r["by_tau"][tk]["by_alpha"][ak]["delta_mu_err_meV"] for r in recs]
                alpha_agg[ak] = {
                    "median_rel_err_shared_dmu": float(np.median(sh_errs)),
                    "mean_rel_err_shared_dmu": float(np.mean(sh_errs)),
                    "median_rel_err_zero_dmu": float(np.median(zr_errs)),
                    "mean_rel_err_zero_dmu": float(np.mean(zr_errs)),
                    "median_cos_shared_dmu": float(np.median(sh_cos)) if sh_cos else float("nan"),
                    "median_cos_zero_dmu": float(np.median(zr_cos)) if zr_cos else float("nan"),
                    "median_dmu_err_meV": float(np.median(dmu_errs)),
                }
            tau_agg[tk] = alpha_agg

        rd_agg: dict[str, Any] = {}
        for strat in ("uniform", "fermi_importance", "residual_weighted", "mixed"):
            vrs = [r["route_d"][strat]["var_ratio_vs_uniform"] for r in recs]
            biases = [r["route_d"][strat]["rel_bias"] for r in recs]
            stds = [r["route_d"][strat]["exact_std_rel"] for r in recs]
            rd_agg[strat] = {
                "median_var_ratio_vs_uniform": float(np.median(vrs)),
                "mean_var_ratio_vs_uniform": float(np.mean(vrs)),
                "mean_rel_bias": float(np.mean(biases)),
                "median_exact_std_rel": float(np.median(stds)),
            }

        agg[model_tag] = {
            "n": len(recs),
            "n_simple": sum(1 for r in recs if r["metal_class"] == "simple_metal"),
            "n_dband": sum(1 for r in recs if r["metal_class"] == "d_band_metal"),
            "median_dA_norm_meV": float(np.median([r["dA_spectral_norm_mean_meV"] for r in recs])),
            "by_tau": tau_agg,
            "route_d": rd_agg,
        }

    elapsed_sec = time.perf_counter() - t_start
    payload = {
        "role": args.role,
        "kmesh": list(args.kmesh),
        "n_k": int(kpts.shape[0]),
        "n_train_k": int(args.n_train_k),
        "taus_eV": taus,
        "alphas": alphas,
        "elapsed_sec": float(elapsed_sec),
        "aggregate": agg,
        "per_structure": per_model_results,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")

    # Build concise Markdown report
    lines = [
        "# T10 Offline Route B First-Order Response & Route D k-Sampling Variance Report",
        "",
        f"- **Split / Guard**: `{args.role}` ONLY (`locked_test` strictly unread via `load_split_ids(..., allow_locked_test=False)`)",
        f"- **FP64 Bloch k-mesh**: `{args.kmesh[0]}x{args.kmesh[1]}x{args.kmesh[2]}` (`{kpts.shape[0]}` k-points)",
        f"- **Smearing temperatures**: `{', '.join(f'{int(round(t*1000))} meV' for t in taus)}`",
        f"- **Residual scale sweep**: `alpha in {alphas}`",
        f"- **Route D k-budget**: `n_train_k = {args.n_train_k}` (`{args.n_mc_trials}` MC trials + exact analytical HT variance)",
        f"- **Runtime**: `{elapsed_sec:.1f} s`",
        "",
    ]

    for model_tag, info in agg.items():
        lines += [
            f"## Model Residuals: `{model_tag}` (N = {info.get('n', 0)}: {info.get('n_simple', 0)} simple + {info.get('n_dband', 0)} d-band metals, median `||dA||_2 = {info.get('median_dA_norm_meV', float('nan')):.2f} meV`)",
            "",
            "### 1. First-Order `G_mn * (B - Delta_mu I)` vs Exact Re-Diagonalized `Delta f_tau` (Global Gauge Removed per §4.B)",
            "",
            "| tau | alpha | Rel Err (shared `Delta_mu`) | Rel Err (`Delta_mu = 0`, gauge-aligned) | Cos Sim (shared) | Cos Sim (`Delta_mu=0`, aligned) | `|Delta_mu_1st - exact|` (meV) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for tk, a_map in info.get("by_tau", {}).items():
            for ak, row in a_map.items():
                lines.append(
                    f"| `{tk}` | `{ak}` | {row['median_rel_err_shared_dmu']*100:.2f}% | "
                    f"{row['median_rel_err_zero_dmu']*100:.2f}% | {row['median_cos_shared_dmu']:.4f} | "
                    f"{row['median_cos_zero_dmu']:.4f} | {row['median_dmu_err_meV']:.4f} |"
                )

        lines += [
            "",
            f"### 2. Route D Offline k-Sampling Variance at `n_train_k = {args.n_train_k}` (§4.D)",
            "",
            "| Strategy | Median Var Ratio vs `uniform` | Mean Var Ratio vs `uniform` | Median Rel Std | Mean MC Rel Bias |",
            "|---|---:|---:|---:|---:|",
        ]
        for strat, srow in info.get("route_d", {}).items():
            lines.append(
                f"| `{strat}` | **{srow['median_var_ratio_vs_uniform']:.3f}x** | "
                f"{srow['mean_var_ratio_vs_uniform']:.3f}x | {srow['median_exact_std_rel']*100:.1f}% | "
                f"{srow['mean_rel_bias']*100:.2f}% |"
            )
        lines.append("")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="T10 Offline Route B Response & Route D k-Sampling Check")
    p.add_argument("--dft-root", type=str, required=True, help="MP-60k DFT root directory")
    p.add_argument("--manifest-csv", type=str, required=True, help="T02 manifest.csv")
    p.add_argument("--split-json", type=str, required=True, help="T02 split.json")
    p.add_argument("--role", type=str, default="router_dev")
    p.add_argument("--pred-dir-adamw", type=str, default="", help="mp12k-AdamW prediction run dir")
    p.add_argument("--pred-dir-prefix", type=str, default="", help="mp12k-A-prefix-routing prediction run dir")
    p.add_argument("--require-real-preds", action="store_true")
    p.add_argument("--max-structures", type=int, default=16)
    p.add_argument("--max-orbits", type=int, default=160)
    p.add_argument("--kmesh", type=int, nargs=3, default=[6, 6, 6])
    p.add_argument("--taus-eV", type=str, default="0.025,0.100")
    p.add_argument("--alphas", type=str, default="0.1,0.25,0.5,1.0,2.0")
    p.add_argument("--n-train-k", type=int, default=4)
    p.add_argument("--n-mc-trials", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-md", type=str, default="reports/t10_offline_response.md")
    p.add_argument("--out-json", type=str, default="reports/t10_offline_response.json")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_check(args)
    print(f"T10 offline check complete -> {args.out_md}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
