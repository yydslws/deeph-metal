#!/usr/bin/env python3
"""T09 HIVE-Style Iterative Replay, Oracle Allocation Upper Bound, and D_PP/D_PQ Routing (§2.1, §4.A, §5 T09).

Loads trained `T08_hive_loop` (and optional `T08_direct_base`) checkpoints, runs timed JAX
inference on `router_dev` + `calibration` (and optional P2 `mp60k_opend_dev`, strictly refusing
`locked_test`), evaluates every action with FP64 `deeph_metal.physics.evaluator`:
  - Direct baseline (`action="direct", K=1, prefix_len=0`)
  - Independent HIVE K in {1, 2, 4, 8, 16} (`action=f"hive_K{K}", prefix_len=0`)
    recording `model_ms`, `D_M`, `D_PP`, `D_PQ`, `probe_ms`, and `q0`-cache speedup
  - Fixed-grid K=8 prefix means j in {1, 2, 4, 8} (`action=f"hive_K8_prefix{j}", prefix_len=j`),
    strictly separated from independent K per §2.1!

Runs:
  - `t07_replay`: 4-cell tables (`K=2 -> K=8` sequential `2+8` cost AND `K=8_prefix2 -> prefix8`
    incremental cost), exact 0-1 knapsack oracle upper bound, fixed-mixture envelope, §4.A gate
  - `t11_routing`: sequential feature ablation (`geometry -> D_M -> cond_S -> coarse_spectral -> D_PP/D_PQ`)
    and within-stratum comparison testing whether `D_PP`/`D_PQ` improves over `D_M`!

Outputs:
  - `reports/t09_results.csv` (exact 34-column §6.3 schema)
  - `reports/t09_hive_replay.json`
  - `reports/t09_hive_replay.md`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np
import scipy.linalg as la
import scipy.stats as stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deeph_metal.data.manifest import load_split_ids
from deeph_metal.experiments.t07_replay import (
    PairedActionRecord,
    compute_four_cell_table,
    evaluate_route_a_gate,
)
from deeph_metal.experiments.t11_routing import (
    compute_auroc,
    run_feature_ablation,
)
from deeph_metal.physics.evaluator import (
    EvaluationConfig,
    EvaluationMetadata,
    evaluate_pair,
    write_results_csv,
)
from deeph_metal.physics.io import write_deeph_v1_csr
from deeph_metal.physics.spectral import (
    assemble_bloch_matrix,
    compute_overlap_inv_sqrt,
    compute_projected_step_divergence,
    generate_kmesh,
    orthogonalize_hamiltonian,
    solve_fermi_level,
)


def _read_ckpt_meta(ckpt_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(ckpt_path, mode="r") as zf:
        return json.loads(zf.read("meta.json").decode("utf-8"))


def _compute_probe_features_and_projected_divergence(
    q_steps_np: Sequence[np.ndarray],
    H_pred_np: np.ndarray,
    sample: Any,
    *,
    sigma_H: float,
    probe_kmesh: tuple[int, int, int] = (2, 2, 2),
    window_eV: float = 0.25,
    smearing_eV: float = 0.05,
) -> dict[str, float]:
    """Compute §4.A probe features (`D_PP`, `D_PQ`, coarse DOS/min-gap/rank) and honest `probe_ms`.

    Uses ONLY the predicted H (never true window or true mu!) + true geometry S + known n_electrons.
    """
    from deeph_metal.models.graph_data import unpad_edge_blocks_to_H_R

    t0 = time.perf_counter()
    kpts, weights = generate_kmesh(probe_kmesh)
    n_k = kpts.shape[0]
    n_ao = int(sample.n_ao)

    S_R = unpad_edge_blocks_to_H_R(sample.S_blocks, sample)
    H_bar_R = unpad_edge_blocks_to_H_R(H_pred_np, sample)
    H_step_Rs = [unpad_edge_blocks_to_H_R(float(sigma_H) * q, sample) for q in q_steps_np]

    S_inv_half_list: list[np.ndarray] = []
    A_bar_list: list[np.ndarray] = []
    eps_bar = np.empty((n_k, n_ao), dtype=np.float64)
    U_bar_list: list[np.ndarray] = []

    for ik in range(n_k):
        S_k = assemble_bloch_matrix(S_R, kpts[ik], n_ao, enforce_hermitian=True)
        H_k = assemble_bloch_matrix(H_bar_R, kpts[ik], n_ao, enforce_hermitian=True)
        _, S_inv_half, _ = compute_overlap_inv_sqrt(S_k)
        A_k = orthogonalize_hamiltonian(H_k, S_inv_half)
        ev, U = la.eigh(A_k)
        S_inv_half_list.append(S_inv_half)
        A_bar_list.append(A_k)
        eps_bar[ik] = ev
        U_bar_list.append(U)

    mu_hat = solve_fermi_level(
        eps_bar, weights, sample.n_electrons, smearing_eV=smearing_eV, spinful=sample.spinful
    )
    e_hat = eps_bar - mu_hat

    # Coarse deployable spectral indicators (strictly from predicted H!)
    g_s = 1.0 if sample.spinful else 2.0
    eta = float(smearing_eV)
    coarse_dos_ef = float(
        g_s / (np.sqrt(2.0 * np.pi) * eta) * np.sum(weights[:, None] * np.exp(-0.5 * (e_hat / eta) ** 2))
    )
    win_ranks = [int(np.sum(np.abs(e_hat[ik]) <= window_eV)) for ik in range(n_k)]
    coarse_win_rank = float(np.sum(weights * np.asarray(win_ranks, dtype=np.float64)))
    gaps: list[float] = []
    for ik in range(n_k):
        idx_w = np.flatnonzero(np.abs(e_hat[ik]) <= window_eV)
        if idx_w.size >= 2:
            gaps.append(float(np.min(np.diff(e_hat[ik, idx_w]))))
    coarse_min_gap_meV = 1000.0 * float(np.min(gaps)) if gaps else float("nan")

    # Projected step divergence D_PP, D_PQ on probe k-points
    dpp_vals: list[float] = []
    dpq_vals: list[float] = []
    if len(H_step_Rs) >= 2:
        for ik in range(n_k):
            idx_w = np.flatnonzero(np.abs(e_hat[ik]) <= window_eV)
            if idx_w.size == 0:
                continue
            U_win = U_bar_list[ik][:, idx_w]
            S_ih = S_inv_half_list[ik]
            A_bar_k = A_bar_list[ik]
            delta_As: list[np.ndarray] = []
            for H_j_R in H_step_Rs:
                H_j_k = assemble_bloch_matrix(H_j_R, kpts[ik], n_ao, enforce_hermitian=True)
                A_j_k = orthogonalize_hamiltonian(H_j_k, S_ih)
                dA = A_j_k - A_bar_k
                # Remove common scalar gauge direction per §4.A
                c_gauge = float(np.real(np.trace(dA)) / max(n_ao, 1))
                delta_As.append(dA - c_gauge * np.eye(n_ao, dtype=np.complex128))
            proj = compute_projected_step_divergence(delta_As, U_win)
            if np.isfinite(proj["D_PP"]):
                dpp_vals.append(float(proj["D_PP"]))
            if np.isfinite(proj["D_PQ"]):
                dpq_vals.append(float(proj["D_PQ"]))

    probe_ms = 1000.0 * (time.perf_counter() - t0)
    return {
        "D_PP": float(np.sqrt(np.mean(np.square(dpp_vals)))) if dpp_vals else float("nan"),
        "D_PQ": float(np.sqrt(np.mean(np.square(dpq_vals)))) if dpq_vals else float("nan"),
        "coarse_dos_ef": coarse_dos_ef,
        "coarse_min_gap_meV": coarse_min_gap_meV,
        "coarse_window_rank": coarse_win_rank,
        "probe_ms": float(probe_ms),
    }


def _load_manifest_meta(manifest_csv: Path | None) -> dict[str, dict[str, str]]:
    if manifest_csv is None or not manifest_csv.is_file():
        return {}
    out: dict[str, dict[str, str]] = {}
    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sid = str(row.get("structure_id", "")).strip()
            if sid:
                out[sid] = dict(row)
    return out


def _stratified_signal_comparison(
    feature_records: Sequence[Mapping[str, Any]],
    *,
    tolerance_meV: float = 10.0,
) -> dict[str, Any]:
    """Compare D_M vs D_PP/D_PQ within the same difficulty stratum (`metal_class` / domain)."""
    by_stratum: dict[str, list[Mapping[str, Any]]] = {}
    for rec in feature_records:
        key = str(rec.get("stratum", "all"))
        by_stratum.setdefault(key, []).append(rec)
    by_stratum["ALL"] = list(feature_records)

    out: dict[str, Any] = {}
    for strat, recs in sorted(by_stratum.items()):
        if len(recs) < 3:
            out[strat] = {"n": len(recs), "status": "too_few_samples"}
            continue
        ea = np.array([float(r["E_a"]) for r in recs], dtype=np.float64)
        y_bad = (ea > float(tolerance_meV)).astype(np.int64)
        metrics: dict[str, Any] = {"n": len(recs), "fail_rate": float(np.mean(y_bad))}
        for sig in ("D_M", "D_PP", "D_PQ", "cond_S_max"):
            vals = np.array([float(r.get(sig, float("nan"))) for r in recs], dtype=np.float64)
            ok = np.isfinite(vals) & np.isfinite(ea)
            if int(np.sum(ok)) < 3:
                metrics[sig] = {"spearman": float("nan"), "auroc": float("nan")}
                continue
            rho = float(stats.spearmanr(vals[ok], ea[ok]).statistic)
            auc = compute_auroc(y_bad[ok], vals[ok])
            metrics[sig] = {"spearman": rho, "auroc": auc}
        out[strat] = metrics
    return out


def run_t09_replay(args: argparse.Namespace) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    from deeph_metal.models.graph_data import (
        build_graph_sample,
        export_predicted_hamiltonian_h5,
        load_dataset_from_split,
        pad_graph_to_bucket,
    )
    from deeph_metal.models.hamiltonian_net import (
        HamiltonianNet,
        HamiltonianNetConfig,
        hive_euler_inference,
        hive_fixed_grid_prefix_inference,
        strip_aux_params,
    )
    from deeph_metal.models.train import (
        load_backbone_params_into_template,
        make_synthetic_metal_structure,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_work_dir = out_dir / "exported_preds"
    pred_work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load model configs & checkpoints
    hive_ckpt = Path(args.hive_ckpt)
    if not hive_ckpt.is_file():
        raise FileNotFoundError(f"HIVE checkpoint not found: {hive_ckpt}")
    hive_meta = _read_ckpt_meta(hive_ckpt)
    hive_cfg = HamiltonianNetConfig.from_dict(hive_meta["model_config"])
    if hive_cfg.mode != "hive":
        raise ValueError(f"--hive-ckpt model_config.mode={hive_cfg.mode!r}, expected 'hive'")

    direct_cfg: HamiltonianNetConfig | None = None
    direct_ckpt: Path | None = None
    if args.direct_ckpt:
        direct_ckpt = Path(args.direct_ckpt)
        if not direct_ckpt.is_file():
            raise FileNotFoundError(f"Direct checkpoint not found: {direct_ckpt}")
        direct_meta = _read_ckpt_meta(direct_ckpt)
        direct_cfg = HamiltonianNetConfig.from_dict(direct_meta["model_config"])

    # 2. Load evaluation splits (STRICTLY refusing locked_test!)
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    for role in roles:
        if role == "locked_test":
            raise PermissionError("T09 replay strictly forbids reading 'locked_test'!")

    manifest_map = _load_manifest_meta(Path(args.manifest_csv) if args.manifest_csv else None)
    eval_items: list[tuple[Any, Path, str, str, str, str]] = []  # (sample, ref_dir, role, domain, stratum, parent_id)

    if args.synthetic_demo:
        ref_root = out_dir / "synthetic_refs"
        for i in range(6):
            st = make_synthetic_metal_structure(seed=500 + i)
            sid = f"synth_dev_{i}"
            rdir = ref_root / sid
            eom = {sp: list(ls) for sp, ls in zip(st.species_per_atom, st.ls_per_atom)}
            write_deeph_v1_csr(
                rdir,
                lattice=st.lattice,
                site_positions=st.site_positions,
                species_per_atom=st.species_per_atom,
                elements_orbital_map=eom,
                H_R=st.H_R,
                S_R=st.S_R,
                n_electrons=st.n_electrons,
            )
            samp = build_graph_sample(st, structure_id=sid, max_orb_override=hive_cfg.max_orb)
            samp = pad_graph_to_bucket(samp, orb_bucket=hive_cfg.max_orb)
            eval_items.append((samp, rdir, "router_dev" if i < 4 else "calibration", "synthetic", "d_band_metal", sid))
    else:
        if not args.data_dir or not args.split_json:
            raise ValueError("Provide --data-dir and --split-json (or --synthetic-demo)")
        data_root = Path(args.data_dir)
        for role in roles:
            samps, _ = load_dataset_from_split(
                data_root,
                args.split_json,
                role,
                manifest_csv=args.manifest_csv or None,
                allow_locked_test=False,
                max_structures=args.max_structures,
                compute_spectral_cache=False,
                pad_to_buckets=True,
                orb_bucket_override=hive_cfg.max_orb,
            )
            for s in samps:
                mrow = manifest_map.get(s.structure_id, {})
                rel = mrow.get("source_relpath") or s.structure_id
                mcls = mrow.get("metal_class", "unknown")
                pid = str(mrow.get("parent_id") or s.structure_id.split("/")[-1])
                eval_items.append((s, data_root / rel, role, args.domain_name, mcls, pid))

        if args.p2_data_dir and args.p2_split_json:
            p2_root = Path(args.p2_data_dir)
            p2_map = _load_manifest_meta(Path(args.p2_manifest_csv) if args.p2_manifest_csv else None)
            for role in roles:
                try:
                    samps_p2, _ = load_dataset_from_split(
                        p2_root,
                        args.p2_split_json,
                        role,
                        manifest_csv=args.p2_manifest_csv or None,
                        allow_locked_test=False,
                        max_structures=args.max_structures,
                        compute_spectral_cache=False,
                        pad_to_buckets=True,
                        orb_bucket_override=hive_cfg.max_orb,
                    )
                except KeyError:
                    continue
                for s in samps_p2:
                    mrow = p2_map.get(s.structure_id, {})
                    rel = mrow.get("source_relpath") or s.structure_id
                    pid = str(mrow.get("parent_id") or s.structure_id.split("/")[-1])
                    eval_items.append((s, p2_root / rel, role, "mp60k_opend_dev", mrow.get("metal_class", "d_band_metal"), pid))

    if not eval_items:
        raise ValueError("No evaluation structures loaded for T09 replay!")

    # 3. Restore HIVE (and optional Direct) params cleanly (optimizer-agnostic!)
    g0_jax = eval_items[0][0].to_jax_dict()
    hive_model = HamiltonianNet(hive_cfg)
    hive_tmpl = hive_model.init(
        jax.random.PRNGKey(0),
        g0_jax,
        X_t=jnp.zeros_like(g0_jax["H_target"]),
        t=jnp.asarray(0.0, dtype=jnp.float32),
        return_aux=(hive_cfg.aux_mode != "none"),
    )
    hive_loaded_params, _ = load_backbone_params_into_template(hive_ckpt, hive_tmpl)
    hive_params = strip_aux_params(hive_loaded_params) if hive_cfg.aux_mode != "none" else hive_loaded_params

    direct_model = None
    direct_params = None
    if direct_cfg is not None and direct_ckpt is not None:
        direct_model = HamiltonianNet(direct_cfg)
        direct_tmpl = direct_model.init(
            jax.random.PRNGKey(0), g0_jax, return_aux=(direct_cfg.aux_mode != "none")
        )
        direct_loaded_params, _ = load_backbone_params_into_template(direct_ckpt, direct_tmpl)
        direct_params = (
            strip_aux_params(direct_loaded_params) if direct_cfg.aux_mode != "none" else direct_loaded_params
        )

    k_list = [int(x.strip()) for x in args.hive_k.split(",") if x.strip()]
    prefix_grid = int(args.prefix_grid)
    prefix_lens = [int(x.strip()) for x in args.prefix_lens.split(",") if x.strip()]
    eval_cfg = EvaluationConfig(
        kmesh=tuple(int(x) for x in args.kmesh),
        smearing_eV=float(args.smearing_eV),
        window_eV=float(args.window_eV),
        tolerance_meV=float(args.tolerance_meV),
        symmetrize=True,
    )
    probe_kmesh = tuple(int(x) for x in args.probe_kmesh)

    # Warm up JIT on first sample so timing reflects steady-state inference
    @jax.jit
    def _jit_hive_field(p, g, X, t_val):
        return hive_model.apply(p, g, X_t=X, t=t_val, return_aux=False)

    if direct_model is not None:
        @jax.jit
        def _jit_direct(p, g):
            return direct_model.apply(p, g, return_aux=False)
        jax.block_until_ready(_jit_direct(direct_params, g0_jax))
    jax.block_until_ready(
        _jit_hive_field(hive_params, g0_jax, jnp.zeros_like(g0_jax["H_target"]), jnp.asarray(0.0, dtype=jnp.float32))
    )

    # 4. Run timed inference + FP64 spectral evaluation per structure & action
    all_rows: list[dict[str, Any]] = []
    q0_speedups: list[float] = []
    k2_feature_rows: dict[str, dict[str, Any]] = {}
    k8_error_by_sid: dict[str, float] = {}
    k8_cost_by_sid: dict[str, float] = {}
    k8_cached_delta_by_sid: dict[str, float] = {}
    pref2_rows: dict[str, dict[str, Any]] = {}
    pref8_rows: dict[str, dict[str, Any]] = {}
    seen_shapes: set[tuple[int, int]] = {
        (int(g0_jax["atom_z"].shape[0]), int(g0_jax["src_idx"].shape[0]))
    }

    for samp, ref_dir, role, domain, stratum, parent_id in eval_items:
        t_geom0 = time.perf_counter()
        g_jax = samp.to_jax_dict()
        jax.block_until_ready(g_jax["edge_geom_feats"])
        geom_ms = 1000.0 * (time.perf_counter() - t_geom0)
        safe_sid = samp.structure_id.replace("/", "__")

        # Per-bucket untimed warmup so XLA compile latency NEVER pollutes steady-state model_ms!
        shape_sig = (int(g_jax["atom_z"].shape[0]), int(g_jax["src_idx"].shape[0]))
        if shape_sig not in seen_shapes:
            if direct_model is not None and direct_params is not None:
                jax.block_until_ready(_jit_direct(direct_params, g_jax))
            jax.block_until_ready(
                _jit_hive_field(
                    hive_params, g_jax, jnp.zeros_like(g_jax["H_target"]), jnp.asarray(0.0, dtype=jnp.float32)
                )
            )
            seen_shapes.add(shape_sig)

        def _eval_and_record(
            H_pred_np: np.ndarray,
            *,
            action: str,
            K: int,
            prefix_len: int,
            model_ms: float,
            D_M: float,
            probe_info: Mapping[str, float] | None = None,
        ) -> dict[str, Any]:
            pdir = pred_work_dir / action / safe_sid
            export_predicted_hamiltonian_h5(
                H_pred_np, samp, pdir, h_filename="hamiltonians_pred.h5", include_overlap=True
            )
            pinfo = probe_info or {}
            meta = EvaluationMetadata(
                structure_id=samp.structure_id,
                parent_id=parent_id,
                split=role,
                material="-".join(sorted(set(samp.species_per_atom))),
                domain=domain,
                model_hash=hive_ckpt.parent.name,
                seed=int(args.seed),
                action=action,
                K=K,
                prefix_len=prefix_len,
                D_M=float(D_M),
                D_PP=float(pinfo.get("D_PP", float("nan"))),
                D_PQ=float(pinfo.get("D_PQ", float("nan"))),
                geometry_ms=float(geom_ms),
                model_ms=float(model_ms),
                probe_ms=float(pinfo.get("probe_ms", 0.0)),
            )
            ev = evaluate_pair(
                ref_dir,
                pdir,
                pred_h_file="hamiltonians_pred.h5",
                config=EvaluationConfig(**{**eval_cfg.__dict__, "n_electrons_override": samp.n_electrons}),
                meta=meta,
            )
            all_rows.append(ev.row)
            return ev.row

        # (a) Direct baseline
        if direct_model is not None and direct_params is not None:
            t0 = time.perf_counter()
            H_dir = _jit_direct(direct_params, g_jax)
            jax.block_until_ready(H_dir)
            dir_ms = 1000.0 * (time.perf_counter() - t0)
            _eval_and_record(
                np.asarray(jax.device_get(H_dir)),
                action="direct",
                K=1,
                prefix_len=0,
                model_ms=dir_ms,
                D_M=float("nan"),
            )

        # (b) Independent HIVE K in k_list (separately tracked from fixed-grid prefixes!)
        q0_cached = None
        for K in k_list:
            t0 = time.perf_counter()
            res_k = hive_euler_inference(
                lambda p, g, X_t=None, t=None, return_aux=False: _jit_hive_field(p, g, X_t, t),
                hive_params,
                g_jax,
                K=K,
                sigma_H=hive_cfg.sigma_H,
                q0_cached=None,
            )
            jax.block_until_ready(res_k["H_pred"])
            k_ms = 1000.0 * (time.perf_counter() - t0)
            if K == 2:
                q0_cached = res_k["q0"]

            H_pred_np = np.asarray(jax.device_get(res_k["H_pred"]))
            q_steps_np = [np.asarray(jax.device_get(q)) for q in res_k["q_steps"]]
            probe_info = None
            if K in (2, 4, 8):
                probe_info = _compute_probe_features_and_projected_divergence(
                    q_steps_np,
                    H_pred_np,
                    samp,
                    sigma_H=hive_cfg.sigma_H,
                    probe_kmesh=probe_kmesh,
                    window_eV=args.window_eV,
                    smearing_eV=args.smearing_eV,
                )

            row = _eval_and_record(
                H_pred_np,
                action=f"hive_K{K}",
                K=K,
                prefix_len=0,
                model_ms=k_ms,
                D_M=float(res_k["D_M"]),
                probe_info=probe_info,
            )

            if K == 2:
                k2_feature_rows[samp.structure_id] = {
                    "structure_id": samp.structure_id,
                    "parent_id": row["parent_id"],
                    "stratum": f"{domain}:{stratum}",
                    "n_orb": float(samp.n_ao),
                    "n_atoms": float(samp.n_atoms),
                    "D_M": float(res_k["D_M"]),
                    "cond_S_max": float(row["cond_S_max"]),
                    "log10_cond_S_max": float(np.log10(max(float(row["cond_S_max"]), 1.0)))
                    if np.isfinite(row["cond_S_max"])
                    else float("nan"),
                    "D_PP": float((probe_info or {}).get("D_PP", float("nan"))),
                    "D_PQ": float((probe_info or {}).get("D_PQ", float("nan"))),
                    "coarse_dos_ef": float((probe_info or {}).get("coarse_dos_ef", float("nan"))),
                    "coarse_min_gap_meV": float((probe_info or {}).get("coarse_min_gap_meV", float("nan"))),
                    "coarse_window_rank": float((probe_info or {}).get("coarse_window_rank", float("nan"))),
                    "E_a": float(row["E_W_meV"]),
                    "cost_a_model": float(k_ms + (probe_info or {}).get("probe_ms", 0.0)),
                }
            elif K == 8:
                k8_error_by_sid[samp.structure_id] = float(row["E_W_meV"])
                k8_cost_by_sid[samp.structure_id] = float(k_ms)
                # Also measure q0-cached K=8 rerun speedup (7 evals instead of 8)
                if q0_cached is not None:
                    tc0 = time.perf_counter()
                    res_c = hive_euler_inference(
                        lambda p, g, X_t=None, t=None, return_aux=False: _jit_hive_field(p, g, X_t, t),
                        hive_params,
                        g_jax,
                        K=8,
                        sigma_H=hive_cfg.sigma_H,
                        q0_cached=q0_cached,
                    )
                    jax.block_until_ready(res_c["H_pred"])
                    k8_cached_ms = 1000.0 * (time.perf_counter() - tc0)
                    k8_cached_delta_by_sid[samp.structure_id] = float(k8_cached_ms)
                    if k_ms > 0:
                        q0_speedups.append(float((k_ms - k8_cached_ms) / k_ms))

        # (c) Fixed-grid K=8 prefix means (strictly separated per §2.1!)
        t0 = time.perf_counter()
        pref_res = hive_fixed_grid_prefix_inference(
            lambda p, g, X_t=None, t=None, return_aux=False: _jit_hive_field(p, g, X_t, t),
            hive_params,
            g_jax,
            K_grid=prefix_grid,
            prefix_lens=prefix_lens,
            sigma_H=hive_cfg.sigma_H,
        )
        jax.block_until_ready(pref_res[max(prefix_lens)]["H_pred"])
        full_grid_ms = 1000.0 * (time.perf_counter() - t0)
        for m in prefix_lens:
            pres = pref_res[m]
            # Proportional field-eval latency on the single fixed trajectory
            est_m_ms = full_grid_ms * (float(m) / float(prefix_grid))
            row = _eval_and_record(
                np.asarray(jax.device_get(pres["H_pred"])),
                action=pres["action"],
                K=prefix_grid,
                prefix_len=m,
                model_ms=est_m_ms,
                D_M=float(pres["D_M"]),
            )
            if m == 2:
                pref2_rows[samp.structure_id] = {"E": float(row["E_W_meV"]), "cost": est_m_ms, "parent_id": row["parent_id"]}
            elif m == prefix_grid:
                pref8_rows[samp.structure_id] = {"E": float(row["E_W_meV"]), "cost": est_m_ms, "parent_id": row["parent_id"]}

    # 5. Write results CSV
    csv_path = Path(args.out_csv)
    write_results_csv(all_rows, csv_path)

    # 6. T07/T09 replay: (i) Independent K=2 -> K=8 (sequential 2+8 vs q0-cached 2+7), (ii) Fixed-grid prefix2 -> prefix8
    paired_seq: list[PairedActionRecord] = []
    paired_q0: list[PairedActionRecord] = []
    routing_recs: list[dict[str, Any]] = []
    for sid, rec in sorted(k2_feature_rows.items()):
        if sid not in k8_error_by_sid:
            continue
        ea, eb = rec["E_a"], k8_error_by_sid[sid]
        if not (np.isfinite(ea) and np.isfinite(eb)):
            continue
        ca = rec["cost_a_model"]
        cb = k8_cost_by_sid[sid]
        paired_seq.append(
            PairedActionRecord(
                structure_id=sid, parent_id=rec["parent_id"], E_a=ea, E_b=eb, cost_a=ca, cost_b=cb
            )
        )
        paired_q0.append(
            PairedActionRecord(
                structure_id=sid,
                parent_id=rec["parent_id"],
                E_a=ea,
                E_b=eb,
                cost_a=ca,
                cost_b=cb,
                upgrade_delta_cost=k8_cached_delta_by_sid.get(sid, cb),
            )
        )
        r_full = dict(rec)
        r_full["E_b"] = eb
        routing_recs.append(r_full)

    paired_prefix: list[PairedActionRecord] = []
    for sid in sorted(set(pref2_rows) & set(pref8_rows)):
        ea, eb = pref2_rows[sid]["E"], pref8_rows[sid]["E"]
        if np.isfinite(ea) and np.isfinite(eb):
            paired_prefix.append(
                PairedActionRecord(
                    structure_id=sid,
                    parent_id=pref2_rows[sid]["parent_id"],
                    E_a=ea,
                    E_b=eb,
                    cost_a=pref2_rows[sid]["cost"],
                    cost_b=pref8_rows[sid]["cost"],
                )
            )

    gate_seq = evaluate_route_a_gate(paired_seq, tolerance_meV=args.tolerance_meV, cost_mode="sequential")
    gate_q0 = evaluate_route_a_gate(paired_q0, tolerance_meV=args.tolerance_meV, cost_mode="sequential")
    gate_prefix = evaluate_route_a_gate(paired_prefix, tolerance_meV=args.tolerance_meV, cost_mode="incremental")

    # 7. T11 routing ablation & within-stratum D_PP/D_PQ vs D_M check
    ablation = []
    if len(routing_recs) >= 4 and len({r["parent_id"] for r in routing_recs}) >= 2:
        ablation = run_feature_ablation(routing_recs, tolerance_meV=args.tolerance_meV, n_splits=min(5, len({r["parent_id"] for r in routing_recs})))
    stratified = _stratified_signal_comparison(routing_recs, tolerance_meV=args.tolerance_meV)

    # Per-action aggregate summary
    by_action: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_action.setdefault(str(r["action"]), []).append(r)
    action_summary: dict[str, dict[str, Any]] = {}
    for act, rlist in sorted(by_action.items()):
        ews = [float(r["E_W_meV"]) for r in rlist if np.isfinite(float(r["E_W_meV"]))]
        hms = [float(r["H_MAE_aligned_meV"]) for r in rlist if np.isfinite(float(r["H_MAE_aligned_meV"]))]
        mms = [float(r["model_ms"]) for r in rlist if np.isfinite(float(r["model_ms"]))]
        dms = [float(r["D_M"]) for r in rlist if np.isfinite(float(r["D_M"]))]
        action_summary[act] = {
            "n": len(rlist),
            "n_ok": len(ews),
            "mean_H_MAE_aligned_meV": float(np.mean(hms)) if hms else float("nan"),
            "mean_E_W_meV": float(np.mean(ews)) if ews else float("nan"),
            "p95_E_W_meV": float(np.percentile(ews, 95)) if ews else float("nan"),
            "fail_rate": float(np.mean([e > args.tolerance_meV for e in ews])) if ews else float("nan"),
            "mean_model_ms": float(np.mean(mms)) if mms else float("nan"),
            "mean_D_M": float(np.mean(dms)) if dms else float("nan"),
        }

    summary = {
        "n_structures": len(eval_items),
        "roles": roles,
        "tolerance_meV": float(args.tolerance_meV),
        "window_eV": float(args.window_eV),
        "q0_cache_mean_speedup": float(np.mean(q0_speedups)) if q0_speedups else float("nan"),
        "action_summary": action_summary,
        "gate_k2_to_k8_sequential": {k: v for k, v in gate_seq.items() if k != "oracle_curve"},
        "gate_k2_to_k8_q0_cached": {k: v for k, v in gate_q0.items() if k != "oracle_curve"},
        "gate_prefix2_to_prefix8": {k: v for k, v in gate_prefix.items() if k != "oracle_curve"},
        "t11_ablation": ablation,
        "stratified_signals": stratified,
    }

    json_path = Path(args.out_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")

    # 8. Write Markdown report
    md_lines = [
        "# T09 HIVE-Style Replay, Oracle Upper Bound & Route A Signal Report",
        "",
        f"- **Structures evaluated**: `{len(eval_items)}` (roles: `{', '.join(roles)}`; `locked_test` strictly excluded)",
        f"- **Primary window / tolerance**: `W = {args.window_eV} eV`, `delta = {args.tolerance_meV} meV`",
        f"- **HIVE checkpoint**: `{hive_ckpt}` (`sigma_H = {hive_cfg.sigma_H}`)",
        f"- **`q0`-cache K=8 rerun speedup**: `{summary['q0_cache_mean_speedup']*100:.1f}%`" if np.isfinite(summary["q0_cache_mean_speedup"]) else "- **`q0`-cache speedup**: N/A",
        "",
        "## 1. Per-Action Summary (Independent K vs Fixed-Grid K=8 Prefix Strictly Separated)",
        "",
        "| Action | N_ok | H-MAE aligned (meV) | E_W mean (meV) | E_W P95 (meV) | Fail rate | model_ms | mean D_M |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for act, st in action_summary.items():
        md_lines.append(
            f"| `{act}` | {st['n_ok']} | {st['mean_H_MAE_aligned_meV']:.3f} | {st['mean_E_W_meV']:.3f} | "
            f"{st['p95_E_W_meV']:.3f} | {st['fail_rate']*100:.1f}% | {st['mean_model_ms']:.2f} | {st['mean_D_M']:.4f} |"
        )

    md_lines += [
        "",
        "## 2. Route A Replay & Exact Knapsack Oracle Gate (§4.A)",
        "",
        "| Replay Pair | Cost Mode | Fixable / Unfixable / Harmed / OK | Net Gain (pp) | Best Rel Risk Red | Best Abs Drop | Best Time Saving | §4.A Gate |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for label, cm, g in (
        ("Independent `K=2 -> K=8`", "sequential (2+8)", gate_seq),
        ("Independent `K=2 -> K=8` (`q0` cached)", "sequential (2+7)", gate_q0),
        (f"Fixed-grid `K={prefix_grid} prefix2 -> prefix{prefix_grid}`", "incremental (prefix)", gate_prefix),
    ):
        fc = g.get("four_cell", {})
        cnt = fc.get("counts", {})
        c_str = f"{cnt.get('fixable',0)} / {cnt.get('unfixable',0)} / {cnt.get('harmed',0)} / {cnt.get('already_ok',0)}"
        md_lines.append(
            f"| {label} | {cm} | {c_str} | {fc.get('net_prob_gain', float('nan'))*100:+.1f} pp | "
            f"{g.get('best_rel_risk_reduction', 0.0)*100:.1f}% | {g.get('best_abs_risk_drop', 0.0)*100:.2f} pp | "
            f"{g.get('best_time_saving', 0.0)*100:.1f}% | **{'PASS' if g.get('passed') else 'FAIL'}** |"
        )

    md_lines += [
        "",
        "## 3. Within-Stratum Signal Comparison (`D_M` vs `D_PP` / `D_PQ` vs `cond_S_max`)",
        "",
        "| Stratum | N | Fail Rate | D_M (rho / AUROC) | D_PP (rho / AUROC) | D_PQ (rho / AUROC) | cond_S (rho / AUROC) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for strat, info in stratified.items():
        if info.get("status") == "too_few_samples":
            md_lines.append(f"| `{strat}` | {info['n']} | — | — | — | — | — |")
            continue
        def _fmt(k: str) -> str:
            d = info.get(k, {})
            return f"{d.get('spearman', float('nan')):.3f} / {d.get('auroc', float('nan')):.3f}"
        md_lines.append(
            f"| `{strat}` | {info['n']} | {info['fail_rate']*100:.1f}% | {_fmt('D_M')} | {_fmt('D_PP')} | {_fmt('D_PQ')} | {_fmt('cond_S_max')} |"
        )

    md_path = Path(args.out_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="T09 HIVE Replay, Oracle Upper Bound & D_PP/D_PQ Routing")
    p.add_argument("--hive-ckpt", type=str, required=True, help="Trained T08_hive_loop checkpoint (best.ckpt)")
    p.add_argument("--direct-ckpt", type=str, default="", help="Optional T08_direct_base checkpoint")
    p.add_argument("--data-dir", type=str, default="", help="P1 DFT root directory")
    p.add_argument("--split-json", type=str, default="", help="P1 split.json (locked_test strictly refused)")
    p.add_argument("--manifest-csv", type=str, default="", help="P1 manifest.csv")
    p.add_argument("--domain-name", type=str, default="mp12k_metals")
    p.add_argument("--p2-data-dir", type=str, default="", help="Optional P2 open-d DFT root")
    p.add_argument("--p2-split-json", type=str, default="", help="Optional P2 split.json")
    p.add_argument("--p2-manifest-csv", type=str, default="", help="Optional P2 manifest.csv")
    p.add_argument("--roles", type=str, default="router_dev,calibration")
    p.add_argument("--max-structures", type=int, default=None)
    p.add_argument("--hive-k", type=str, default="1,2,4,8,16")
    p.add_argument("--prefix-grid", type=int, default=8)
    p.add_argument("--prefix-lens", type=str, default="1,2,4,8")
    p.add_argument("--kmesh", type=int, nargs=3, default=[4, 4, 4])
    p.add_argument("--probe-kmesh", type=int, nargs=3, default=[2, 2, 2])
    p.add_argument("--smearing-eV", type=float, default=0.05)
    p.add_argument("--window-eV", type=float, default=0.25)
    p.add_argument("--tolerance-meV", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", type=str, default="runs/t09_hive_replay")
    p.add_argument("--out-csv", type=str, default="reports/t09_results.csv")
    p.add_argument("--out-md", type=str, default="reports/t09_hive_replay.md")
    p.add_argument("--out-json", type=str, default="reports/t09_hive_replay.json")
    p.add_argument("--synthetic-demo", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        roles = [r.strip() for r in args.roles.split(",") if r.strip()]
        if "locked_test" in roles:
            raise PermissionError("locked_test is strictly forbidden in T09 replay!")
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "hive_ckpt": args.hive_ckpt,
                    "direct_ckpt": args.direct_ckpt,
                    "roles": roles,
                    "hive_k": args.hive_k,
                    "prefix_grid": args.prefix_grid,
                    "prefix_lens": args.prefix_lens,
                    "out_csv": args.out_csv,
                    "out_md": args.out_md,
                },
                indent=2,
            )
        )
        return 0
    run_t09_replay(args)
    print(f"T09 replay complete -> {args.out_md} & {args.out_csv}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
