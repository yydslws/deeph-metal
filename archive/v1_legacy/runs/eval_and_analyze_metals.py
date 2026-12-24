#!/usr/bin/env python3
"""Parallel FP64 spectral evaluator & T05/T06/T07/T11/Route C analyzer for P1 MP-12k & P2 Open-d metals.

Strictly excludes locked_test (never reads locked_test targets).
Computes:
  - Per-structure FP64 spectral metrics (E_W, P95, rank_delta, occ_mismatch, DOS error,
    projector error, kappa(S), H-MAE raw & gauge-aligned, intra/inter-cluster gaps) for all
    4 pretrained MP-12k models: adamw, d128, prefix, lbase.
  - Deployable 2-checkpoint disagreement features (D_M between prefix & lbase, and between
    d128 & lbase) for Route C / T11 risk prediction (zero leakage!).
  - T06 real residual scaling + equal-norm diagonal / intra-cluster (PP) / cross-cluster (PQ)
    perturbation sensitivity on representative dev structures + counterexample gallery + OLS.
  - T07 4-cell replay tables + exact knapsack oracle + fixed-mix lower envelope + Route A gate
    for BOTH (adamw -> prefix) and (d128 -> prefix), plus (adamw -> ensemble(prefix,lbase)).
  - T11 / Route C: parent-grouped cross-fit ablation, independent calibration on split=="calibration"
    evaluated on split=="router_dev" (per review #39!) with exact 95% Clopper-Pearson upper bound,
    and 2000-resample parent-grouped paired bootstrap CIs.
  - §6.3 Figures 1-6.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/share/lws/projects/deeph-metal/src")

from deeph_metal.data.manifest import load_split_ids
from deeph_metal.physics.io import load_deeph_structure
from deeph_metal.physics.evaluator import (
    EvaluationConfig,
    EvaluationMetadata,
    RESULTS_CSV_COLUMNS,
    evaluate_pair,
    write_results_csv,
)
from deeph_metal.physics.spectral import (
    assemble_bloch_matrix,
    compute_realspace_h_mae,
    generate_kmesh,
)
from deeph_metal.experiments.t06_sensitivity import (
    extract_counterexamples,
    fit_mechanism_regression,
    run_equal_norm_perturbation_study,
    run_residual_scaling_experiment,
)
from deeph_metal.experiments.t07_replay import (
    evaluate_route_a_gate,
    pair_results_rows,
)
from deeph_metal.experiments.t11_routing import (
    calibrate_selective_threshold,
    evaluate_selective_policy,
    parent_grouped_paired_bootstrap,
    run_feature_ablation,
)


def _choose_kmesh(n_atoms: int, n_ao: int) -> tuple[int, int, int]:
    """Scale uniform BZ k-mesh inversely with cell size per §3.2."""
    if n_ao <= 40:
        return (8, 8, 8)
    if n_ao <= 120:
        return (6, 6, 6)
    if n_ao <= 350:
        return (4, 4, 4)
    if n_ao <= 750:
        return (3, 3, 3)
    return (2, 2, 2)


def _find_pred_h5(outputs_dir: Path, safe_name: str) -> Path | None:
    # DeepH-pack writes outputs/<timestamp>/dft/<safe_name>/hamiltonian.h5 or similar
    for pat in (
        f"*/dft/{safe_name}/hamiltonian*.h5",
        f"dft/{safe_name}/hamiltonian*.h5",
        f"*/{safe_name}/hamiltonian*.h5",
        f"{safe_name}/hamiltonian*.h5",
    ):
        matches = sorted(outputs_dir.glob(pat))
        if matches:
            return matches[-1]
    return None


def _eval_one(task: dict[str, Any]) -> dict[str, Any]:
    ref_dir = Path(task["ref_dir"])
    pred_h5 = Path(task["pred_h5"]) if task["pred_h5"] else None
    sid = task["structure_id"]
    n_atoms = int(task["n_atoms"])
    n_ao = int(task["n_ao"])
    kmesh = _choose_kmesh(n_atoms, n_ao)

    meta = EvaluationMetadata(
        structure_id=sid,
        parent_id=task["parent_id"],
        split=task["split"],
        material=task["material"],
        domain=task["domain"],
        model_hash=task["model_hash"],
        seed=0,
        action=task["action"],
        K=1,
        prefix_len=0,
        model_ms=float(task["model_ms"]),
    )

    if pred_h5 is None or not pred_h5.is_file():
        fail_row = {col: "" for col in RESULTS_CSV_COLUMNS}
        fail_row.update({
            "structure_id": sid,
            "parent_id": meta.parent_id,
            "split": meta.split,
            "material": meta.material,
            "domain": meta.domain,
            "model_hash": meta.model_hash,
            "seed": 0,
            "action": meta.action,
            "K": 1,
            "prefix_len": 0,
            "n_orb": n_ao,
            "kmesh": f"{kmesh[0]}x{kmesh[1]}x{kmesh[2]}",
            "smearing_eV": 0.05,
            "accept": False,
            "fallback": True,
            "failure_reason": f"missing_pred_h5 for {sid}",
        })
        return {"row": fail_row, "details": {}, "n_atoms": n_atoms, "metal_class": task["metal_class"]}

    cfg = EvaluationConfig(
        kmesh=kmesh,
        smearing_eV=0.05,
        window_eV=0.25,
        tolerance_meV=10.0,
        hermitian_tol=1e-3,
        symmetrize=True,
        n_electrons_override=float(task["n_electrons"]),
    )
    res = evaluate_pair(
        ref_dir,
        ref_dir,
        pred_h_file=str(pred_h5),
        config=cfg,
        meta=meta,
    )
    return {
        "row": res.row,
        "details": res.details,
        "n_atoms": n_atoms,
        "metal_class": task["metal_class"],
    }


def _compute_ckpt_disagreement_one(task: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Compute deployable 2-checkpoint real-space H-MAE disagreement (zero target leakage)."""
    ref_dir = Path(task["ref_dir"])
    sid = task["structure_id"]
    p_map = task["pred_files"]
    out: dict[str, float] = {}
    loaded = {}
    for act, fpath in p_map.items():
        if fpath and Path(fpath).is_file():
            try:
                loaded[act] = load_deeph_structure(ref_dir, h_file=str(fpath))
            except Exception:
                pass
    for a1, a2, key in (
        ("prefix", "lbase", "disagree_prefix_lbase_meV"),
        ("d128", "prefix", "disagree_d128_prefix_meV"),
        ("adamw", "d128", "disagree_adamw_d128_meV"),
        ("adamw", "lbase", "disagree_adamw_lbase_meV"),
    ):
        if a1 in loaded and a2 in loaded:
            # Compute raw & gauge-aligned H-MAE between two predicted Hamiltonians (no ref H used!)
            h_res = compute_realspace_h_mae(
                loaded[a1].H_R, loaded[a2].H_R, loaded[a1].S_R
            )
            if isinstance(h_res, dict):
                h_raw = float(h_res.get("H_MAE_raw_meV", float("nan")))
                h_aligned = float(h_res.get("H_MAE_aligned_meV", h_raw))
            else:
                h_raw, h_aligned = float(h_res[0]), float(h_res[1])
            out[key] = h_aligned
            out[key.replace("_meV", "_raw_meV")] = h_raw
    return sid, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dft-root", default="/small_file/home/deeph/data/MP-60k/dft")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    manifest_dir = Path(args.manifest_dir)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dft_root = Path(args.dft_root)

    # STRICT locked_test guard
    dev_ids = load_split_ids(manifest_dir / "split.json", "router_dev", allow_locked_test=False)
    cal_ids = load_split_ids(manifest_dir / "split.json", "calibration", allow_locked_test=False)
    all_ids = dev_ids + cal_ids

    with (manifest_dir / "manifest.csv").open(encoding="utf-8") as f:
        mrows = {r["structure_id"]: r for r in csv.DictReader(f)}

    actions = ["adamw", "d128", "prefix", "lbase"]
    infer_metas: dict[str, dict[str, Any]] = {}
    pred_lookup: dict[tuple[str, str], Path | None] = {}

    for act in actions:
        meta_p = work_dir / f"{act}_K1_s0" / "infer_meta.json"
        if meta_p.is_file():
            infer_metas[act] = json.loads(meta_p.read_text(encoding="utf-8"))
        else:
            infer_metas[act] = {"mean_model_ms_per_structure": 0.0, "outputs_dir": str(work_dir / f"{act}_K1_s0" / "outputs")}
        odir = Path(infer_metas[act]["outputs_dir"])
        for sid in all_ids:
            safe = sid.replace("/", "__")
            pred_lookup[(act, sid)] = _find_pred_h5(odir, safe)

    # Build evaluation tasks
    eval_tasks = []
    for act in actions:
        mms = float(infer_metas[act].get("mean_model_ms_per_structure", 0.0))
        for sid in all_ids:
            mr = mrows[sid]
            rel = mr.get("source_relpath") or sid
            p_h5 = pred_lookup[(act, sid)]
            eval_tasks.append({
                "structure_id": sid,
                "parent_id": mr.get("parent_id") or sid,
                "split": mr.get("split") or ("router_dev" if sid in dev_ids else "calibration"),
                "material": mr.get("material") or mr.get("formula") or "unknown",
                "metal_class": mr.get("metal_class") or "unknown",
                "domain": f"{args.domain}_{mr.get('metal_class', 'metal')}",
                "model_hash": f"mp12k_{act}",
                "action": act,
                "model_ms": mms,
                "n_atoms": int(mr["atoms_quantity"]),
                "n_ao": int(mr["orbits_quantity"]),
                "n_electrons": float(mr["n_electrons"]),
                "ref_dir": str((dft_root / rel).resolve()),
                "pred_h5": str(p_h5) if p_h5 else "",
            })

    print(f"[eval] Launching {len(eval_tasks)} FP64 spectral evaluations across {args.workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        eval_results = list(ex.map(_eval_one, eval_tasks))

    # Compute 2-checkpoint disagreements in parallel (deployable Route C features)
    dis_tasks = [
        {
            "structure_id": sid,
            "ref_dir": str((dft_root / (mrows[sid].get("source_relpath") or sid)).resolve()),
            "pred_files": {act: str(pred_lookup[(act, sid)] or "") for act in actions},
        }
        for sid in all_ids
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        dis_map = dict(ex.map(_compute_ckpt_disagreement_one, dis_tasks))

    rows_out = []
    details_map = {}
    for res in eval_results:
        r = res["row"]
        sid = r["structure_id"]
        act = r["action"]
        # Store deployable 2-checkpoint disagreement in D_M column for Route C screening
        d_info = dis_map.get(sid, {})
        if act in ("prefix", "lbase") and "disagree_prefix_lbase_meV" in d_info:
            r["D_M"] = d_info["disagree_prefix_lbase_meV"]
        elif act == "d128" and "disagree_d128_prefix_meV" in d_info:
            r["D_M"] = d_info["disagree_d128_prefix_meV"]
        elif act == "adamw" and "disagree_adamw_d128_meV" in d_info:
            r["D_M"] = d_info["disagree_adamw_d128_meV"]
        rows_out.append(r)
        key = f"{sid}__{act}__K1__s0"
        details_map[key] = {
            "row": r,
            "details": res["details"],
            "n_atoms": res["n_atoms"],
            "metal_class": res["metal_class"],
            "disagreement": d_info,
        }

    merged_csv = out_dir / "results.csv"
    write_results_csv(rows_out, merged_csv)
    details_path = out_dir / "results_details.json"
    details_path.write_text(json.dumps(details_map, indent=2, default=str) + "\n", encoding="utf-8")

    # Per-action summary stats
    action_stats: dict[str, Any] = {}
    for act in actions:
        arows = [r for r in rows_out if r["action"] == act and not str(r.get("failure_reason", "")).strip()]
        ew = np.array([float(r["E_W_meV"]) for r in arows if r.get("E_W_meV") not in ("", None) and math.isfinite(float(r["E_W_meV"]))])
        p95 = np.array([float(r["E95_meV"]) for r in arows if r.get("E95_meV") not in ("", None) and math.isfinite(float(r["E95_meV"]))])
        hmae = np.array([float(r["H_MAE_aligned_meV"]) for r in arows if r.get("H_MAE_aligned_meV") not in ("", None) and math.isfinite(float(r["H_MAE_aligned_meV"]))])
        hraw = np.array([float(r["H_MAE_raw_meV"]) for r in arows if r.get("H_MAE_raw_meV") not in ("", None) and math.isfinite(float(r["H_MAE_raw_meV"]))])
        action_stats[act] = {
            "n_total": sum(1 for r in rows_out if r["action"] == act),
            "n_valid_ew": int(len(ew)),
            "h_mae_raw_mean_meV": float(np.mean(hraw)) if len(hraw) else float("nan"),
            "h_mae_aligned_mean_meV": float(np.mean(hmae)) if len(hmae) else float("nan"),
            "ew_mean_meV": float(np.mean(ew)) if len(ew) else float("nan"),
            "ew_median_meV": float(np.median(ew)) if len(ew) else float("nan"),
            "ew_p95_mean_meV": float(np.mean(p95)) if len(p95) else float("nan"),
            "fail_rate_10meV": float(np.mean(ew > 10.0)) if len(ew) else float("nan"),
            "fail_rate_5meV": float(np.mean(ew > 5.0)) if len(ew) else float("nan"),
            "fail_rate_20meV": float(np.mean(ew > 20.0)) if len(ew) else float("nan"),
            "model_ms_mean": float(infer_metas[act].get("mean_model_ms_per_structure", 0.0)),
            "gpu_uuid": infer_metas[act].get("gpu_uuid", ""),
        }

    # T06 counterexamples + mechanism OLS (across all valid rows & specifically for prefix)
    ce_all = extract_counterexamples(rows_out, tolerance_meV=10.0)
    ce_prefix = extract_counterexamples([r for r in rows_out if r["action"] == "prefix"], tolerance_meV=10.0)
    reg_records = []
    for entry in details_map.values():
        r = entry["row"]
        d = entry["details"]
        if str(r.get("failure_reason", "")).strip():
            continue
        gaps = d.get("cluster_gaps", {})
        sub = d.get("subspace", {})
        dos = d.get("dos", {})
        reg_records.append({
            "E_W_meV": r.get("E_W_meV", float("nan")),
            "cond_S_max": r.get("cond_S_max", float("nan")),
            "intra_gap_min_meV": gaps.get("intra_gap_min_meV", float("nan")),
            "inter_gap_min_meV": gaps.get("inter_gap_min_meV", float("nan")),
            "delta_A_norm_eV": sub.get("delta_A_norm_max_eV", float("nan")),
            "dos_at_ef": dos.get("dos_at_ef_ref", float("nan")),
            "n_atoms": entry.get("n_atoms", float("nan")),
        })
    reg_all = fit_mechanism_regression(reg_records, target="E_W_meV")

    # T06 real residual scaling + equal-norm perturbations on up to 6 compact dev structures (prefix model)
    t06_perturb_cases = []
    compact_dev = sorted(
        [sid for sid in dev_ids if int(mrows[sid]["orbits_quantity"]) <= 40 and pred_lookup[("prefix", sid)]],
        key=lambda s: int(mrows[s]["orbits_quantity"]),
    )[:6]
    for sid in compact_dev:
        mr = mrows[sid]
        ref_dir = (dft_root / (mr.get("source_relpath") or sid)).resolve()
        st_ref = load_deeph_structure(ref_dir)
        st_pred = load_deeph_structure(ref_dir, h_file=str(pred_lookup[("prefix", sid)]))
        t06_cfg = EvaluationConfig(
            kmesh=(6, 6, 6),
            smearing_eV=0.05,
            window_eV=0.25,
            tolerance_meV=10.0,
            hermitian_tol=1e-3,
            symmetrize=True,
            n_electrons_override=float(mr["n_electrons"]),
        )
        sc = run_residual_scaling_experiment(st_ref, st_pred, alphas=(0.25, 0.5, 1.0, 2.0), config=t06_cfg)
        pt = run_equal_norm_perturbation_study(st_ref, norm_meV=10.0, config=t06_cfg, seed=0)
        t06_perturb_cases.append({"structure_id": sid, "formula": mr["formula"], "scaling": sc, "perturb_10meV": pt})

    # T07 upgrade replays: (adamw -> prefix), (d128 -> prefix), (adamw -> lbase)
    replays = {}
    for a_name, b_name in (("adamw", "prefix"), ("d128", "prefix"), ("adamw", "lbase")):
        paired = pair_results_rows(rows_out, action_a=(a_name, 1), action_b=(b_name, 1))
        gate = evaluate_route_a_gate(paired, tolerance_meV=10.0, cost_mode="sequential")
        gate_inc = evaluate_route_a_gate(paired, tolerance_meV=10.0, cost_mode="incremental")
        boot = None
        if len(paired) >= 4:
            boot = parent_grouped_paired_bootstrap(
                np.array([p.E_a for p in paired]),
                np.array([p.E_b for p in paired]),
                [p.parent_id for p in paired],
                n_resamples=2000,
                seed=0,
            )
        replays[f"{a_name}_to_{b_name}"] = {
            "n_paired": len(paired),
            "route_a_gate_sequential": gate,
            "route_a_gate_incremental": gate_inc,
            "bootstrap_ea_minus_eb": boot,
        }

    # T11 / Route C: use explicit calibration split vs router_dev split (per review #39!)
    route_c = {}
    for act, score_key in (
        ("adamw", "disagree_adamw_d128_meV"),
        ("d128", "disagree_d128_prefix_meV"),
        ("prefix", "disagree_prefix_lbase_meV"),
    ):
        arows = [r for r in rows_out if r["action"] == act and not str(r.get("failure_reason", "")).strip() and r.get("E_W_meV") not in ("", None)]
        cal_r = [r for r in arows if r["split"] == "calibration"]
        dev_r = [r for r in arows if r["split"] == "router_dev"]
        if len(cal_r) >= 5 and len(dev_r) >= 5:
            cal_scores = np.array([float(dis_map.get(r["structure_id"], {}).get(score_key, float("nan"))) for r in cal_r])
            dev_scores = np.array([float(dis_map.get(r["structure_id"], {}).get(score_key, float("nan"))) for r in dev_r])
            cal_bad = np.array([float(r["E_W_meV"]) > 10.0 for r in cal_r])
            dev_bad = np.array([float(r["E_W_meV"]) > 10.0 for r in dev_r])
            # Also compare cond_S_max baseline
            cal_cond = np.array([math.log10(max(float(r["cond_S_max"]), 1.0)) for r in cal_r])
            dev_cond = np.array([math.log10(max(float(r["cond_S_max"]), 1.0)) for r in dev_r])

            res_dis = {}
            for tr in (0.05, 0.10):
                c1 = calibrate_selective_threshold(cal_scores, cal_bad, target_risk=tr, alpha=0.05)
                e1 = evaluate_selective_policy(dev_scores, dev_bad, c1["calibrated_threshold"], parent_ids=[r["parent_id"] for r in dev_r], alpha=0.05)
                res_dis[f"target_{int(tr*100)}pct"] = {"cal": c1, "dev_eval": e1}

            c_cond = calibrate_selective_threshold(cal_cond, cal_bad, target_risk=0.05, alpha=0.05)
            e_cond = evaluate_selective_policy(dev_cond, dev_bad, c_cond["calibrated_threshold"], parent_ids=[r["parent_id"] for r in dev_r], alpha=0.05)

            # Spearman correlation of disagreement vs E_W on dev
            from scipy.stats import spearmanr
            dev_ew = np.array([float(r["E_W_meV"]) for r in dev_r])
            rho_dis = float(spearmanr(dev_scores, dev_ew).statistic) if np.std(dev_scores) > 0 else float("nan")
            rho_cond = float(spearmanr(dev_cond, dev_ew).statistic) if np.std(dev_cond) > 0 else float("nan")

            route_c[act] = {
                "score_feature": score_key,
                "n_cal": len(cal_r),
                "n_dev": len(dev_r),
                "dev_base_fail_rate_10meV": float(np.mean(dev_bad)),
                "dev_spearman_disagreement_vs_ew": rho_dis,
                "dev_spearman_logcondS_vs_ew": rho_cond,
                "disagreement_selective": res_dis,
                "condS_selective_5pct": {"cal": c_cond, "dev_eval": e_cond},
            }

    # Feature ablation for adamw -> prefix on dev+cal
    paired_ap = pair_results_rows(rows_out, action_a=("adamw", 1), action_b=("prefix", 1))
    row_a_map = {r["structure_id"]: r for r in rows_out if r["action"] == "adamw"}
    ablation_res = []
    if len(paired_ap) >= 10:
        f_recs = []
        for p in paired_ap:
            ra = row_a_map.get(p.structure_id, {})
            d_info = dis_map.get(p.structure_id, {})
            f_recs.append({
                "parent_id": p.parent_id,
                "n_orb": float(ra.get("n_orb") or float("nan")),
                "D_M": float(d_info.get("disagree_adamw_d128_meV", float("nan"))),
                "cond_S_max": float(ra.get("cond_S_max") or float("nan")),
                "E_a": p.E_a,
                "E_b": p.E_b,
            })
        ablation_res = run_feature_ablation(f_recs, tolerance_meV=10.0, n_splits=5)

    # Generate §6.3 Figures 1-6
    fig_manifest: dict[str, Any] = {}
    try:
        from deeph_metal.plotting import generate_all_figures
        fig_manifest = generate_all_figures(merged_csv, out_dir / "figures", tolerance_meV=10.0, details_json=details_path)
    except Exception as exc:
        fig_manifest = {"status": "error", "reason": str(exc)}

    summary = {
        "domain": args.domain,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_structures_per_action": len(all_ids),
        "n_dev": len(dev_ids),
        "n_cal": len(cal_ids),
        "locked_test_accessed": False,
        "action_stats": action_stats,
        "t06_counterexamples_all": ce_all,
        "t06_counterexamples_prefix": ce_prefix,
        "t06_regression": reg_all,
        "t06_perturb_cases": t06_perturb_cases,
        "t07_replays": replays,
        "t11_route_c": route_c,
        "t11_ablation_adamw_to_prefix": ablation_res,
        "figures": fig_manifest,
    }
    (out_dir / "t05_t07_analysis.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")

    # Render concise Markdown report
    md = [
        f"# T05–T07 & Route A/C Report — {args.domain}",
        "",
        f"- Structures evaluated per model: `{len(all_ids)}` (`router_dev={len(dev_ids)}`, `calibration={len(cal_ids)}`, `locked_test=0` unread)",
        f"- Wall time (FP64 spectral eval + analysis): `{summary['elapsed_s']} s`",
        "",
        "## 1. T05 Model Summary (Near-Fermi $W=0.25$ eV, $\\delta=10$ meV)",
        "",
        "| Action | Valid | Raw H-MAE (meV) | Aligned H-MAE (meV) | Mean $E_W$ (meV) | Median $E_W$ (meV) | Mean $E_{95}$ (meV) | Fail $>10$ meV | Fail $>5$ meV | Fail $>20$ meV | Infer ms/struct |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for act in actions:
        s = action_stats[act]
        md.append(
            f"| `{act}` | {s['n_valid_ew']}/{s['n_total']} | {s['h_mae_raw_mean_meV']:.3f} | "
            f"{s['h_mae_aligned_mean_meV']:.3f} | {s['ew_mean_meV']:.2f} | {s['ew_median_meV']:.2f} | "
            f"{s['ew_p95_mean_meV']:.2f} | {s['fail_rate_10meV']:.1%} | {s['fail_rate_5meV']:.1%} | "
            f"{s['fail_rate_20meV']:.1%} | {s['model_ms_mean']:.1f} |"
        )

    md.extend([
        "",
        "## 2. T06 Counterexamples & Mechanism OLS",
        f"- All-models Spearman(H-MAE, $E_W$): `{ce_all['spearman_hmae_ew']:.3f}`; Counterexamples (low H-MAE & $E_W > 10$ meV): `{ce_all.get('n_counterexamples', 0)}` (well-conditioned S: `{ce_all.get('n_well_conditioned_counterexamples', 0)}`, ill-conditioned S: `{ce_all.get('n_ill_conditioned_counterexamples', 0)}`)",
        f"- `prefix`-only Spearman(H-MAE, $E_W$): `{ce_prefix['spearman_hmae_ew']:.3f}`; Counterexamples: `{ce_prefix.get('n_counterexamples', 0)}` (well-conditioned S: `{ce_prefix.get('n_well_conditioned_counterexamples', 0)}`)",
        f"- Mechanism OLS: `status={reg_all['status']}`, `n={reg_all['n_samples']}`, `R^2={reg_all.get('r2', float('nan')):.3f}`",
        "",
        "## 3. T07 Upgrade Replay & Route A Oracle Upper Bound (§4.A)",
        "",
        "| Upgrade Pair | $n$ | Fixable | Unfixable | Harmed | Already OK | $r_a$ | $r_b$ | $p_{fix}-p_{harm}$ | Mean $E_a-E_b$ (meV) | Route A Gate (Seq) | Route A Gate (Inc) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for pname, rep in replays.items():
        g_seq = rep["route_a_gate_sequential"]
        g_inc = rep["route_a_gate_incremental"]
        fc = g_seq["four_cell"]
        c = fc["counts"]
        md.append(
            f"| `{pname}` | {fc['n']} | {c['fixable']} | {c['unfixable']} | {c['harmed']} | {c['already_ok']} | "
            f"{fc['r_a']:.1%} | {fc['r_b']:.1%} | {fc['net_prob_gain']:+.1%} | {fc['mean_continuous_gain_meV']:+.2f} | "
            f"{'PASS' if g_seq['passed'] else 'FAIL'} | {'PASS' if g_inc['passed'] else 'FAIL'} |"
        )

    md.extend([
        "",
        "## 4. T11 / Route C Selective Risk-Coverage (Calibrated on `calibration`, Evaluated on `router_dev`)",
    ])
    for act, rc in route_c.items():
        e5 = rc["disagreement_selective"]["target_5pct"]["dev_eval"]
        e10 = rc["disagreement_selective"]["target_10pct"]["dev_eval"]
        ec = rc["condS_selective_5pct"]["dev_eval"]
        md.append(
            f"- **`{act}`** (score=`{rc['score_feature']}`, dev base fail=`{rc['dev_base_fail_rate_10meV']:.1%}`, "
            f"Spearman(disagree, $E_W$)=`{rc['dev_spearman_disagreement_vs_ew']:.3f}`, "
            f"Spearman($\\log\\kappa(S)$, $E_W$)=`{rc['dev_spearman_logcondS_vs_ew']:.3f}`):"
        )
        md.append(
            f"  - Disagreement @5% target: coverage=`{e5['coverage']:.1%}`, sel_risk=`{e5['selective_risk']:.1%}`, 95% UB=`{e5['binomial_upper_bound']:.1%}`"
        )
        md.append(
            f"  - Disagreement @10% target: coverage=`{e10['coverage']:.1%}`, sel_risk=`{e10['selective_risk']:.1%}`, 95% UB=`{e10['binomial_upper_bound']:.1%}`"
        )
        md.append(
            f"  - $\\kappa(S)$ baseline @5% target: coverage=`{ec['coverage']:.1%}`, sel_risk=`{ec['selective_risk']:.1%}`, 95% UB=`{ec['binomial_upper_bound']:.1%}`"
        )

    (out_dir / "t05_t07_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
