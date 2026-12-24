#!/usr/bin/env python3
"""Fast parallel FP64 spectral evaluator for 400 P0 MoS2 predictions (shared ref S_k factorization)."""
import csv, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import scipy.linalg as la

sys.path.insert(0, "/data/run01/sczd420/work/LiWensheng/deeph-metal/src")
from deeph_metal.physics.io import load_deeph_structure
from deeph_metal.physics.spectral import (
    assemble_bloch_matrix,
    compute_near_fermi_energy_metrics,
    compute_overlap_inv_sqrt,
    compute_realspace_h_mae,
    generate_kmesh,
    orthogonalize_hamiltonian,
    solve_fermi_level,
)
from deeph_metal.physics.evaluator import RESULTS_CSV_COLUMNS, write_results_csv

BASE = Path("/data/run01/sczd420/work/LiWensheng/deeph-metal")
RUNS = BASE / "runs/t05_t07_mos2"
DFT_ROOT = Path("/data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft")
ACTIONS = ["underfit", "balanced", "model_E", "model_G"]
KMESH = (2, 2, 1)
SMEARING = 0.05
WINDOW = 0.25
TOL_MEV = 10.0

def _find_pred_h5(act: str, sid: str) -> Path:
    root = RUNS / "infer" / f"{act}_K1_s0_shard00of01" / "outputs"
    hits = sorted(root.glob(f"*/dft/{sid}/hamiltonian*.h5"))
    if not hits:
        hits = sorted(root.rglob(f"{sid}/hamiltonian*.h5"))
    if not hits:
        raise FileNotFoundError(f"Missing pred for {act}/{sid}")
    return hits[-1]

def eval_one_structure(args):
    mrow, model_ms_map, model_hash_map = args
    sid = mrow["structure_id"]
    pid = mrow.get("parent_id") or sid
    split = mrow["split"]
    n_elec = float(mrow["n_electrons"])
    ref_dir = DFT_ROOT / sid
    t0 = time.perf_counter()

    ref = load_deeph_structure(ref_dir, symmetrize=False, hermitian_tol=1e-3, n_electrons_override=n_elec)
    kpts, weights = generate_kmesh(KMESH)
    n_k = kpts.shape[0]
    n_ao = ref.n_ao

    # Factorize S_k and solve ref ONCE for all 4 actions
    S_inv_halves = []
    eps_ref = np.empty((n_k, n_ao), dtype=np.float64)
    cond_max = 0.0
    lmin_global = float("inf")
    for ik in range(n_k):
        S_k = assemble_bloch_matrix(ref.S_R, kpts[ik], n_ao)
        H_rk = assemble_bloch_matrix(ref.H_R, kpts[ik], n_ao)
        _, S_inv_half, cinfo = compute_overlap_inv_sqrt(S_k)
        A_rk = orthogonalize_hamiltonian(H_rk, S_inv_half)
        eps_ref[ik] = la.eigvalsh(A_rk)
        S_inv_halves.append(S_inv_half)
        cond_max = max(cond_max, cinfo.cond)
        lmin_global = min(lmin_global, cinfo.lambda_min)

    mu_ref = solve_fermi_level(eps_ref, weights, n_elec, smearing_eV=SMEARING, spinful=ref.spinful)
    e_ref = eps_ref - mu_ref

    # Load all 4 predicted Hamiltonians
    preds = {}
    for act in ACTIONS:
        h5_path = _find_pred_h5(act, sid)
        preds[act] = load_deeph_structure(ref_dir, h_file=str(h5_path), symmetrize=False, hermitian_tol=1e-3, n_electrons_override=n_elec)

    # Pairwise 2-checkpoint disagreement (aligned H-MAE meV against next stronger model, or model_E for model_G)
    disagree_partner = {"underfit": "balanced", "balanced": "model_E", "model_E": "model_G", "model_G": "model_E"}
    d_m_map = {}
    for act, partner in disagree_partner.items():
        d_m_map[act] = compute_realspace_h_mae(preds[act].H_R, preds[partner].H_R, ref.S_R)["H_MAE_aligned_meV"]

    rows = []
    details = {}
    for act in ACTIONS:
        ts = time.perf_counter()
        pred = preds[act]
        hmae = compute_realspace_h_mae(ref.H_R, pred.H_R, ref.S_R)
        eps_pred = np.empty((n_k, n_ao), dtype=np.float64)
        for ik in range(n_k):
            H_pk = assemble_bloch_matrix(pred.H_R, kpts[ik], n_ao)
            A_pk = orthogonalize_hamiltonian(H_pk, S_inv_halves[ik])
            eps_pred[ik] = la.eigvalsh(A_pk)
        mu_pred = solve_fermi_level(eps_pred, weights, n_elec, smearing_eV=SMEARING, spinful=ref.spinful)
        e_pred = eps_pred - mu_pred
        nf = compute_near_fermi_energy_metrics(e_ref, e_pred, weights, window_eV=WINDOW, tolerance_meV=TOL_MEV)
        solver_ms = 1000.0 * (time.perf_counter() - ts)
        model_ms = float(model_ms_map[act])
        edge_err = max(nf["vbm_error_meV"], nf["cbm_error_meV"])

        row = {
            "structure_id": sid,
            "parent_id": pid,
            "split": split,
            "material": "MoS2",
            "domain": "P0_MoS2",
            "model_hash": model_hash_map[act],
            "seed": 0,
            "action": act,
            "K": 1,
            "prefix_len": 0,
            "n_orb": n_ao,
            "kmesh": "2x2x1",
            "smearing_eV": SMEARING,
            "cond_S_max": cond_max,
            "H_MAE_raw_meV": hmae["H_MAE_raw_meV"],
            "H_MAE_aligned_meV": hmae["H_MAE_aligned_meV"],
            "E_W_meV": nf["E_W_meV"],  # NaN for gapped MoS2 (reported honestly per §3.3)
            "E95_meV": nf["E95_meV"],
            "rank_delta": nf["rank_delta"],
            "projector_error": float("nan"),
            "occupation_mismatch": nf["occupation_mismatch"],
            "D_M": d_m_map[act],
            "D_PP": float("nan"),
            "D_PQ": float("nan"),
            "geometry_ms": 0.0,
            "model_ms": model_ms,
            "probe_ms": 0.0,
            "solver_ms": solver_ms,
            "total_ms": model_ms + solver_ms,
            "peak_GiB": 0.0,
            "accept": bool(edge_err <= TOL_MEV),
            "fallback": bool(edge_err > TOL_MEV),
            "dft_core_hours": 0.0,
            "failure_reason": "",
        }
        rows.append(row)
        details[f"{sid}__{act}__K1__s0"] = {
            "row": row,
            "n_atoms": int(mrow["atoms_quantity"]),
            "details": {
                "lambda_min_S": lmin_global,
                "mu_ref_eV": mu_ref,
                "mu_pred_eV": mu_pred,
                "realspace_h_mae": hmae,
                "near_fermi": nf,
            },
        }
    return sid, rows, details

def main():
    t_start = time.perf_counter()
    split_doc = json.loads((BASE / "manifests/mos2_p0/split.json").read_text())
    allowed = set(split_doc["splits"]["router_dev"]) | set(split_doc["splits"]["calibration"])
    assert not (allowed & set(split_doc["splits"]["locked_test"])), "locked_test leak!"

    with (BASE / "manifests/mos2_p0/manifest.csv").open() as f:
        mrows = [dict(r) for r in csv.DictReader(f) if r["structure_id"] in allowed]
    assert len(mrows) == 100, f"Expected 100 dev+cal rows, got {len(mrows)}"

    model_ms_map, model_hash_map = {}, {}
    for act in ACTIONS:
        im = json.loads((RUNS / "infer" / f"{act}_K1_s0_shard00of01" / "infer_meta.json").read_text())
        model_ms_map[act] = float(im["mean_model_ms_per_structure"])
        model_hash_map[act] = str(im["model_hash"])

    tasks = [(r, model_ms_map, model_hash_map) for r in mrows]
    all_rows, all_details = [], {}
    workers = min(8, os.cpu_count() or 8)
    print(f"Starting parallel FP64 eval of 100 MoS2 x 4 models (400 pairs) with {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (sid, rlist, dmap) in enumerate(ex.map(eval_one_structure, tasks), start=1):
            all_rows.extend(rlist)
            all_details.update(dmap)
            if i % 20 == 0 or i == len(tasks):
                print(f"  done {i}/{len(tasks)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    for act in ACTIONS:
        ar = [r for r in all_rows if r["action"] == act]
        write_results_csv(ar, RUNS / f"results_{act}.csv")
    write_results_csv(all_rows, RUNS / "results_all.csv")
    (RUNS / "results_all.details.json").write_text(json.dumps({"entries": all_details}, indent=2, default=str) + "\n")
    print(f"ALL DONE in {time.perf_counter()-t_start:.1f}s -> {RUNS}/results_all.csv ({len(all_rows)} rows)", flush=True)

if __name__ == "__main__":
    main()
