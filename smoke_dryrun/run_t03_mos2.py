import csv, json, time
from pathlib import Path
import numpy as np
from deeph_metal.physics.io import load_deeph_structure, check_hermiticity
from deeph_metal.physics.spectral import (
    assemble_bloch_matrix,
    generate_kmesh,
    solve_generalized_eigen,
    solve_fermi_level,
    infer_electron_count_from_fermi,
)

manifest_p = Path("/data/run01/sczd420/work/LiWensheng/deeph-metal/manifests/mos2_p0/manifest.csv")
dft_root = Path("/data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft")

with manifest_p.open() as f:
    rows = [r for r in csv.DictReader(f) if r["split"] == "router_dev"][:5]

results = []
for row in rows:
    t0 = time.perf_counter()
    sdir = dft_root / row["source_relpath"]
    st = load_deeph_structure(sdir)
    h_rep = check_hermiticity(st.H_R)
    s_rep = check_hermiticity(st.S_R)

    ef_ref = float(st.fermi_energy_eV)
    n_occ = float(row["n_electrons"])  # 650 -> 325 doubly occupied bands
    n_occ_bands = int(round(n_occ / 2.0))

    # 2x2x1 mesh on 5x5 supercell = 10x10x1 primitive BZ (4 k-points, 1125x1125 FP64)
    kpts, kw = generate_kmesh((2, 2, 1))
    evals_list = []
    lmin_all = float("inf")
    kmax_all = 0.0
    gauge_err = 0.0
    for idx, k in enumerate(kpts):
        Hk = assemble_bloch_matrix(st.H_R, k, st.n_ao, enforce_hermitian=True)
        Sk = assemble_bloch_matrix(st.S_R, k, st.n_ao, enforce_hermitian=True)
        ev, _, cinfo = solve_generalized_eigen(Hk, Sk, eigvals_only=True)
        evals_list.append(ev)
        lmin_all = min(lmin_all, cinfo.lambda_min)
        kmax_all = max(kmax_all, cinfo.cond)
        if idx == 0:
            c_shift = 2.5
            ev_s, _, _ = solve_generalized_eigen(Hk + c_shift * Sk, Sk, eigvals_only=True)
            gauge_err = float(np.max(np.abs((ev_s - c_shift) - ev)))

    evals = np.stack(evals_list, axis=0)
    vbm = float(np.max(evals[:, n_occ_bands - 1]))
    cbm = float(np.min(evals[:, n_occ_bands]))
    gap_eV = cbm - vbm
    n_at_ef = float(infer_electron_count_from_fermi(evals, kw, ef_ref, smearing_eV=0.02585199, spinful=st.spinful))
    mu_solved = float(solve_fermi_level(evals, kw, n_occ, smearing_eV=0.02585199, spinful=st.spinful))

    results.append({
        "structure_id": row["structure_id"],
        "n_atoms": int(row["atoms_quantity"]),
        "n_ao": st.n_ao,
        "h_herm_max_abs_eV": h_rep.max_residual,
        "s_herm_max_abs": s_rep.max_residual,
        "lambda_min_S": lmin_all,
        "cond_max_S": kmax_all,
        "n_electrons": n_occ,
        "n_inferred_at_ef": round(n_at_ef, 6),
        "fermi_ref_eV": round(ef_ref, 6),
        "mu_solved_eV": round(mu_solved, 6),
        "vbm_eV": round(vbm, 6),
        "cbm_eV": round(cbm, 6),
        "band_gap_eV": round(gap_eV, 6),
        "ef_inside_gap": bool(vbm <= ef_ref <= cbm),
        "gauge_max_err_eV": gauge_err,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    })

out_p = Path("/data/run01/sczd420/work/LiWensheng/deeph-metal/smoke_dryrun/t03_mos2.json")
out_p.write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
