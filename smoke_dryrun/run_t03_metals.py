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
    compute_overlap_inv_sqrt,
    orthogonalize_hamiltonian,
    compute_kpoint_subspace_metrics,
)

manifest_p = Path("/share/lws/projects/deeph-metal/manifests/mp12k_metals/manifest.csv")
dft_root = Path("/small_file/home/deeph/data/MP-60k/dft")

with manifest_p.open() as f:
    rows = [r for r in csv.DictReader(f) if r["split"] == "router_dev"]

simples = sorted([r for r in rows if r["metal_class"] == "simple_metal"], key=lambda r: (int(r["orbits_quantity"]), r["structure_id"]))
dbands = sorted([r for r in rows if r["metal_class"] == "d_band_metal"], key=lambda r: (int(r["orbits_quantity"]), r["structure_id"]))

# Pick 3 distinct simple metals + 2 distinct d-band metals from router_dev
selected = []
seen_mat = set()
for pool, need in ((simples, 3), (dbands, 2)):
    got = 0
    for r in pool:
        if r["material"] in seen_mat:
            continue
        selected.append(r)
        seen_mat.add(r["material"])
        got += 1
        if got >= need:
            break

results = []
for row in selected:
    t0 = time.perf_counter()
    sdir = dft_root / row["source_relpath"]
    st = load_deeph_structure(sdir)
    h_rep = check_hermiticity(st.H_R)
    s_rep = check_hermiticity(st.S_R)

    ef_ref = float(st.fermi_energy_eV)
    n_prim = float(row["n_electrons"])
    n_cands = json.loads(row["n_electrons_candidates"])

    mesh_results = {}
    gauge_err_max = 0.0
    rot_proj_err_max = 0.0
    lmin_all = float("inf")
    kmax_all = 0.0

    for grid in ((6, 6, 6), (10, 10, 10), (14, 14, 14)):
        kpts, kw = generate_kmesh(grid)
        evals_list = []
        for idx, k in enumerate(kpts):
            Hk = assemble_bloch_matrix(st.H_R, k, st.n_ao, enforce_hermitian=True)
            Sk = assemble_bloch_matrix(st.S_R, k, st.n_ao, enforce_hermitian=True)
            ev, _, cinfo = solve_generalized_eigen(Hk, Sk, eigvals_only=True)
            evals_list.append(ev)
            lmin_all = min(lmin_all, cinfo.lambda_min)
            kmax_all = max(kmax_all, cinfo.cond)

            # Gauge shift + unitary rotation test at k=0 on 6x6x6
            if grid == (6, 6, 6) and idx == 0:
                c_shift = 3.7
                ev_s, _, _ = solve_generalized_eigen(Hk + c_shift * Sk, Sk, eigvals_only=True)
                gauge_err_max = max(gauge_err_max, float(np.max(np.abs((ev_s - c_shift) - ev))))
                # Unitary rotation of occupied/near-Fermi subspace in orthogonalized basis
                S_half, S_inv_half, _ = compute_overlap_inv_sqrt(Sk)
                Ak = orthogonalize_hamiltonian(Hk, S_inv_half)
                ew_a, U = np.linalg.eigh(Ak)
                win = np.where(np.abs(ew_a - ef_ref) <= 2.0)[0]
                if len(win) == 0:
                    win = np.arange(min(4, st.n_ao))
                rng = np.random.default_rng(123)
                Q, _ = np.linalg.qr(rng.standard_normal((len(win), len(win))) + 1j * rng.standard_normal((len(win), len(win))))
                U_rot = U.copy()
                U_rot[:, win] = U[:, win] @ Q
                P1 = U[:, win] @ U[:, win].conj().T
                P2 = U_rot[:, win] @ U_rot[:, win].conj().T
                rot_proj_err_max = max(rot_proj_err_max, float(np.linalg.norm(P1 - P2, "fro")))

        evals = np.stack(evals_list, axis=0)
        # Check both 300 K OpenMX default (0.02585 eV) and 0.05 eV smearing
        by_smear = {}
        for tau in (0.02585199, 0.05):
            n_at_ef = float(infer_electron_count_from_fermi(evals, kw, ef_ref, smearing_eV=tau, spinful=st.spinful))
            cand_errs = {}
            for nc in n_cands:
                mu_nc = float(solve_fermi_level(evals, kw, nc, smearing_eV=tau, spinful=st.spinful))
                cand_errs[str(nc)] = round((mu_nc - ef_ref) * 1000.0, 4)  # meV
            by_smear[f"tau_{tau:.5f}"] = {
                "n_inferred_at_ef": round(n_at_ef, 6),
                "mu_minus_ef_meV_by_cand": cand_errs,
            }
        mesh_results[f"{grid[0]}x{grid[1]}x{grid[2]}"] = by_smear

    # Full gauge-shift invariance including mu solve on 6x6x6
    kpts6, kw6 = generate_kmesh((6, 6, 6))
    ev0 = np.stack([solve_generalized_eigen(assemble_bloch_matrix(st.H_R, k, st.n_ao, enforce_hermitian=True), assemble_bloch_matrix(st.S_R, k, st.n_ao, enforce_hermitian=True), eigvals_only=True)[0] for k in kpts6])
    c_shift = 3.7
    ev1 = np.stack([solve_generalized_eigen(assemble_bloch_matrix(st.H_R, k, st.n_ao, enforce_hermitian=True) + c_shift * assemble_bloch_matrix(st.S_R, k, st.n_ao, enforce_hermitian=True), assemble_bloch_matrix(st.S_R, k, st.n_ao, enforce_hermitian=True), eigvals_only=True)[0] for k in kpts6])
    mu0 = solve_fermi_level(ev0, kw6, n_prim, smearing_eV=0.05, spinful=st.spinful)
    mu1 = solve_fermi_level(ev1, kw6, n_prim, smearing_eV=0.05, spinful=st.spinful)
    rel_gauge_err = float(np.max(np.abs((ev1 - mu1) - (ev0 - mu0))))

    results.append({
        "structure_id": row["structure_id"],
        "formula": row["formula"],
        "metal_class": row["metal_class"],
        "n_atoms": int(row["atoms_quantity"]),
        "n_ao": st.n_ao,
        "h_herm_max_abs_eV": h_rep.max_residual,
        "s_herm_max_abs": s_rep.max_residual,
        "lambda_min_S": lmin_all,
        "cond_max_S": kmax_all,
        "fermi_ref_eV": ef_ref,
        "n_electrons_primary": n_prim,
        "n_electrons_candidates": n_cands,
        "gauge_rel_spectrum_max_err_eV": rel_gauge_err,
        "rot_projector_fro_err": rot_proj_err_max,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "meshes": mesh_results,
    })

out_p = Path("/share/lws/projects/deeph-metal/smoke_dryrun/t03_mp12k_metals.json")
out_p.write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
