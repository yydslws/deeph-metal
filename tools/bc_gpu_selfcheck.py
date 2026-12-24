#!/usr/bin/env python3
"""`make`: CPU FP64 reference for synthetic metals (public). `check`: recompute on the GPU and compare.
`history DOMAIN`: compare aggregate deviations of GPU features with the frozen history table (kappa, D_M, predicted DOS)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
REF = ROOT / "tests/data_bc_gpu_reference.json"
CASES = [(0, 3, (0, 1), (4, 4, 2)), (7, 6, (0, 0, 1, 1, 2), (4, 4, 4)), (11, 12, (0, 0, 1, 1, 2), (3, 3, 2))]


def build(seed, na, ls, mesh):
    from deeph_metal.models.train import make_synthetic_metal_structure
    from deeph_metal.physics.spectral import generate_kmesh
    st = make_synthetic_metal_structure(seed=seed, n_atoms=na, orbitals_per_atom=ls)
    # weak hopping/overlap noise so that larger synthetic S stays positive definite
    g = 8.0 / max(st.n_ao, 8)
    dense = lambda d: {r: np.asarray(x.todense()) for r, x in d.items()}  # noqa: E731
    H, S = dense(st.H_R), dense(st.S_R)
    eye = np.eye(st.n_ao)
    S = {r: (eye + g * (x - eye) if r == (0, 0, 0) else g * x) for r, x in S.items()}
    rng, out = np.random.default_rng(seed), {}
    p = {r: rng.standard_normal((st.n_ao, st.n_ao)) for r in H}
    for m, a in (("a", 0.002), ("b", 0.005)):
        out[m] = {r: H[r] + 0.5 * a * (p[r] + p[tuple(-x for x in r)].T) for r in H}
    kp, w = generate_kmesh(mesh)
    return out, S, kp, w, st.n_electrons


def main():
    mode = sys.argv[1]
    if mode == "make":
        from deeph_metal.physics.pair_response import SCORE_NAMES, score_realspace_pair
        ref = []
        for c in CASES:
            H, S, kp, w, ne = build(*c)
            rr = score_realspace_pair(H["a"], H["b"], S, kp, w, ne, taus_eV=(0.05, 0.025, 0.1))
            ref.append([{k: r[k] for k in (*SCORE_NAMES, "score_valid", "cond_S_max", "n_orb", "dmu_exact_meV")} for r in rr])
        REF.write_text(json.dumps(ref))
        print([(r[0]["n_orb"], r[0]["score_valid"], round(r[0]["U_resp"], 5), round(r[0]["U_exact"], 5)) for r in ref])
    elif mode == "check":
        import jax
        from deeph_metal.physics.pair_response_gpu import score_models_gpu
        assert jax.default_backend() == "gpu" or "--allow-cpu" in sys.argv, "no GPU"
        worst = 0.0
        for c, ref in zip(CASES, json.loads(REF.read_text())):
            H, S, kp, w, ne = build(*c)
            for r, g in zip(ref, score_models_gpu(H, S, kp, w, ne, [("a", "b")], taus_eV=(0.05, 0.025, 0.1), repeat=1)):
                assert r["score_valid"] == g["score_valid"]
                worst = max([worst] + [abs(g[k] - v) / max(abs(v), 1e-9) for k, v in r.items() if k != "score_valid" and np.isfinite(v)])
        print(f"synthetic reference: max relative deviation {worst:.2e}")
        sys.exit(worst > 1e-6)
    else:
        import csv
        import run_bc
        cfg = run_bc.cfg_load(ROOT / "configs/bc_v1.yaml")
        dom, tag = sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""
        h = {r["sid"]: r for r in run_bc.load_history(cfg["domains"][dom])}
        rows = [r for r in csv.DictReader(open(ROOT / f"runs/bc_v1/{dom}/pair_features{tag}.csv")) if abs(float(r["tau_eV"]) - 0.05) < 1e-9]
        q = {"kappa": ("cond_S_max", "cond"), "predicted_DOS": ("dos_gauss50_a", "dos_pred")}
        print(dom, "rows", len(rows), "valid", sum(r["score_valid"] == "True" for r in rows))
        for nm, (a, b) in q.items():
            d = [abs(float(r[a]) - h[r["structure_id"]][b]) / max(abs(h[r["structure_id"]][b]), 1e-3) for r in rows if r.get(a)]
            print(f"  {nm}: n={len(d)} median_rel={np.median(d):.1e} max_rel={max(d):.1e}")
        for aux, b in (("lbase", "D_lbase"), ("d128", "D_d128")):
            d = [abs(float(r["D_pair_H_meV"]) - h[r["structure_id"]][b]) for r in rows if r["model_b"] == aux and r.get("D_pair_H_meV")]
            print(f"  D_M prefix-{aux}: n={len(d)} max_abs_dev={max(d):.1e} meV")


if __name__ == "__main__":
    main()
