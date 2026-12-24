#!/usr/bin/env python
"""T41/T43/T44 extras: controlled (partial) rank correlations, continuous risk-coverage area, symmetry strata, tails."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
src = Path(sys.argv[1]); struct = {r["sid"]: r for r in json.loads(Path(sys.argv[2]).read_text())}; J = lambda n: json.loads((src / n).read_text())
S = {r["sid"]: r for r in J("score.json")}; L = {r["sid"]: r for r in J("label0.json") + J("label1.json")}; T = ["E_W", "E_occ", "E_sub", "E_pop", "E_DOS"]
ok = lambda d: [k for k in sorted(L) if L[k]["domain"] == d and L[k]["valid_energy"] and all(np.isfinite(S[k][x]) for x in ("C1", "C2", "C3", "dE_sub"))]
g = lambda k, f: np.array([L[i][f] for i in k], float)
def partial(x, y, Z):
    R = lambda v: rankdata(v) - (len(v) + 1) / 2; Z = np.column_stack([R(z) for z in Z]); r = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]; a, b = r(R(x)), r(R(y)); return float(a @ b / np.sqrt((a @ a) * (b @ b)))
rho = lambda x, y: partial(x, y, [np.arange(len(x)) * 0])
def aurc(s, e): o = np.argsort(s, kind="stable"); return float((np.cumsum(e[o]) / np.arange(1, len(e) + 1)).mean() / e.mean())
out = {"partial": {}, "aurc": {}, "strata": {}, "tail": {}}
for d in ("gen", "real", "chiral"):
    k = ok(d); base = [g(k, "R_all"), g(k, "n_orb"), g(k, "natoms"), g(k, "cond"), g(k, "kmesh")]
    out["partial"][d] = {t: {c: partial(g(k, c), g(k, t), base) for c in ("H_MAE", "R_PP", "R_PQ", "R_intra", "R_inter", "median_gap_meV")} for t in T}
    out["partial"][d]["scores"] = {t: {c: partial(np.array([S[i][c] for i in k]), g(k, t), base[1:]) for c in ("C1", "C3")} for t in T}
    D = dict(E_W="dE_W", E_occ="dE_occ", E_sub="dE_sub", E_pop="dE_pop", E_DOS="dE_DOS")
    out["aurc"][d] = {t: {**{c: aurc(np.array([S[i][c] for i in k]), g(k, t)) for c in ("C1", "C2", "C3", "U_resp", "U_resp_a", "U_nodmu")}, "direct": aurc(np.array([S[i][D[t]] for i in k]), g(k, t)), "oracle": aurc(g(k, t), g(k, t)), "random": 1.0} for t in T}
    r = g(k, "resp_rel_err"); q = np.argsort(g(k, "E_W")); n = len(k) // 3
    out["tail"][d] = dict(rel_err_by_E_W_tercile=[float(np.median(r[q[i * n:(i + 1) * n if i < 2 else None]])) for i in range(3)], over20=float((r > .2).mean()), E_W_median_over20=float(np.median(g(k, "E_W")[r > .2])) if (r > .2).any() else None, E_W_median_under20=float(np.median(g(k, "E_W")[r <= .2])))
k = ok("real"); sy = np.array([struct[i]["sym"] for i in k]) if "sym" in struct[k[0]] else None; print("sym values", {str(v): int((sy == v).sum()) for v in np.unique(sy)})
for v in np.unique(sy):
    q = [i for i, m in zip(k, sy == v) if m]
    if len(q) >= 15: out["strata"][str(v)] = dict(n=len(q), **{t: {c: rho(np.array([S[i][c] for i in q]), g(q, t)) for c in ("C1", "C2", "C3")} for t in T})
(src / "out" / "summary_A2.json").write_text(json.dumps(out, indent=1)); f = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
for a, x in out.items():
    print("\n#", a)
    for d, y in x.items():
        for t, z in y.items(): print(d, t, {c: f(v) for c, v in z.items()} if isinstance(z, dict) else ([f(i) for i in z] if isinstance(z, list) else f(z)))
