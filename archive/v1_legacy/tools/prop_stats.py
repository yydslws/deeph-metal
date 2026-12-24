#!/usr/bin/env python
"""Line A statistics (T41-T44) from score/label json files. Writes CSV tables and a json summary."""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
src, out, struct = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()); out.mkdir(parents=True, exist_ok=True)
J = lambda n: json.loads((src / n).read_text())
S = {r["sid"]: r for r in J("score.json")}; L = {r["sid"]: r for r in J("label0.json") + J("label1.json")}; sym = {r["sid"]: r for r in struct}
T = ["E_W", "E_occ", "E_sub", "E_pop", "E_DOS"]; VAL = dict(E_W="valid_energy", E_occ="valid_occ", E_sub="valid_sub", E_pop="valid_pop", E_DOS="valid_dos")
SC = ["C1", "C2", "C3", "U_resp"]; EX = ["U_resp_a", "U_nodmu"]; DIR = dict(E_W="dE_W", E_occ="dE_occ", E_sub="dE_sub", E_pop="dE_pop", E_DOS="dE_DOS")
COMP = ["H_MAE", "R_all", "R_PP", "R_PQ", "R_QQ", "R_intra", "R_inter"]; DOM = ["gen", "real", "chiral"]; B = 2000
def rho(x, y):
    a, b = rankdata(x), rankdata(y); a, b = a - a.mean(), b - b.mean(); d = np.sqrt((a @ a) * (b @ b)); return float(a @ b / d) if d else float("nan")
def half(s, e): o = np.argsort(s, kind="stable"); return float(e[o[: len(o) // 2]].mean() / e.mean())
def sub(d, t): return [k for k in sorted(L) if L[k]["domain"] == d and L[k]["valid_energy"] and L[k][VAL[t]]]   # metals only, one population for all five labels
def boot(xs, y, seed):
    r = np.random.default_rng(seed); n = len(y); R = np.array([[rho(x[i], y[i]) for x in xs] for i in r.integers(0, n, (B, n))]); return R
res = dict(n={d: len(sub(d, "E_W")) for d in DOM}, risk={}, prop={}, pairs=[])
rk, pm = [], []
for d in DOM:
    for t in T:
        k0 = sub(d, t); names = SC + EX + [DIR[t]]; k = [i for i in k0 if all(np.isfinite(S[i][s]) for s in names)]   # both predictions gapped -> no score; dropped for every score alike
        res.setdefault("dropped", {})[f"{d}/{t}"] = len(k0) - len(k); y = np.array([L[i][t] for i in k]); X = [np.array([S[i][s] for i in k], float) for s in names]
        R = boot(X, y, 20261224); p = [rho(x, y) for x in X]
        for j, s in enumerate(names):
            lo, hi = np.nanpercentile(R[:, j], [2.5, 97.5]); rk.append(dict(domain=d, target=t, score="direct" if j == len(names) - 1 else s, n=len(k), rho=p[j], lo=lo, hi=hi, half_ratio=half(X[j], y)))
        for a, b in (("C3", "C1"), ("C3", "C2"), ("C3", DIR[t]), ("U_resp", "C3"), ("U_resp", "U_nodmu"), ("U_resp_a", "U_resp")):
            if a == "C3" and b == "dE_occ": continue
            q = R[:, names.index(a)] - R[:, names.index(b)]; lo, hi = np.percentile(q, [2.5, 97.5]); pv = max(2 * min((q <= 0).mean(), (q >= 0).mean()), 1 / B)
            res["pairs"].append(dict(domain=d, target=t, a=a, b="direct" if b == DIR[t] else b, diff=p[names.index(a)] - p[names.index(b)], lo=lo, hi=hi, p=pv))
        Z = [np.array([L[i][c] for i in k]) for c in COMP]; R = boot(Z, y, 1)
        for j, c in enumerate(COMP): lo, hi = np.percentile(R[:, j], [2.5, 97.5]); pm.append(dict(domain=d, target=t, component=c, n=len(k), rho=rho(Z[j], y), lo=lo, hi=hi))
for fam in {(q["a"], q["b"]) for q in res["pairs"]}:   # Holm within one comparison across 15 cells
    f = sorted((q for q in res["pairs"] if (q["a"], q["b"]) == fam), key=lambda q: q["p"]); m = 0
    for i, q in enumerate(f): m = max(m, min(1, (len(f) - i) * q["p"])); q["holm"] = m
# C2 in crystals without a symmetry that maps A onto B
fair = [k for k in sorted(L) if L[k]["domain"] == "chiral" and L[k]["valid_energy"]]
res["targets_corr"] = {d: [[rho([L[k][a] for k in sub(d, "E_W")], [L[k][b] for k in sub(d, "E_W")]) for b in T] for a in T] for d in DOM}
res["dist"] = {d: {t: [float(v) for v in np.percentile([L[k][t] for k in sub(d, "E_W")], [50, 90])] for t in T + COMP + ["resp_rel_err", "window_count_diff"]} for d in DOM}
res["first_order"] = {d: dict(median=float(np.median([L[k]["resp_rel_err"] for k in sub(d, "E_W")])), within20=float(np.mean([L[k]["resp_rel_err"] < .2 for k in sub(d, "E_W")])), rank_true=rho([L[k]["resp_true"] for k in sub(d, "E_W")], [L[k]["E_occ"] for k in sub(d, "E_W")])) for d in DOM}
M = {}
for d in DOM:
    for k in sub(d, "E_W"):
        for m in L[k]["mech"]: M.setdefault((d, m["kind"], m["amp"] if "@" not in m["kind"] else "10meV"), []).append(m)
mech = [dict(domain=d, kind=k, amp=a, n=len(v), **{t: float(np.median([m[t] for m in v])) for t in T + ["resp", "norm_meV"]}, rel=float(np.nanmedian([m["rel"] for m in v]))) for (d, k, a), v in M.items()]
sens = []
for tag in ("tau0.025", "tau0.1", "win0.1", "win0.5", "mesh1.5"):
    s2, l2 = ({r["sid"]: r for r in J(f"{x}_{tag}.json")} for x in ("score", "label"))
    for t in T:
        k = [i for i in sorted(l2) if l2[i][VAL[t]] and L[i][VAL[t]] and l2[i]["valid_energy"] and L[i]["valid_energy"]]
        sens.append(dict(setting=tag, target=t, n=len(k), median_ratio=float(np.median([l2[i][t] / L[i][t] for i in k])), rank_vs_main=rho([l2[i][t] for i in k], [L[i][t] for i in k]), C3_rho=rho([s2[i]["C3"] for i in k], [l2[i][t] for i in k]), C3_rho_main=rho([S[i]["C3"] for i in k], [L[i][t] for i in k])))
for n, rows in (("risk_matrix", rk), ("propagation_matrix", pm), ("paired_differences", res["pairs"]), ("mechanism", mech), ("sensitivity", sens)):
    with open(out / f"{n}.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows([{a: (f"{b:.6g}" if isinstance(b, float) else b) for a, b in r.items()} for r in rows])
(out / "summary_A.json").write_text(json.dumps(res, indent=1)); g = lambda x: f"{x:6.2f}"
print("n", res["n"], "dropped", res["dropped"], "first order", json.dumps(res["first_order"]))
for d in DOM:
    print("\nRISK", d, *(SC + EX + ["direct"])); [print(f"{t:6s}", *(g(r["rho"]) for r in rk if r["domain"] == d and r["target"] == t), "| half", *(g(r["half_ratio"]) for r in rk if r["domain"] == d and r["target"] == t)) for t in T]
    print("PROP", d, *COMP); [print(f"{t:6s}", *(g(r["rho"]) for r in pm if r["domain"] == d and r["target"] == t)) for t in T]
    print("dist", {k: [round(x, 5) for x in v] for k, v in res["dist"][d].items()}); print("corr", *[" ".join(map(g, r)) + ";" for r in res["targets_corr"][d]])
print("\nPAIRS"); [print(q["domain"], q["target"], q["a"], "-", q["b"], g(q["diff"]), f"[{q['lo']:.2f},{q['hi']:.2f}] holm {q['holm']:.3f}") for q in res["pairs"] if q["a"] == "C3" or q["holm"] < .05]
print("\nMECH"); [print(m["domain"], m["kind"], m["amp"], *(f"{t}={m[t]:.4g}" for t in T + ["resp"]), f"rel={m['rel']:.3f}") for m in mech if m["domain"] == "real"]
print("\nSENS"); [print(*(f"{v:.3f}" if isinstance(v, float) else v for v in r.values())) for r in sens]
