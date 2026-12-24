#!/usr/bin/env python
"""T57-T59 statistics.  pq_stats.py OUTDIR PREFIX [PREFIX ...]  (PREFIX_rows.json and PREFIX_num.json from run_pq.py merge)

Unit = parent: configurations are averaged first, parents equally weighted. Bootstrap 10000 over parents.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
P5 = ("E_occ", "E_W", "E_sub", "E_pop", "E_DOS"); ALL = "PP+PQ+QQ"; DROP = {"PP": "PQ+QQ", "PQ": "PP+QQ", "QQ": "PP+PQ"}


def boot(v, f=lambda m: m, n=10000, seed=20261224):   # v (parents, cols)
    v = np.asarray(v, float); i = np.random.default_rng(seed).integers(0, len(v), (n, len(v))); s = np.array([f(m) for m in v[i].mean(1)]); return np.percentile(s, [2.5, 97.5], axis=0)


def table(rows, num):
    """domain -> variant -> structure -> dict"""
    T = {}
    for r in rows:
        d = T.setdefault(r["domain"], {}).setdefault(r["variant"], {}).setdefault(r["structure"], dict(parent=r["parent"], combo={}, random=[], dose={}, equal_norm={}, inject={}, pq_part={}))
        if r["exp"] == "random": d["random"].append(r)
        elif r["exp"] == "inject": d["inject"].setdefault(r["mask"], []).append(r["E_occ"])
        else: d[r["exp"]][r["mask"]] = r
    return T, {n["structure"]: n for n in num}


def by_parent(S, f):   # f(structure dict) -> list or None
    g = {}
    for s in S.values():
        x = f(s)
        if x is not None and np.all(np.isfinite(x)): g.setdefault(s["parent"], []).append(x)
    return np.array([np.mean(v, 0) for _, v in sorted(g.items())], float)


def wcsv(p, rows):
    k = list(dict.fromkeys(x for r in rows for x in r))
    with open(p, "w", newline="") as f: w = csv.DictWriter(f, k); w.writeheader(); w.writerows([{a: (f"{b:.6g}" if isinstance(b, float) else b) for a, b in r.items()} for r in rows])


def main(out, prefixes):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rows, num = [], []
    for p in prefixes: rows += json.loads(Path(p + "_rows.json").read_text()); num += json.loads(Path(p + "_num.json").read_text())
    T, N = table(rows, num); has = {(d, k) for d, V in T.items() for k, s in V.get("main", {}).items() if s["random"]}; T = {d: {v: {k: s for k, s in S.items() if (d, k) in has} for v, S in V.items()} for d, V in T.items()}   # structures without near states are not metals here
    eff, ctl, sen = [], [], []; G = {}
    for dom, V in T.items():
        for var, S in V.items():
            for q in P5:
                for b in ("PP", "PQ", "QQ"):
                    f = lambda s: [s["combo"][ALL][q], s["combo"][ALL][q] - s["combo"][DROP[b]][q]] if ALL in s["combo"] else None
                    v = by_parent(S, f)
                    if not len(v): continue
                    d = np.array([x for x in (f(s) for s in S.values()) if x is not None and np.isfinite(x).all()]); m = v.mean(0); lo, hi = boot(v, lambda m: m[1] / m[0]); keep = lambda b: [s["combo"][DROP[b]][q] for s in S.values() if np.isfinite(s["combo"][DROP[b]][q])]
                    r = dict(domain=dom, variant=var, property=q, block=b, n_struct=len(d), n_parent=len(v), mean_error=m[0], gain=m[1], rel_gain=m[1] / m[0], lo=lo, hi=hi, worse_rate=float((d[:, 1] < 0).mean()), median_struct_rel=float(np.median(d[:, 1] / d[:, 0])), p95_before=float(np.percentile(d[:, 0], 95)), p95_after=float(np.percentile(keep(b), 95)))
                    if var in ("main", "gauge_mu"):
                        import itertools
                        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from deeph_metal.propagation.intervene import COMBOS, shapley
                        r["shapley_rel"] = float(np.mean(by_parent(S, lambda s: [shapley({k: s["combo"]["+".join(k) or "none"][q] for k in COMBOS})[b]])) / m[0])
                    (eff if var in ("main", "gauge_mu") else sen).append(r)
            for q in ("E_occ", "E_W"):
                v = by_parent(S, lambda s: [s["combo"][ALL][q], s["combo"][ALL][q] - s["combo"]["PP+QQ"][q], s["combo"][ALL][q] - np.mean([x[q] for x in s["random"]])] if s["random"] else None)
                if not len(v): continue
                m = v.mean(0); lo, hi = boot(v, lambda m: m[1] - m[2]); rl, rh = boot(v, lambda m: (m[1] - m[2]) / m[0]); ctl.append(dict(domain=dom, variant=var, test="PQ minus random repair", property=q, n_parent=len(v), mean_error=m[0], PQ_gain=m[1], random_gain=m[2], excess=m[1] - m[2], lo=lo, hi=hi, rel_excess=(m[1] - m[2]) / m[0], rel_lo=rl, rel_hi=rh, parents_positive=int((v[:, 1] > v[:, 2]).sum())))
                if q == "E_occ": G[dom, var] = ctl[-1] | dict(rel_PQ=m[1] / m[0])
            if var not in ("main", "gauge_mu"): continue
            for b in ("PP", "PQ", "QQ"):
                v = by_parent(S, lambda s: [s["combo"][ALL]["E_occ"], s["combo"][ALL]["E_occ"] - s["equal_norm"][b]["E_occ"], s["equal_norm"][b]["removed_meV"]] if b in s["equal_norm"] else None)
                if len(v): m = v.mean(0); lo, hi = boot(v, lambda m: m[1] / m[0]); ctl.append(dict(domain=dom, variant=var, test=f"equal-norm repair {b}", property="E_occ", n_parent=len(v), mean_error=m[0], gain=m[1], rel_gain=m[1] / m[0], lo=lo, hi=hi, removed_meV=m[2]))
                for d in (.25, .5, .75, 1.):
                    v = by_parent(S, lambda s: [s["combo"][ALL]["E_occ"], s["combo"][ALL]["E_occ"] - (s["dose"].get(f"{b}:{d}") if d < 1 else s["combo"][DROP[b]])["E_occ"]] if (d == 1 or f"{b}:{d}" in s["dose"]) else None)
                    if len(v): m = v.mean(0); ctl.append(dict(domain=dom, variant=var, test=f"dose {b} {d}", property="E_occ", n_parent=len(v), mean_error=m[0], gain=m[1], rel_gain=m[1] / m[0]))
                v = by_parent(S, lambda s: [np.mean(s["inject"][b])] if b in s["inject"] else None)
                if len(v): ctl.append(dict(domain=dom, variant=var, test=f"inject {b} 10 meV/orbital", property="E_occ", n_parent=len(v), gain=float(v.mean())))
            for nm in sorted({k for s in S.values() for k in s["pq_part"]}):
                v = by_parent(S, lambda s: [s["combo"][ALL]["E_occ"], s["combo"][ALL]["E_occ"] - s["pq_part"][nm]["E_occ"] if nm in s["pq_part"] else 0., s["pq_part"][nm]["removed_meV"] if nm in s["pq_part"] else 0.]); m = v.mean(0); ctl.append(dict(domain=dom, variant=var, test=f"remove PQ part {nm}", property="E_occ", n_parent=len(v), mean_error=m[0], gain=m[1], rel_gain=m[1] / m[0], removed_meV=m[2]))
    wcsv(out / "effects.csv", eff); wcsv(out / "controls.csv", ctl); wcsv(out / "sensitivity.csv", sen); keys = ("split_err", "herm_err", "norm_err", "ne_err", "keepall_diff_E_W", "keepall_diff_E_occ", "keepall_diff_E_sub", "keepall_diff_E_pop", "keepall_diff_E_DOS", "floor_E_W", "floor_E_occ", "floor_E_sub", "floor_E_pop", "floor_E_DOS", "shapley_err_E_occ", "shapley_err_E_W")
    wcsv(out / "numerics_per_structure.csv", num); wcsv(out / "numerics.csv", [dict(domain=d, n_struct=len(q), n_valid=len(T[d]["main"]) if "main" in T.get(d, {}) else 0, **{"max_" + k: float(np.nanmax([x[k] for x in q])) for k in keys}, **{"mean_" + k: float(np.mean([x[k] for x in q])) for k in ("R_PP", "R_PQ", "R_QQ", "near_per_k")}) for d in T for q in [[x for x in num if x["domain"] == d and "split_err" in x]]])
    (out / "combo_mean.json").write_text(json.dumps({d: {v: {m: float(by_parent(V[v], lambda s: [s["combo"][m]["E_occ"]]).mean()) for m in ("none", "PP", "PQ", "QQ", "PP+PQ", "PP+QQ", "PQ+QQ", ALL)} for v in V if v in ("main", "gauge_mu")} for d, V in T.items()}))
    sh = {(r["domain"], r["block"]): r for r in eff if r["variant"] == "main" and r["property"] == "E_occ"}; M = [d for d in ("Al", "Nb") if (d, "main") in G]
    if len(M) == 2:
        g = dict(excess_ci_positive={d: [G[d, "main"]["lo"], G[d, "main"]["hi"]] for d in M}, rel_gain={d: G[d, "main"]["rel_PQ"] for d in M}, window_sign={d: {w: G[d, w]["excess"] for w in ("win0.1", "main", "win0.5")} for d in M}, shapley_vs_direct={d: [sh[d, "PQ"]["rel_gain"], sh[d, "PQ"]["shapley_rel"]] for d in M})
        g["mean_rel_gain"] = float(np.mean(list(g["rel_gain"].values()))); ok = dict(excess=all(v[0] > 0 for v in g["excess_ci_positive"].values()), rel10=g["mean_rel_gain"] >= .1, window=all(min(x.values()) > 0 or max(x.values()) < 0 for x in g["window_sign"].values()), sign=all(a * b > 0 for a, b in g["shapley_vs_direct"].values())); g["checks"], g["release_T60_T61"] = ok, all(ok.values())
        (out / "gate_t59.json").write_text(json.dumps(g, indent=1)); print(json.dumps(g, indent=1))
    try:
        import pandas as pd; pd.DataFrame(rows).to_parquet(out / "interventions.parquet")
    except ImportError: print("no pyarrow; parquet skipped")
    for r in eff:
        if r["property"] == "E_occ": print(r["domain"], r["variant"], r["block"], f"n={r['n_parent']} rel {100*r['rel_gain']:+.1f}% [{100*r['lo']:+.1f},{100*r['hi']:+.1f}] shapley {100*r['shapley_rel']:+.1f}% worse {r['worse_rate']:.2f} medstruct {100*r['median_struct_rel']:+.1f}%")
    for (d, v), g in G.items(): print(d, v, f"PQ {100*g['rel_PQ']:.1f}% excess over random {100*g['rel_excess']:+.1f}% [{100*g['rel_lo']:+.1f},{100*g['rel_hi']:+.1f}]")


if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
