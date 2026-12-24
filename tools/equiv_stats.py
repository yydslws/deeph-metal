"""Six-arm summary under reports/prop_v1/protocol_t50.md.  equiv_stats.py ROOT METAL[,METAL] OUTDIR [tag]"""
import csv, json, sys
from pathlib import Path
import numpy as np
K = ("E_occ", "E_W", "E_sub", "E_pop", "E_DOS", "H_MAE")


def parents(p):
    """parent -> metric means; one vote per parent"""
    g = {}
    for r in json.loads(Path(p).read_text()): g.setdefault(r["parent"], []).append([r[k] for k in K])
    return {q: np.nanmean(np.array(v, float), 0) for q, v in sorted(g.items(), key=lambda t: str(t[0]))}


def p95(p): return float(np.nanpercentile([r["E_W"] for r in json.loads(Path(p).read_text())], 95))


def guard(a, b):   # a no worse than b
    return a["E_W"] - b["E_W"] <= max(1, .05 * b["E_W"]) and a["p95"] - b["p95"] <= max(2, .1 * b["p95"])


def boot(a, b, n=10000):   # relative change of mean E_occ, parents paired
    a, b = (np.array([x["par"][q][0] for q in sorted(b["par"], key=str)]) for x in (a, b)); i = np.random.default_rng(0).integers(0, len(a), (n, len(a)))
    return np.percentile(a[i].mean(1) / b[i].mean(1) - 1, [2.5, 97.5])


def equal_total(r, T=1500.):
    """E_occ at training second T - cache, linear between the frozen readings (cache counted as spent time)."""
    t = [(x[0], x[2]) for x in r["traj"]]; return float(np.interp(T - r["cache"], *zip(*t)))


def combine(D, n=10000):
    """Two-domain test: parents averaged within a domain, each domain divided by its M0 starting error, geometric mean over domains."""
    ms = list(D); start = {m: D[m]["R"]["M0_0"]["traj"][0][2] for m in ms}; vec = lambda m, r: np.array([r["par"][q][0] for q in sorted(r["par"])]) / start[m]; gm = lambda x: float(np.exp(np.mean(np.log(x)))); rows = []
    def cmp(label, a, b):   # a, b: metal -> run
        r = [vec(m, a[m]).mean() / vec(m, b[m]).mean() for m in ms]; s = np.zeros(n); g = np.random.default_rng(0)
        for m in ms: x, y = vec(m, a[m]), vec(m, b[m]); i = g.integers(0, len(x), (n, len(x))); s += np.log(x[i].mean(1) / y[i].mean(1)) / len(ms)
        lo, hi = 100 * (np.exp(np.percentile(s, [2.5, 97.5])) - 1); et = gm([equal_total(a[m]) / equal_total(b[m]) for m in ms])
        rows.append(dict(comparison=label, change_pct=100 * (gm(r) - 1), lo=lo, hi=hi, **{f"{m}_pct": 100 * (x - 1) for m, x in zip(ms, r)}, equal_total_time_pct=100 * (et - 1), guard=all(guard(a[m], b[m]) for m in ms))); print(f"{label:34s} {100*(gm(r)-1):+.1f}% CI [{lo:+.1f},{hi:+.1f}] per metal", {m: f"{100*(x-1):+.1f}%" for m, x in zip(ms, r)}, f"equal total time {100*(et-1):+.1f}%", "guard", rows[-1]["guard"])
    best = {a: {m: D[m]["best"][a] for m in ms} for a in ("M0", "M1", "M2", "M3", "M4", "M5")}
    print("== domains", ms, "normalised E_occ"); norm = lambda x: gm([vec(m, x[m]).mean() for m in ms])
    for a, x in best.items(): print(a, "lambda", {m: x[m]["lam"] for m in ms}, round(norm(x), 4), "ok", all(x[m]["ok"] for m in ms))
    ctl = [a for a in ("M1", "M2", "M3") if all(best[a][m]["ok"] for m in ms)] or ["M0"]; S = min(ctl, key=lambda a: norm(best[a])); perdom = {m: min((best[a][m] for a in ("M1", "M2", "M3") if best[a][m]["ok"]), key=lambda r: r["E_occ"], default=best["M0"][m]) for m in ms}
    print("strongest single control", S, "| per-domain strongest", {m: perdom[m]["arm"] for m in ms})
    cmp(f"M4 vs strongest single {S}", best["M4"], best[S]); cmp("M4 vs per-domain strongest", best["M4"], perdom)
    for a in ("M0", "M3", "M5"): cmp(f"M4 vs {a}", best["M4"], best[a])
    cmp("M3 vs M0", best["M3"], best["M0"])
    fixed = sorted({k for m in ms for k in D[m]["R"]}); F = {k: {m: D[m]["R"][k] for m in ms} for k in fixed if all(k in D[m]["R"] for m in ms)}   # one arm and one lambda for both metals
    for k, x in sorted(F.items(), key=lambda t: norm(t[1])): print("fixed", k, round(norm(x), 4), {m: round(100 * (x[m]["E_occ"] / D[m]["R"]["M0_0"]["E_occ"] - 1), 1) for m in ms})
    k4, k3 = (min((k for k in F if k.startswith(a)), key=lambda k: norm(F[k])) for a in ("M4", "M3")); cmp(f"fixed {k4} vs fixed {k3}", F[k4], F[k3])
    T = {m: D[m]["T"] for m in ms}; sv = {m: None if None in (T[m]["M4"], T[m]["M3"]) else 1 - T[m]["M4"] / T[m]["M3"] for m in ms}; acc = rows[0]["change_pct"] <= -10 and rows[0]["guard"] and all(guard(best["M4"][m], best["M0"][m]) for m in ms)
    r3 = next(r for r in rows if r["comparison"] == "M4 vs M3"); eff = r3["change_pct"] <= 3 and r3["guard"] and all(guard(best["M4"][m], best["M0"][m]) for m in ms) and all(v is not None and v >= .2 for v in sv.values())
    print("time saving vs M3", sv, "| accuracy route", acc, "| efficiency route (both metals)", eff); return rows, dict(strongest=S, per_domain={m: perdom[m]["arm"] for m in ms}, saving=sv, accuracy=bool(acc), efficiency=bool(eff))


def main(root, metals, out, tag="sec1500"):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); front, reg = [], []; D = {}
    for m in metals:
        R = {}
        for d in sorted(Path(root).glob(f"{m}_M*")):
            if not (d / f"eval_{tag}.json").exists(): print("missing", d.name); continue
            log = [json.loads(l) for l in open(d / "log.jsonl")]; par = parents(d / f"eval_{tag}.json"); v = np.mean(list(par.values()), 0); e = [l for l in log if l["tag"] == tag][-1]
            traj = [(l["sec"], l["step"], float(np.mean([x[0] for x in parents(d / f"eval_{l['tag']}.json").values()]))) for l in log if (d / f"eval_{l['tag']}.json").exists()]
            R[d.name.split("_", 1)[1]] = r = dict(zip(K, v)); r.update(par=par, p95=p95(d / f"eval_{tag}.json"), traj=sorted(traj), sec=e["sec"], step=e["step"], gb=e["peak_gb"], cache=e["cache_sec"], scale=e["scale"], arm=e["arm"], lam=e["lam"], resp=e["resp_rel_err"])
            for l in log: front.append(dict(metal=m, run=d.name.split("_", 1)[1], tag=l["tag"], step=l["step"], sec=round(l["sec"], 1), **{k: l[k] for k in K}, **{k + "_mean": l[k + "_mean"] for k in K}, E_W_p95=l["E_W_p95"], resp_rel_err=l["resp_rel_err"]))
        if "M0_0" not in R: continue
        M0 = R["M0_0"]; best = {"M0": M0}
        for a in ("M1", "M2", "M3", "M4", "M5"):
            c = [r for r in R.values() if r["arm"] == a]
            for r in c: r["ok"] = guard(r, M0)
            if c: best[a] = min(c, key=lambda r: (not r["ok"], r["E_occ"]))
        M0["ok"] = True; print(f"== {m} at {tag}")
        for n, r in R.items():
            reg.append(dict(metal=m, run=n, arm=r["arm"], lam=r["lam"], scale=r["scale"], steps=r["step"], train_sec=round(r["sec"], 1), sec_per_step=round(r["sec"] / max(r["step"], 1), 4), cache_sec=round(r["cache"], 1), peak_gb=round(r["gb"], 2), guard_ok=r["ok"], chosen=best.get(r["arm"]) is r, **{k: r[k] for k in K}, E_W_p95=r["p95"]))
            print(f"{n:7s} steps {r['step']:5d} E_occ {r['E_occ']:.5f} ({100*(r['E_occ']/M0['E_occ']-1):+6.1f}% vs M0) E_W {r['E_W']:.2f} p95 {r['p95']:.1f} pop {r['E_pop']:.4f} sub {r['E_sub']:.4f} dos {r['E_DOS']:.5f} H {r['H_MAE']:.3f} GB {r['gb']:.1f} cache {r['cache']:.0f}s", "ok" if r["ok"] else "GUARD", "*" if best.get(r["arm"]) is r else "")
        if "M4" not in best or "M3" not in best: continue
        ctl = [best[a] for a in ("M1", "M2", "M3") if a in best and best[a]["ok"]]; S = min(ctl or [M0], key=lambda r: r["E_occ"]); M4, M3 = best["M4"], best["M3"]
        for n, b in (("strongest " + S["arm"], S), ("M0", M0), ("M3", M3), ("M5", best.get("M5"))):
            if b: print(f"M4 vs {n}: {100*(M4['E_occ']/b['E_occ']-1):+.1f}%  CI {np.round(100*boot(M4, b),1)}  guard {guard(M4,b)}  others", {k: f"{100*(M4[k]/b[k]-1):+.0f}%" for k in ("E_pop", "E_sub", "E_DOS")})
        tgt = 1.03 * M3["E_occ"]
        def reach(r):
            t = [x for x in r["traj"] if x[0] > 0]; k = next((i for i in range(len(t)) if all(x[2] <= tgt for x in t[i:])), None); return None if k is None else t[k][0] + r["cache"]
        T = {a: reach(r) for a, r in best.items()}; print("time to", round(tgt, 5), {a: None if t is None else round(t) for a, t in T.items()})
        D[m] = dict(R=R, best=best, T=T)
        print("accuracy route", bool(ctl) and M4["E_occ"] <= .9 * S["E_occ"] and guard(M4, M0) and guard(M4, S), "| efficiency route", M4["E_occ"] <= tgt and guard(M4, M3) and guard(M4, M0) and T["M4"] is not None and T["M3"] is not None and T["M4"] <= .8 * T["M3"])
    two = []
    if len(D) > 1 and all("M5" in d["best"] for d in D.values()): two, v = combine(D); (out / "verdict_t50.json").write_text(json.dumps(v, indent=1))
    for n, rows in (("two_domain.csv", two), ("train_frontier.csv", front), ("arm_registry.csv", reg)):
        if rows:
            with open(out / n, "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2].split(","), sys.argv[3], *sys.argv[4:5])
