"""profiles.py EVAL_DIR: site-potential errors of the long test cells, seeds averaged per arm.

near / far: RMS error within / beyond 7 Å of an interface or doping plane after removing the mean of the cell; step: difference of the
two bulk plateaus; ripple: far-region error after removing the mean of each side, to be read against the row H0, which has no ripple at
all and therefore shows the size of the DFT ripple; corr: correlation of predicted and DFT ripple.
"""
import glob, json, re, sys

import numpy as np


def load(folder):
    out = {}
    for f in sorted(glob.glob(folder + "/*.json")):
        d = json.load(open(f)); name = f.split("/")[-1][:-5]; el = np.array(d["ref"]["el"]); L = np.linalg.norm(d["ref"]["cell"][2]); z = np.array(d["ref"]["pos"])[:, 2] % L
        hetero = re.match(r"At_(AlCu|NbMo)\d", name); host = el == re.match(r"At_(Al|Cu|Nb)", name).group(1); wrap = lambda x: (x + L / 2) % L - L / 2
        if hetero: o = np.argsort(z); planes = np.array([z[i] + (z[j] - z[i]) % L / 2 for i, j in zip(o, np.roll(o, -1)) if el[i] != el[j]])
        else: planes = z[~host]
        far = np.abs(wrap(z[:, None] - planes[None])).min(1) > 7; sides = [far & host] + ([far & ~host] if hetero else []); V, V0 = np.array(d["ref"]["V"]), np.array(d["H0"]["V"]); rows = {}
        for m in d:
            if m == "ref": continue
            e = (np.array(d[m]["V"]) - V) * 1e3; e -= e.mean(); r = [e[s] - e[s].mean() for s in sides]; dv = [(np.array(d[m]["V"]) - V0)[s] for s in sides]; dr = [(V - V0)[s] for s in sides]; rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
            rows[m] = dict(H=d[m]["H_MAE"], near=rms(e[~far]), far=rms(e[far]), ripple=rms(np.concatenate(r)), step=abs(e[sides[0]].mean() - e[sides[1]].mean()) if hetero else np.nan, corr=np.nan if m == "H0" else float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(dv, dr)])))
        arms = {}
        for m, r in rows.items(): arms.setdefault(re.sub(r"_s\d+$", "", m).split("_")[-1], []).append(r)
        out[name] = {a: {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} for a, rs in arms.items()}
    return out


if __name__ == "__main__":
    R = load(sys.argv[1]); arms = [a for a in ("H0", "A0b2", "A0b3", "A1", "A2", "A3") if a in next(iter(R.values()))]; group = lambda n: (re.match(r"At_(AlCu|NbMo)\d", n) or re.match(r"At_(Al|Cu|Nb)", n)).group(1); names = list(R)
    for q in ("H", "near", "far", "ripple", "step", "corr"):
        print(f"\n{q:14s}" + "".join(f"{a:>9s}" for a in arms))
        for g in ["AlCu", "NbMo", "Al", "Cu", "Nb", "all"]:
            x = [[R[n][a][q] for a in arms] for n in names if g in (group(n), "all")]; x = np.array(x); x = x[np.isfinite(x[:, -1])]
            if len(x): print(f"{g:6s} n={len(x):<5d}" + "".join(f"{v:9.2f}" for v in np.median(x, 0)))
    parent = {}; [parent.setdefault(re.sub(r"_\d$|\d+$", "", n), []).append(n) for n in names]; rng = np.random.default_rng(0); print(f"\npaired bootstrap over {len(parent)} parents, change of the geometric mean, %")
    for a, b in (("A0b3", "A0b2"), ("A1", "A0b3"), ("A2", "A1"), ("A3", "A1"), ("A3", "A2")):
        if not {a, b} <= set(arms): continue
        o = []
        for q in ("H", "near", "far", "ripple"): x = np.array([np.mean([np.log(R[n][a][q] / R[n][b][q]) for n in p]) for p in parent.values()]); s = x[rng.integers(0, len(x), (4000, len(x)))].mean(1); o.append("%s %+.0f [%+.0f, %+.0f]" % (q, *(100 * np.expm1(v) for v in (x.mean(), *np.percentile(s, [2.5, 97.5])))))
        print(f"{a} vs {b}: " + "; ".join(o))
