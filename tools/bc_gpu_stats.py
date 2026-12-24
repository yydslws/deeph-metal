#!/usr/bin/env python3
"""T33 paired statistics on the GPU: AURC differences with full re-ranking per replicate. Aggregate output only."""
import csv
import json
import math
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import run_bc  # noqa: E402
from deeph_metal.experiments.t11_routing import calibrate_selective_threshold, evaluate_selective_policy  # noqa: E402

assert jax.default_backend() == "gpu" or "--allow-cpu" in sys.argv, "no GPU"
cfg = run_bc.cfg_load(ROOT / "configs/bc_v1.yaml")
TOL, B, SEED = cfg["tolerance_meV"], 20000, cfg["bootstrap"]["seed"]
DOMS = [d for d in cfg["domains"] if cfg["domains"][d]["kind"] == "metal"]
C1 = {"lbase": lambda r: r["D_lbase"], "d128": lambda r: r["D_d128"]}
DATA, FN = {}, {}
for d in DOMS:
    DATA[d] = run_bc.load_history(cfg["domains"][d])
    FN[d] = run_bc.join_pairs(cfg, d, DATA[d])
    for aux in C1:
        FN[d][f"C1__{aux}"] = C1[aux]


@jax.jit
def boot(S, bad, idx):
    """S (m, n), bad (n,), idx (B, n) -> AURC (B, m). Stable sort keeps the structure-id tie rule."""
    k = jnp.arange(1, bad.shape[0] + 1)

    def one(i):
        o = jnp.argsort(S[:, i], axis=1, stable=True)
        return jnp.mean(jnp.cumsum(bad[i][o], axis=1) / k, axis=1)
    return jax.lax.map(one, idx, batch_size=2000)


NAMES = ["C1", "C2_D_band", "C3_U_exact", "BC1_U_resp", "BC1_single_a", "BC1_no_dmu", "BC1_k_dmu"]
PAIRS = [("BC1_U_resp", "C1"), ("BC1_U_resp", "C2_D_band"), ("BC1_U_resp", "C3_U_exact"), ("BC1_single_a", "BC1_U_resp"), ("C2_D_band", "C1"), ("C3_U_exact", "C1"), ("BC1_U_resp", "BC1_no_dmu"), ("BC1_U_resp", "BC1_k_dmu")]
STRATA = {"all": lambda r: True, "kappa<1000": lambda r: r["cond"] < 1000, "kappa>=1000": lambda r: r["cond"] >= 1000}
out = {"n_boot": B, "seed": SEED, "comparisons": [], "cross_pair": [], "sensitivity": [], "calibration": []}


def group(d, sel, aux):
    g = sorted((r for r in DATA[d] if r["role"] == "router_dev" and math.isfinite(r["E_W"]) and sel(r)), key=lambda r: r["sid"])
    bad = np.array([r["E_W"] > TOL for r in g], float)
    return g, bad, np.array([[FN[d][f"{n}__{aux}"](r) for r in g] for n in NAMES])


rng = np.random.default_rng(SEED)
drop_invalid = lambda aux: (lambda r: r[f"valid|{aux}"])  # noqa: E731
for aux in C1:
    for st, sel in {**STRATA, "valid_scores_only": drop_invalid(aux)}.items():
        dist, point, ns = {}, {}, {}
        for d in DOMS:
            g, bad, S = group(d, sel, aux)
            if len(g) < 5 or not bad.any():
                continue
            idx = rng.integers(0, len(g), (B, len(g)))
            dist[d] = np.asarray(boot(jnp.asarray(S), jnp.asarray(bad), jnp.asarray(idx)))
            point[d] = np.asarray(boot(jnp.asarray(S), jnp.asarray(bad), jnp.arange(len(g))[None]))[0]
            ns[d] = (len(g), int(bad.sum()))
        if len(dist) == 2 and st in ("all", "valid_scores_only"):
            dist["mean"], point["mean"], ns["mean"] = sum(dist.values()) / 2, sum(point.values()) / 2, None
        for d in dist:
            for a, b in PAIRS:
                i, j = NAMES.index(a), NAMES.index(b)
                x = dist[d][:, i] - dist[d][:, j]
                out["comparisons"].append(dict(pair=aux, stratum=st, domain=d, n_bad=ns[d], a=a, b=b, AURC_a=float(point[d][i]), AURC_b=float(point[d][j]),
                                               delta=float(point[d][i] - point[d][j]), lo=float(np.quantile(x, .025)), hi=float(np.quantile(x, .975))))
# temperature sensitivity of the ranking
for tau in cfg["tau_eV"][1:]:
    c2 = dict(cfg, tau_eV=[tau])
    for d in DOMS:
        rows = [dict(r) for r in DATA[d]]
        f = run_bc.join_pairs(c2, d, rows)
        g = sorted((r for r in rows if r["role"] == "router_dev" and math.isfinite(r["E_W"])), key=lambda r: r["sid"])
        bad = np.array([r["E_W"] > TOL for r in g])
        for aux in C1:
            out["sensitivity"].append(dict(tau_eV=tau, domain=d, pair=aux, **{n: run_bc.aurc(np.array([f[f"{n}__{aux}"](r) for r in g]), bad) for n in ("BC1_U_resp", "C2_D_band", "C3_U_exact")}))
# thresholds: calibrated on one domain, applied unchanged to both
for aux in C1:
    for n in ("C1", "C2_D_band", "C3_U_exact", "BC1_U_resp"):
        for src in DOMS:
            c = [r for r in DATA[src] if r["role"] == "calibration" and math.isfinite(r["E_W"])]
            big = 1e9
            cs = np.array([min(FN[src][f"{n}__{aux}"](r), big) for r in c])
            for tr in cfg["risk_targets"]:
                q = calibrate_selective_threshold(cs, np.array([r["E_W"] > TOL for r in c]), target_risk=tr)
                thr = q["calibrated_threshold"]
                for dst in DOMS:
                    v = [r for r in DATA[dst] if r["role"] == "router_dev" and math.isfinite(r["E_W"])]
                    e = evaluate_selective_policy(np.array([min(FN[dst][f"{n}__{aux}"](r), big) for r in v]), np.array([r["E_W"] > TOL for r in v]), min(thr, big / 2))
                    k = e["n_accepted"]
                    out["calibration"].append(dict(pair=aux, score=n, src=src, dst=dst, target=tr, accepted=k, bad=e["n_accepted_bad"], n=len(v), upper95=e["binomial_upper_bound"] if k else None))
dst = run_bc.rel(cfg["report_dir"]) / "gpu_stats.json"
dst.write_text(json.dumps(out, indent=1))
print("wrote", dst.name, len(out["comparisons"]))
