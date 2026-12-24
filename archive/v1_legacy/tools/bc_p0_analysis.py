#!/usr/bin/env python3
"""P0 MoS2 gapped control: validity, first-order vs exact occupation change, cost, and rank correlation with band-edge error.

Labels are joined here only. P0 has no E_W label and is never counted as a metal pass.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
f = ROOT / "runs/bc_v1/p0_mos2" / ("pair_features_pilot.csv" if "--pilot" in sys.argv else "pair_features.csv")
rows = list(csv.DictReader(f.open()))
det = {}
for p in (ROOT / "reports/t05_t07_mos2/results_details.json", ROOT / "runs/t05_t07_mos2/results_all.details.json"):
    if p.is_file():
        det.update(json.loads(p.read_text())["entries"])
out = {"file": f.name, "structures": len({r["structure_id"] for r in rows}), "groups": []}
num = lambda r, c: float(r[c]) if r.get(c) not in (None, "") else np.nan  # noqa: E731
for a, b, t in sorted({(r["model_a"], r["model_b"], r["tau_eV"]) for r in rows}):
    g = [r for r in rows if (r["model_a"], r["model_b"], r["tau_eV"]) == (a, b, t)]
    U, X, D = (np.array([num(r, c) for r in g]) for c in ("U_resp", "U_exact", "D_pair_H_meV"))
    lab = np.full(len(g), np.nan)
    for i, r in enumerate(g):
        v = det.get(f"{r['structure_id']}__{a}__K1__s0")
        if v:
            nf = v["details"]["near_fermi"]
            e = [nf.get("vbm_error_meV"), nf.get("cbm_error_meV")]
            if None not in e:
                lab[i] = max(abs(x) for x in e)
    ok = np.isfinite(lab)
    q = dict(model_a=a, model_b=b, tau_eV=float(t), n=len(g), score_valid=sum(r["score_valid"] == "True" for r in g),
             reasons=sorted({r["reason"] for r in g}), U_resp_median=float(np.median(U)), U_exact_median=float(np.median(X)),
             first_order_rel_err_median=float(np.median(np.abs(U - X) / X)), first_order_rel_err_max=float(np.max(np.abs(U - X) / X)),
             particle_residual_max=float(np.max(np.abs([[num(r, "particle_residual_a"), num(r, "particle_residual_b")] for r in g]))),
             n_label=int(ok.sum()), band_edge_error_median_meV=float(np.median(lab[ok])) if ok.any() else None)
    if ok.sum() >= 10:
        for nm, x in (("U_resp", U), ("U_exact", X), ("D_pair_H", D), ("D_orth", np.array([num(r, "D_orth_meV") for r in g]))):
            s = spearmanr(x[ok], lab[ok])
            q[f"spearman_{nm}"], q[f"p_{nm}"] = float(s.statistic), float(s.pvalue)
    out["groups"].append(q)
cols = [c for c in rows[0] if c.startswith("t_") and rows[0][c]]
out["timing_median_ms"] = {c: float(np.nanmedian([num(r, c) for r in rows])) for c in cols}
dst = ROOT / "reports/bc_v1" / ("p0_pilot_summary.json" if "--pilot" in sys.argv else "p0_summary.json")
dst.write_text(json.dumps(out, indent=1))
for g in out["groups"]:
    print({k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in g.items()})
print({k: round(v) for k, v in out["timing_median_ms"].items()})
