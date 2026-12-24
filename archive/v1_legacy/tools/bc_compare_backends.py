#!/usr/bin/env python3
"""Compare two pair_features tables (e.g. CPU vs GPU backend). Prints aggregate deviations only."""
import csv
import sys

import numpy as np

C = ["U_resp", "U_resp_a", "U_resp_b", "U_nodmu", "U_kmu", "U_exact", "D_orth_meV", "D_band_meV", "D_pair_H_meV", "cond_S_max", "gauge_shift_eV"]
key = lambda r: (r["structure_id"], r["model_a"], r["model_b"], round(float(r["tau_eV"]), 6))  # noqa: E731
A, B = ({key(r): r for r in csv.DictReader(open(p))} for p in sys.argv[1:3])
K = sorted(set(A) & set(B))
bad = 0
print("common rows", len(K), "validity mismatches", sum(A[k]["score_valid"] != B[k]["score_valid"] for k in K))
f = lambda x: float(x) if x not in ("", None) else np.nan  # noqa: E731
for c in C:
    x, y = (np.array([f(T[k].get(c)) for k in K]) for T in (A, B))
    nm = int(np.sum(np.isnan(x) != np.isnan(y)))
    ok = np.isfinite(x) & np.isfinite(y)
    rel = float(np.max(np.abs(x - y)[ok] / np.maximum(np.abs(x[ok]), 1e-9))) if ok.any() else 0.0
    bad += nm + (rel > 1e-5)
    print(f"{c:16s} max_rel_dev={rel:.2e} compared={int(ok.sum())} nan_mismatch={nm}")
sys.exit(1 if bad or not K else 0)
