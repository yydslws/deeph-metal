#!/usr/bin/env python3
"""Aggregate-only summary of metal pair features: gate table, cost, first-order accuracy, invalid counts, failure types.

Prints no structure identifiers or per-structure values, so the output may leave the data host.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import run_bc  # noqa: E402

cfg = run_bc.cfg_load(ROOT / "configs/bc_v1.yaml")
f = run_bc.fnum
out = {}
M = {(r["domain"], r["score"]): r for r in csv.DictReader(open(run_bc.rel(cfg["report_dir"]) / "metrics.csv"))}
doms = [d for d in cfg["domains"] if cfg["domains"][d]["kind"] == "metal"]
gate = []
for aux, c1 in (("lbase", "C1_D_prefix_lbase"), ("d128", "C1_D_prefix_d128")):
    base = {d: f(M[(d, c1)]["AURC"]) for d in (*doms, "equal_weight_mean")}
    for (d, s) in list(M):
        if d == "equal_weight_mean" and s.endswith("__" + aux):
            v = {q: f(M[(q, s)]["AURC"]) for q in (*doms, d)}
            drop = 1 - v[d] / base[d]
            worst = max(v[q] - base[q] for q in doms)
            gate.append(dict(pair=aux, score=s.split("__")[0], P1=v[doms[0]], P2a=v[doms[1]], mean=v[d], C1_mean=base[d], rel_drop=drop, worst_domain_change=worst, passes_gate=drop >= 0.10 and worst <= 0.005))
out["gate"] = gate
for d in doms:
    rows = list(csv.DictReader(open(run_bc.rel(cfg["out_dir"]) / d / "pair_features.csv")))
    hist = {r["sid"]: r for r in run_bc.load_history(cfg["domains"][d])}
    o = out[d] = {"structures": len({r["structure_id"] for r in rows}), "rows": len(rows)}
    for aux in ("lbase", "d128"):
        for tau in cfg["tau_eV"]:
            g = [r for r in rows if r["model_b"] == aux and abs(f(r["tau_eV"]) - tau) < 1e-9]
            v = [r for r in g if r["score_valid"] == "True"]
            U, X = (np.array([f(r[c]) for r in v]) for c in ("U_resp", "U_exact"))
            rel = np.abs(U - X) / X
            q = dict(n=len(g), valid=len(v), first_order_rel_err_p50=float(np.median(rel)), p95=float(np.quantile(rel, .95)), max=float(rel.max()))
            if tau == cfg["tau_eV"][0]:
                reasons = {}
                for r in g:
                    if r["score_valid"] != "True":
                        e = hist[r["structure_id"]]["E_W"]
                        k = r["reason"][:80] + ("|reference window empty" if not math.isfinite(e) else "|reference window non-empty")
                        reasons[k] = reasons.get(k, 0) + 1
                q["invalid"] = reasons
                q["valid_score_but_empty_reference_window"] = sum(not math.isfinite(hist[r["structure_id"]]["E_W"]) for r in v)
                dev = [r for r in v if hist[r["structure_id"]]["role"] == "router_dev" and math.isfinite(hist[r["structure_id"]]["E_W"])]
                E = np.array([hist[r["structure_id"]]["E_W"] for r in dev])
                K = np.array([hist[r["structure_id"]]["cond"] for r in dev])
                for nm, col in (("D_pair_H", "D_pair_H_meV"), ("U_resp", "U_resp"), ("U_exact", "U_exact"), ("D_band", "D_band_meV")):
                    x = np.array([f(r[col]) for r in dev])
                    q[f"spearman_{nm}"] = float(spearmanr(x, E).statistic)
                    for lab, m in (("low", K < 1000), ("high", K >= 1000)):
                        if m.sum() > 4:
                            q[f"spearman_{nm}_kappa_{lab}"] = float(spearmanr(x[m], E[m]).statistic)
                # band disagreement as an estimate of the actual error; both failure types
                B, Ux = np.array([f(r["D_band_meV"]) for r in dev]), np.array([f(r["U_resp"]) for r in dev])
                bad = E > cfg["tolerance_meV"]
                q["bad"] = int(bad.sum())
                q["bad_with_D_band_below_5meV"] = int((bad & (B < 5)).sum())
                q["bad_with_U_below_dev_median"] = int((bad & (Ux < np.median(Ux))).sum())
                sm = lambda c: float(np.sum([f(r[c]) for r in g if r.get(c)])) / 1e3  # noqa: E731
                pre = sm("t_overlap_fourier_ms") + sm("t_overlap_eig_ms") + sm("t_fourier_a_ms") + sm("t_fourier_b_ms") + sm("t_matrix_ms")
                q["gpu_seconds_total"] = {"io": sm("t_io_ms"), "C1_D_pair_H": sm("t_pair_h_ms"), "C2_D_band": pre + sm("t_eigvals_a_ms") + sm("t_eigvals_b_ms"),
                                          "C3_U_exact": pre + sm("t_eig_a_ms") + sm("t_eig_b_ms") + sm("t_exact_ms"),
                                          "BC1_single": pre + sm("t_eig_a_ms") + sm("t_resp_a_ms"),
                                          "BC1_both": pre + sm("t_eig_a_ms") + sm("t_eig_b_ms") + sm("t_resp_a_ms") + sm("t_resp_b_ms")}
            o[f"{aux}|{tau}"] = q
dst = run_bc.rel(cfg["report_dir"]) / "metal_aggregate.json"
dst.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
