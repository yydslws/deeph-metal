"""T38 figures for run_bc.py report. Panels whose inputs are absent are registered as blocked, never simulated."""
from __future__ import annotations

import csv
import json
import math

import numpy as np

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894"]
NAMES = {"p1_mp12k": "P1 (MP-12k)", "p2a_24elem": "P2a (24-element)"}


def _rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def make(rep, data, run_dir, tol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "left",
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
    fig_dir = rep / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    status = []

    def save(fig, name, note):
        fig.savefig(fig_dir / name, dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        status.append(dict(figure=name, status="done", note=note))

    # 1 provenance scatter (router_dev + calibration); empty reference windows as crosses
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), sharex=True, sharey=True)
    for ax, (k, rows) in zip(axs, data.items()):
        fin = [r for r in rows if math.isfinite(r["E_W"])]
        for lab, col, sel in (("E_W ≤ 10 meV", C[0], [r for r in fin if r["E_W"] <= tol]), ("E_W > 10 meV", C[1], [r for r in fin if r["E_W"] > tol])):
            ax.scatter([r["cond"] for r in sel], [r["D_lbase"] for r in sel], s=[14 + 9 * r["H"] for r in sel], c=col, edgecolors="white", linewidths=0.8, label=f"{lab} (n={len(sel)})")
        em = [r for r in rows if not math.isfinite(r["E_W"])]
        if em:
            ax.scatter([r["cond"] for r in em], [r["D_lbase"] for r in em], marker="x", c=INK, s=34, label=f"empty reference window (n={len(em)})")
        ax.axvline(1000, color=INK2, lw=0.8, ls=":")
        ax.set(xscale="log", yscale="log", xlabel="overlap condition number κ", title=NAMES[k])
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axs[0].set_ylabel("prefix–lbase disagreement (meV)")
    fig.text(0.01, -0.2, "Marker area grows with H-MAE. Dev + calibration structures. Dotted line: post-hoc κ = 1000 split.", color=INK2, fontsize=8)
    save(fig, "fig1_provenance.png", "basis identity per structure needs the source cluster")

    # 2 risk-coverage, one row per model pair
    cur = json.loads((rep / "curves.json").read_text())
    have_bc = any("BC1_" in x for x in cur)
    gs = json.loads((rep / "gpu_stats.json").read_text()) if (rep / "gpu_stats.json").is_file() else None
    ag = json.loads((rep / "metal_aggregate.json").read_text()) if (rep / "metal_aggregate.json").is_file() else None
    auxs = ["lbase", "d128"] if have_bc else ["lbase"]
    fig, axs = plt.subplots(len(auxs), 2, figsize=(8.6, 3.2 * len(auxs)), squeeze=False, sharex=True)
    for row, aux in zip(axs, auxs):
        show = [(f"C1_D_prefix_{aux}", "C1 matrix difference")] + ([(f"C2_D_band__{aux}", "C2 band difference"), (f"BC1_U_resp__{aux}", "BC1 response (C3 overlaps)")] if have_bc else [])
        for ax, k in zip(row, data):
            nb, n = cur[f"{k}|bad_total"]
            x = np.arange(1, n + 1) / n
            for (q, lab), col in zip(show, C):
                ax.plot(x, cur[f"{k}|{q}"], color=col, lw=2, label=lab)
            ax.plot(x, np.maximum(0, np.arange(1, n + 1) - (n - nb)) / np.arange(1, n + 1), color=INK2, lw=1.2, ls="--", label="ideal ordering")
            ax.axhline(nb / n, color=INK2, lw=1, ls=":", label="random expectation")
            ax.set(title=f"{NAMES[k]}, prefix–{aux}: n={n}, exceed={nb}", ylim=(0, 0.26), xlim=(0, 1))
        row[0].set_ylabel("fraction with E_W > 10 meV")
    for ax in axs[-1]:
        ax.set_xlabel("coverage")
    axs[0][1].legend(fontsize=7.5, loc="upper left")
    save(fig, "fig2_risk_coverage.png", "C1, C2, BC1; C3 coincides with BC1; all scores in metrics.csv" if have_bc else "C1 only; others blocked on this host")

    # 3 same-pair paired differences, equal-weight mean of the two domains
    if gs:
        LAB = {"C1": "matrix difference", "C2_D_band": "band difference", "C3_U_exact": "exact occupation", "BC1_U_resp": "B+C response", "BC1_no_dmu": "B+C without Δμ"}
        fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.7), sharey=True, sharex=True)
        for ax, aux in zip(axs, ("lbase", "d128")):
            rr = [r for r in gs["comparisons"] if r["pair"] == aux and r["stratum"] == "all" and r["domain"] == "mean" and r["a"] in LAB and r["b"] in LAB][::-1]
            for y, r in enumerate(rr):
                ax.plot([r["lo"], r["hi"]], [y, y], color=C[0], lw=2)
                ax.plot(r["delta"], y, "o", color=C[0], ms=8, mec="white")
            ax.axvline(0, color=INK2, lw=1)
            ax.set(yticks=range(len(rr)), yticklabels=[f"{LAB[r['a']]} − {LAB[r['b']]}" for r in rr], ylim=(-0.6, len(rr) - 0.4), title=f"prefix–{aux}")
        fig.supxlabel("ΔAURC, mean of two domains, 95% paired bootstrap (negative = first is better)", y=-0.08, fontsize=9, color=INK)
        save(fig, "fig3_pair_swap_ci.png", "20000 paired replicates by structure")
    else:
        status.append(dict(figure="fig3_pair_swap_ci.png", status="blocked", note="no gpu_stats.json"))

    # 4 hard group
    h = [r for r in _rows(rep / "hard_group.csv") if r["domain"] == "p2a_24elem" and r["group"].startswith("cond_lt")]
    lab = {"C1_D_prefix_lbase": "C1 prefix–lbase", "C1_D_prefix_d128": "C1 prefix–d128", "C0_neg_logcond": "C0 −log κ", "C0_neg_n_orb": "C0 −orbitals", "C0_n_orb": "C0 +orbitals", **{f"{q}__{x}": f"{t} ({x})" for x in ("lbase", "d128") for q, t in (("BC1_U_resp", "BC1 response"), ("C2_D_band", "C2 band"), ("C3_U_exact", "C3 occupation"))}}
    h = sorted((r for r in h if r["score"] in lab), key=lambda r: list(lab).index(r["score"]))[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 0.42 * len(h) + 1.1))
    v = [int(r["good_in_top5"]) for r in h]
    ax.barh(range(len(h)), v, height=0.55, color=C[0])
    for y, q in enumerate(v):
        ax.text(q + 0.07, y, str(q), va="center", color=INK)
    n, g = int(h[0]["n"]), int(h[0]["n_good"])
    ax.axvline(min(5, g), color=INK2, ls="--", lw=1.2)
    ax.text(min(5, g) - 0.05, len(h) - 0.42, "best possible", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.axvline(5 * g / n, color=INK2, ls=":", lw=1.2)
    ax.text(5 * g / n + 0.05, len(h) - 0.42, "random", va="bottom", color=INK2, fontsize=8)
    ax.set(yticks=range(len(h)), yticklabels=[lab[r["score"]] for r in h], xlabel="acceptable structures among the 5 ranked safest", xlim=(0, 5.4))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"P2a, κ < 1000 (post hoc): {n} structures, {g} acceptable", pad=18)
    save(fig, "fig4_hard_group.png", "matched subgroup (same prototype/basis) blocked")

    # 5 first-order vs exact with true residuals (T10 history)
    t10 = rep.parent / "t10_offline_response.json"
    if t10.is_file():
        J = json.loads(t10.read_text())
        ps = J["per_structure"]
        fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
        for ax, g in zip(axs, ps):
            for (t, tl), col in zip((("25meV", "τ = 25 meV"), ("100meV", "τ = 100 meV")), C):
                al = ["0.1", "0.25", "0.5", "1", "2"]
                E = np.array([[x["by_tau"][t]["by_alpha"][q]["rel_err_shared_dmu"] for q in al] for x in ps[g]])
                X = [float(q) for q in al]
                ax.plot(X, np.median(E, 0), "-o", color=col, lw=2, ms=6, mec="white", label=f"{tl}: median")
                ax.plot(X, E.max(0), "--", color=col, lw=1.2, label=f"{tl}: worst of {len(E)}")
            ax.axhline(0.2, color=INK2, lw=1, ls=":")
            ax.set(xscale="log", yscale="log", xlabel="fraction of the true residual", title=g)
            ax.legend(fontsize=7.5)
        axs[0].set_ylabel("relative error of first-order occupation response")
        save(fig, "fig5_response_vs_exact.png", "true residuals only (P1, 20 structures); prediction-pair error quantiles in metal_aggregate.json")

    # 6 cost versus ranking quality, metals, both predictions already available
    if ag:
        key = {"C1_D_pair_H": ("C1", "C1 matrix"), "C2_D_band": ("C2_D_band", "C2 band"), "C3_U_exact": ("C3_U_exact", "C3 exact"), "BC1_single": ("BC1_single_a", "BC1 single"), "BC1_both": ("BC1_U_resp", "BC1 both")}
        mean = {(g["pair"], g["score"]): g["mean"] for g in ag["gate"]} | {(g["pair"], "C1"): g["C1_mean"] for g in ag["gate"]}
        ntot = sum(ag[k]["structures"] for k in data)
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for aux, col in (("lbase", C[0]), ("d128", C[1])):
            for j, (g, (q, lab)) in enumerate(key.items()):
                t = 1e3 * sum(ag[k][f"{aux}|0.05"]["gpu_seconds_total"][g] for k in data) / ntot
                y = mean[(aux, q)]
                ax.plot(t, y, "o", color=col, ms=9, mec="white", label=f"prefix–{aux}" if j == 0 else None)
                if aux == "d128" and g in ("C1_D_pair_H", "C2_D_band") or aux == "lbase" and g in ("C1_D_pair_H", "C2_D_band"):
                    ax.annotate(lab, (t, y), xytext=(8, 5), textcoords="offset points", color=INK, fontsize=8)
        ax.annotate("BC1 single / C3 exact / BC1 both\n(left to right, both pairs)", (133, 0.0308), xytext=(-150, -14), textcoords="offset points", color=INK, fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8), va="center", ha="center")
        ax.set(xlabel="mean time per structure (ms), I/O excluded", ylabel="AURC, mean of two domains (lower = better)", ylim=(0.018, 0.048), xlim=(0, 165))
        ax.legend(fontsize=8, loc="upper right")
        save(fig, "fig6_cost.png", "C1 timed on CPU, others on one GPU; failure-type counts in metal_aggregate.json")
    else:
        status.append(dict(figure="fig6_cost.png", status="blocked", note="no metal_aggregate.json"))
    return status
