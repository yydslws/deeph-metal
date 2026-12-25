"""figures.py fig1 [...]: figures of this project, drawn from the tables in reports/."""
import csv, sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent; BLUE, ORANGE, AQUA, INK, SOFT = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "axes.linewidth": .7, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": SOFT, "savefig.dpi": 220, "figure.facecolor": "white"})
table = lambda p: list(csv.DictReader(open(R / "reports" / p)))


def fig1():
    """Correlation with the property error (left) against what exact repair of the same block removes (right)."""
    cor, eff = table("prop_v1/propagation_matrix.csv"), table("pq_v1/effects.csv"); dom = [("gen", "UMM\ngenerated"), ("real", "UMM\nexperimental"), ("chiral", "UMM low\nsymmetry"), ("Al", "Al"), ("Nb", "Nb")]; blocks = [("PP", BLUE, "PP: both states within 0.25 eV of $E_F$"), ("PQ", ORANGE, "PQ: one near, one far"), ("QQ", AQUA, "QQ: both far")]
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0), width_ratios=[3, 5])
    for i, (prop, name) in enumerate((("E_occ", "occupation error"), ("E_W", "near-$E_F$ band error"))):
        for j, (rows, key, scale, ds) in enumerate(((cor, "rho", 1, dom[:3]), ([r for r in eff if r.get("variant") == "gauge_mu"], "rel_gain", 100, dom))):
            x = ax[i, j]
            for b, (blk, col, lab) in enumerate(blocks):
                q = [next(r for r in rows if r["domain"] == d and (r.get("target") or r.get("property")) == prop and (r.get("component") or r.get("block")) in (blk, "R_" + blk)) for d, _ in ds]; v, lo, hi = (scale * np.array([float(r[k]) for r in q]) for k in (key, "lo", "hi")); p = np.arange(len(ds)) + (b - 1) * .27
                x.bar(p, v, .25, color=col, label=lab, zorder=2); x.errorbar(p, v, [v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=.8, capsize=1.8, zorder=3)
            x.axhline(0, color=SOFT, lw=.7); x.set_xticks(range(len(ds)), [n for _, n in ds], fontsize=7.5); x.tick_params(axis="x", length=0); x.grid(axis="y", color="#e6e6e6", lw=.6, zorder=0)
            x.set_ylabel("Spearman correlation" if j == 0 else "error removed (%)"); x.set_title(("Residual size vs " if j == 0 else "Repairing one block: ") + name, loc="left", fontsize=8.8); x.text(-.17 if j == 0 else -.09, 1.06, "abcd"[2 * i + j], transform=x.transAxes, fontweight="bold", fontsize=10)
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8); fig.tight_layout(rect=(0, 0, 1, .95), h_pad=1.6, w_pad=1.6); fig.savefig(R / "figures" / "fig1_error_propagation.png"); fig.savefig(R / "figures" / "fig1_error_propagation.pdf")


if __name__ == "__main__":
    for f in sys.argv[1:]: globals()[f]()
