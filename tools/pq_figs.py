#!/usr/bin/env python
"""Figures of T57-T58.  pq_figs.py <dir with effects/controls/sensitivity csv> <out dir> [cases.json]"""
import csv, json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for f in ("PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC"):
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb", "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919", "axes.labelcolor": "#191919", "axes.unicode_minus": False, "savefig.dpi": 170})
C = dict(PP="#f47230", PQ="#257de0", QQ="#00b894"); BN = dict(PP="近窗内 PP", PQ="近窗–远端 PQ", QQ="远端内 QQ"); DN = dict(Al="Al", Nb="Nb", gen="UMM 生成结构", real="UMM 真实金属", chiral="UMM 低对称", Cu="Cu", V="V")
rd = lambda n: list(csv.DictReader(open(src / n))); fl = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan
E, K, S = rd("effects.csv"), rd("controls.csv"), rd("sensitivity.csv"); dom = [d for d in DN if any(r["domain"] == d for r in E)]
def leg(ax, **k): ax.legend(frameon=False, fontsize=9, **k)
# 1 repair: PQ and random (gauge-free), shares by marginal contribution
fig, ax = plt.subplots(1, 2, figsize=(12, 4)); y = np.arange(len(dom))
g = {r["domain"]: r for r in K if r["test"] == "PQ minus random repair" and r["variant"] == "main" and r["property"] == "E_occ"}; e = {(r["domain"], r["block"]): r for r in E if r["variant"] == "main" and r["property"] == "E_occ"}
for i, d in enumerate(dom):
    r = e[d, "PQ"]; lo, m, hi = (100 * fl(r, k) for k in ("lo", "rel_gain", "hi")); ax[0].plot([lo, hi], [i, i], color=C["PQ"], lw=2); ax[0].scatter(m, i, s=46, color=C["PQ"], zorder=3, label="修复 PQ" if i == 0 else None); ax[0].text(hi + .4, i, f"{m:.1f}%", va="center", fontsize=9)
    ax[0].scatter(100 * fl(g[d], "random_gain") / fl(g[d], "mean_error"), i, s=40, facecolor="white", edgecolor="#666666", zorder=3, label="等量随机修复" if i == 0 else None)
ax[0].axvline(10, color="#191919", lw=1, ls=(0, (4, 3))); ax[0].text(10.2, -.62, "放行门槛 10%", fontsize=9, color="#666666"); ax[0].axvline(0, color="#bbbbbb", lw=1); ax[0].set_yticks(y, [DN[d] for d in dom]); ax[0].set_ylim(len(dom) - .5, -.8); ax[0].set_xlabel("占据误差下降（%，母结构平均，线为 95% 区间）"); ax[0].set_title("去掉 PQ 能修复多少", loc="left", fontsize=11, pad=26); leg(ax[0], loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=2)
em = {(r["domain"], r["block"]): r for r in E if r["variant"] == "gauge_mu" and r["property"] == "E_occ"} or e
for j, b in enumerate(("PP", "PQ", "QQ")):
    v = [100 * fl(em[d, b], "shapley_rel") for d in dom]; ax[1].barh(y + (j - 1) * .27, v, height=.24, color=C[b], label=BN[b]); [ax[1].text(max(x, 0) + 1, yy, f"{x:.0f}", va="center", fontsize=8.5) for x, yy in zip(v, y + (j - 1) * .27)]
ax[1].set_yticks(y, [DN[d] for d in dom]); ax[1].set_ylim(len(dom) - .5, -.8); ax[1].set_xlabel("平均边际贡献（占原误差的 %，按化学势对齐）"); ax[1].set_title("误差主要来自哪一块", loc="left", fontsize=11, pad=26); leg(ax[1], loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=3); fig.tight_layout(); fig.savefig(out / "fig1_repair.png"); plt.close()
# 3 dose
fig, ax = plt.subplots(1, len(dom), figsize=(2.6 * len(dom) + .6, 3.4), sharey=True, squeeze=False); ax = ax[0]
for a, d in zip(ax, dom):
    for b in C:
        v = [0] + [next((100 * fl(r, "rel_gain") for r in K if r["domain"] == d and r["variant"] == "main" and r["test"] == f"dose {b} {x}"), np.nan) for x in (.25, .5, .75, 1.0)]; a.plot([0, 25, 50, 75, 100], v, color=C[b], lw=2, marker="o", ms=4, label=BN[b])
    a.axhline(0, color="#bbbbbb", lw=1); a.set_title(DN[d], loc="left", fontsize=10.5); a.set_xlabel("移除比例（%）")
ax[0].set_ylabel("占据误差下降（%）"); ax[0].set_yscale("symlog", linthresh=20); ax[0].set_yticks([-200, -50, -20, -10, 0, 10, 20, 50], ["-200", "-50", "-20", "-10", "0", "10", "20", "50"]); leg(ax[-1]); fig.tight_layout(); fig.savefig(out / "fig3_dose.png"); plt.close()
# 2 eight combinations
R = json.loads((src / "combo_mean.json").read_text()) if (src / "combo_mean.json").exists() else {}
if R:
    M = ["none", "PP", "PQ", "QQ", "PP+PQ", "PP+QQ", "PQ+QQ", "PP+PQ+QQ"]; L = ["全部修复", "只留 PP", "只留 PQ", "只留 QQ", "修 QQ", "修 PQ", "修 PP", "原预测"]; from matplotlib.colors import LinearSegmentedColormap; cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#b9d6f7", "#257de0", "#0d3f7a"])
    fig, ax = plt.subplots(1, 2, figsize=(13, .5 * len(dom) + 1.7), sharey=True)
    for a, v, t in zip(ax, ("main", "gauge_mu"), ("按全部轨道平移（冻结口径）", "按化学势对齐（并列口径）")):
        X = np.array([[100 * R[d][v][m] / R[d][v]["PP+PQ+QQ"] for m in M] for d in dom]); a.imshow(np.clip(X, 0, 150), cmap=cm, vmin=0, vmax=150, aspect="auto"); a.set_xticks(range(8), L, rotation=30, ha="right"); a.set_yticks(range(len(dom)), [DN[d] for d in dom]); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; a.set_title(t, loc="left", fontsize=11)
        [a.text(j, i, f"{X[i, j]:.0f}", ha="center", va="center", fontsize=9, color="#ffffff" if X[i, j] > 75 else "#191919") for i in range(len(dom)) for j in range(8)]
    fig.suptitle("保留不同误差块后的占据误差（原预测 = 100）", x=.01, ha="left", fontsize=12); fig.tight_layout(); fig.savefig(out / "fig2_interactions.png"); plt.close()
if len(sys.argv) > 3:
    Z = json.loads(Path(sys.argv[3]).read_text()); T = Z.pop("_title", {}); fig, ax = plt.subplots(2, len(Z), figsize=(4.3 * len(Z), 6.6), squeeze=False)
    for c, (s, d) in enumerate(Z.items()):
        a = ax[0, c]; x = np.arange(len(d["bands"]["ref"]))
        for n, col, lw, ls in (("ref", "#999999", 2.6, "-"), ("pred", "#f47230", 1.1, "-"), ("repaired", "#257de0", 1.1, (0, (3, 2)))):
            q = np.array(d["bands"][n]); a.plot(x, q, color=col, lw=lw, ls=ls); a.plot([], [], color=col, lw=lw, ls=ls, label=dict(ref="DFT", pred="原预测", repaired="去掉 PQ")[n])
        a.set_ylim(-.6, .6); a.axhspan(-.25, .25, color="#f2f2f2", zorder=0); a.set_xticks([0, 25, 50, 75, 99], ["Γ", "b₁/2", "(b₁+b₂)/2", "Γ", "R"]); a.set_title(T.get(s, s), loc="left", fontsize=10.5); a = ax[1, c]
        for n, col in (("pred", "#f47230"), ("repaired", "#257de0")): a.scatter(*d["docc_" + n], s=5, color=col, alpha=.4, lw=0, label=dict(pred="原预测", repaired="去掉 PQ")[n])
        a.set_xlabel("参考能量（eV，费米能为 0）"); a.set_xlim(-1.5, 1.5)
    ax[0, 0].set_ylabel("能量（eV）"); ax[1, 0].set_ylabel("各态占据变化"); leg(ax[0, 0], loc="upper right"); leg(ax[1, 0], markerscale=2); fig.tight_layout(); fig.savefig(out / "fig3b_cases.png"); plt.close()
