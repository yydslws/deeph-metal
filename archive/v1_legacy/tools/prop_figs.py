#!/usr/bin/env python
"""Figures 1-4 (line A). prop_figs.py <json dir> <out dir>"""
import csv, json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
src, out = Path(sys.argv[1]), Path(sys.argv[2]); J = lambda n: json.loads((src / n).read_text())
for f in ("PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC"):
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb", "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919", "axes.labelcolor": "#191919", "axes.unicode_minus": False, "savefig.dpi": 170})
B, O, A = "#257de0", "#f47230", "#00b894"; DN = dict(gen="生成结构", real="真实金属", chiral="低对称结构"); T = ["E_W", "E_occ", "E_sub", "E_pop", "E_DOS"]; TN = ["能带 E_W", "占据 E_occ", "子空间 E_sub", "布居 E_pop", "态密度 E_DOS"]
S = {r["sid"]: r for r in J("score.json")}; L = {r["sid"]: r for r in J("label0.json") + J("label1.json") if r["valid_energy"]}; cs = lambda n: list(csv.DictReader(open(src / "out" / n)))
cm = LinearSegmentedColormap.from_list("b", ["#ffffff", "#b9d6f7", "#257de0", "#0d3f7a"])
def heat(ax, M, xl, yl, title):
    ax.imshow(M, cmap=cm, vmin=0, vmax=.9, aspect="auto"); ax.set_xticks(range(len(xl)), xl); ax.set_yticks(range(len(yl)), yl); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; ax.set_title(title, loc="left", fontsize=11)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="#ffffff" if M[i, j] > .5 else "#191919", fontsize=9)
# 1 error spread per domain
fig, ax = plt.subplots(1, 5, figsize=(13, 3.2))
for a, t, n in zip(ax, T, TN):
    for i, d in enumerate(DN):
        y = np.array([r[t] for r in L.values() if r["domain"] == d]); y = np.maximum(y, 1e-6); x = i + np.random.default_rng(0).uniform(-.22, .22, len(y)); a.scatter(x, y, s=9, color=B, alpha=.35, lw=0); a.plot([i - .3, i + .3], [np.median(y)] * 2, color="#191919", lw=2)
    a.set_yscale("log"); a.set_xticks(range(3), DN.values(), fontsize=8.5); a.set_title(n + ("（meV）" if t == "E_W" else ""), loc="left", fontsize=10.5); a.set_ylim(np.percentile([r[t] for r in L.values()], .5) / 2 + 1e-7, None)
fig.suptitle("UMM 对 DFT 的五种误差：每点一个结构，横线为中位数", x=.01, ha="left", fontsize=12); fig.tight_layout(); fig.savefig(out / "fig1_error_by_domain.png"); plt.close()
# 2 propagation
C = ["H_MAE", "R_all", "R_PP", "R_PQ", "R_QQ", "R_intra", "R_inter"]; CN = ["H 平均误差", "全部残差", "近窗内", "近窗–远端", "远端内", "簇内", "跨簇"]; P = cs("propagation_matrix.csv"); fig, ax = plt.subplots(1, 3, figsize=(13, 3.7))
for a, d in zip(ax, DN): heat(a, np.array([[float(r["rho"]) for r in P if r["domain"] == d and r["target"] == t and r["component"] == c][0] for t in T for c in C]).reshape(5, 7), CN, TN if d == "gen" else [""] * 5, DN[d]); a.set_xticklabels(CN, rotation=35, ha="right")
fig.suptitle("哈密顿量误差的哪一部分决定各性质误差（Spearman 相关）", x=.01, ha="left", fontsize=12); fig.tight_layout(); fig.savefig(out / "fig2_propagation_matrix.png"); plt.close()
# 3 risk
C = ["C1", "C2", "C3", "U_resp", "direct"]; CN = ["矩阵差 C1", "能带差 C2", "占据差 C3", "响应 U_resp", "同性质直接差"]; P = cs("risk_matrix.csv"); fig, ax = plt.subplots(1, 3, figsize=(13, 3.7))
for a, d in zip(ax, DN): heat(a, np.array([[float(r["rho"]) for r in P if r["domain"] == d and r["target"] == t and r["score"] == c][0] for t in T for c in C]).reshape(5, 5), CN, TN if d == "gen" else [""] * 5, DN[d]); a.set_xticklabels(CN, rotation=30, ha="right")
fig.suptitle("不看答案的四种分数能否挑出大误差（Spearman 相关；前两域的 C2 受对称性影响，偏低）", x=.01, ha="left", fontsize=12); fig.tight_layout(); fig.savefig(out / "fig3_risk_matrix.png"); plt.close()
# 4 linear response
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
for d, c in zip(DN, (B, O, A)): r = [x for x in L.values() if x["domain"] == d]; ax[0].scatter([x["E_occ"] for x in r], [x["resp_true"] for x in r], s=14, color=c, alpha=.6, lw=0, label=DN[d]); ax[1].scatter([x["E_W"] for x in r], [100 * max(x["resp_rel_err"], 1e-4) for x in r], s=14, color=c, alpha=.6, lw=0)
v = [1e-4, 3]; ax[0].plot(v, v, color="#999999", lw=1); ax[0].set(xscale="log", yscale="log", xlabel="精确占据误差 E_occ", ylabel="一级响应预测"); ax[0].legend(frameon=False); ax[0].set_title("小误差时一级响应很准，大误差时多为低估", loc="left", fontsize=11)
ax[1].axhline(20, color="#999999", lw=1); ax[1].text(ax[1].get_xlim()[0] + .15, 24, "20% 门槛", color="#666666", fontsize=9); ax[1].set(xscale="log", yscale="log", xlabel="能带误差 E_W（meV）", ylabel="一级响应的相对误差（%）"); ax[1].set_title("误差超过约 50 meV 后线性近似失效", loc="left", fontsize=11); fig.tight_layout(); fig.savefig(out / "fig4_linear_response.png"); plt.close()
r = np.array([[x["E_W"], x["resp_rel_err"]] for x in L.values()]); print([(lo, hi, len(q), round(float(np.median(q)), 3)) for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 1e9)) for q in [r[(r[:, 0] >= lo) & (r[:, 0] < hi), 1]]])
