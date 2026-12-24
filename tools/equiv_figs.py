#!/usr/bin/env python
"""Figure 5: rotation + overfit acceptance. equiv_figs.py <t47 dir> <out dir>"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, out = Path(sys.argv[1]), Path(sys.argv[2])
for f in ("PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC"):
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb", "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919", "axes.labelcolor": "#191919", "axes.unicode_minus": False, "savefig.dpi": 170})
M = {"Al": ("Al 原宽度", "#257de0"), "Nb": ("Nb 原宽度", "#f47230"), "NbW": ("Nb 加宽", "#00b894")}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
# values from adapter_roundtrip.md (measured): FP32 network covariance, FP64 DFT round trip
lab = ["网络旋转协变 Al", "网络旋转协变 Nb", "往返转换 Al", "往返转换 Nb"]; val = [6.6e-7, 7.9e-7, 2.2e-16, 2.2e-16]; lim = [1e-4, 1e-4, 1e-8, 1e-8]
for i, (v, l) in enumerate(zip(val, lim)):
    ax[0].plot([v, l], [i, i], color="#dddddd", lw=1.5, zorder=0); ax[0].scatter(v, i, s=42, color="#257de0", label="实测" if i == 0 else None); ax[0].scatter(l, i, s=70, marker="|", color="#191919", label="门槛" if i == 0 else None)
ax[0].set_xscale("log"); ax[0].set_yticks(range(4), lab); ax[0].invert_yaxis(); ax[0].set_ylim(3.5, -.9); ax[0].set_xlabel("最大相对误差"); ax[0].legend(frameon=False, ncol=2, loc="upper left", fontsize=9); ax[0].set_title("旋转与转换都远低于门槛", loc="left", fontsize=11)
for a, t, g, name in ((ax[1], "n1", 1, "1 个结构"), (ax[2], "n8", 3, "8 个结构（中位）")):
    for m, (n, c) in M.items():
        d = src / f"{m}_{t}"; L = [json.loads(x) for x in open(d / "log.jsonl")]; L = [r for r in L if "H_MAE" in r and r.get("sec", r.get("time")) is not None]
        x = [r.get("sec", r.get("time")) for r in L]; y = [r["H_MAE"] for r in L]; a.plot(x, y, color=c, lw=2, label=n); a.scatter(x[-1], y[-1], s=36, color=c, zorder=3); near = abs(y[-1] / g - 1) < .15; a.annotate(f"{y[-1]:.3f}" if near else f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(4, 8) if near else (7, 0), textcoords="offset points", va="center", fontsize=9)
    a.axhline(g, color="#191919", lw=1, ls=(0, (4, 3))); a.text(7950, g * 1.04, f"门槛 {g} meV", color="#666666", fontsize=9, ha="right", va="bottom"); a.set_yscale("log"); a.set_xlim(0, 8000); a.set_ylim(.25, 50); a.set_xlabel("训练时间（秒，w003 单节点）"); a.set_title(f"过拟合：{name}", loc="left", fontsize=11)
    ticks = [.3, .5, 1, 2, 3, 5, 10, 20, 40]; a.set_yticks(ticks, [str(v) for v in ticks]); a.minorticks_off()
ax[1].set_ylabel("H 平均误差（meV）"); ax[1].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(out / "fig5_rotation_overfit.png"); plt.close()
