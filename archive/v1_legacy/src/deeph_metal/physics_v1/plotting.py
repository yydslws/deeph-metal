"""Generate §6.3 Figures 1-6 from `results.csv` without ever fabricating missing data.

`matplotlib` is imported lazily inside rendering functions so core `deeph_metal.physics`
remains strictly `numpy + scipy + h5py`.

Every figure whose required data is absent or insufficient is still written with a clear
`DATA MISSING` label explaining the exact missing requirement, and recorded in
`figures_manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _lazy_import_pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _to_float(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _to_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def load_results_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Read `results.csv` rows into normalized dicts."""
    p = Path(csv_path)
    if not p.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            rows.append(dict(raw))
    return rows


def _render_missing_figure(plt: Any, out_path: Path, title: str, reason: str) -> dict[str, Any]:
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    ax.set_facecolor("#f7f7f7")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#bdbdbd")
        spine.set_linestyle("--")
    ax.text(
        0.5,
        0.58,
        "DATA MISSING (NOT FABRICATED)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#b71c1c",
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        0.40,
        reason,
        ha="center",
        va="center",
        fontsize=10,
        color="#333333",
        wrap=True,
        transform=ax.transAxes,
    )
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {"path": str(out_path), "status": "missing_data", "reason": reason}


def _plot_fig1_hmae_vs_ew(
    plt: Any, rows: Sequence[Mapping[str, Any]], out_path: Path, tolerance_meV: float
) -> dict[str, Any]:
    """Fig 1: H-MAE vs E_W colored by log10(cond_S_max), faceted by material."""
    valid = []
    for r in rows:
        if str(r.get("failure_reason", "")).strip():
            continue
        ew = _to_float(r.get("E_W_meV"))
        hmae = _to_float(r.get("H_MAE_aligned_meV"))
        if not np.isfinite(hmae):
            hmae = _to_float(r.get("H_MAE_raw_meV"))
        cond = _to_float(r.get("cond_S_max"))
        if np.isfinite(ew) and np.isfinite(hmae):
            valid.append((str(r.get("material", "unknown")), hmae, ew, cond))

    if not valid:
        return _render_missing_figure(
            plt,
            out_path,
            "Figure 1: H-MAE vs Near-Fermi Spectral Error E_W",
            "No valid rows with finite H_MAE and E_W_meV in results.csv.",
        )

    materials = sorted({v[0] for v in valid})
    n_mat = len(materials)
    fig, axes = plt.subplots(
        1, n_mat, figsize=(5.2 * n_mat, 4.4), dpi=150, squeeze=False, constrained_layout=True
    )
    sc = None
    for idx, mat in enumerate(materials):
        ax = axes[0, idx]
        pts = [v for v in valid if v[0] == mat]
        xs = np.array([p[1] for p in pts], dtype=np.float64)
        ys = np.array([p[2] for p in pts], dtype=np.float64)
        cs = np.array([np.log10(max(p[3], 1.0)) if np.isfinite(p[3]) else 0.0 for p in pts], dtype=np.float64)
        sc = ax.scatter(xs, ys, c=cs, cmap="viridis", s=38, alpha=0.85, edgecolors="k", linewidths=0.4)
        ax.axhline(tolerance_meV, color="#c62828", linestyle="--", linewidth=1.1, label=f"tol={tolerance_meV:g} meV")
        ax.set_xlabel("H-MAE aligned (meV)")
        ax.set_ylabel("Near-Fermi E_W (meV)")
        ax.set_title(f"{mat} (n={len(pts)})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.88)
        cbar.set_label("log10(cond_S_max)")
    fig.suptitle("Figure 1: When Is Matrix-Element MAE Unreliable?", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {"path": str(out_path), "status": "rendered", "n_points": len(valid), "materials": materials}


def _plot_fig2_gaps_vs_error(
    plt: Any,
    rows: Sequence[Mapping[str, Any]],
    details: Mapping[str, Any] | None,
    out_path: Path,
) -> dict[str, Any]:
    """Fig 2: Intra-cluster & inter-cluster gaps vs energy & subspace error (controlling residual norm)."""
    pts = []
    if details:
        for entry in details.values():
            if not isinstance(entry, Mapping):
                continue
            r = entry.get("row", {})
            d = entry.get("details", {})
            gaps = d.get("cluster_gaps", {})
            sub = d.get("subspace", {})
            intra = _to_float(gaps.get("intra_gap_min_meV"))
            inter = _to_float(gaps.get("inter_gap_min_meV"))
            ew = _to_float(r.get("E_W_meV"))
            perr = _to_float(r.get("projector_error"))
            da = _to_float(sub.get("delta_A_norm_max_eV"))
            if np.isfinite(ew) and (np.isfinite(intra) or np.isfinite(inter)):
                pts.append((intra, inter, ew, perr, da))

    if not pts:
        for r in rows:
            intra = _to_float(r.get("intra_gap_min_meV"))
            inter = _to_float(r.get("inter_gap_min_meV"))
            ew = _to_float(r.get("E_W_meV"))
            perr = _to_float(r.get("projector_error"))
            da = _to_float(r.get("delta_A_norm_max_eV"))
            if np.isfinite(ew) and (np.isfinite(intra) or np.isfinite(inter)):
                pts.append((intra, inter, ew, perr, da))

    if not pts:
        return _render_missing_figure(
            plt,
            out_path,
            "Figure 2: Intra/Inter-Cluster Gaps vs Energy & Subspace Error",
            "Missing cluster gap diagnostics (`intra_gap_min_meV`, `inter_gap_min_meV`).\n"
            "Pass --details-json from evaluator.py (T05/T06 perturbation study).",
        )

    arr = np.array(pts, dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)

    # Panel A: Intra-cluster min gap vs E_W
    m_intra = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 2])
    if np.any(m_intra):
        axes[0].scatter(arr[m_intra, 0], arr[m_intra, 2], s=36, alpha=0.85, color="#1565c0")
        axes[0].set_xlabel("Min intra-cluster gap (meV)")
        axes[0].set_ylabel("Near-Fermi E_W (meV)")
        axes[0].set_title("Intra-cluster gap vs E_W")
        axes[0].grid(True, alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, "PANEL MISSING: no finite intra_gap_min_meV", ha="center", va="center", transform=axes[0].transAxes)

    # Panel B: Inter-cluster min gap vs projector_error
    m_inter = np.isfinite(arr[:, 1]) & np.isfinite(arr[:, 3])
    if np.any(m_inter):
        axes[1].scatter(arr[m_inter, 1], arr[m_inter, 3], s=36, alpha=0.85, color="#2e7d32")
        axes[1].set_xlabel("Min inter-cluster gap (meV)")
        axes[1].set_ylabel("Subspace projector error")
        axes[1].set_title("Inter-cluster gap vs Projector Error")
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "PANEL MISSING: no finite inter_gap_min_meV", ha="center", va="center", transform=axes[1].transAxes)

    fig.suptitle("Figure 2: What Does Near-Degeneracy Change?", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {"path": str(out_path), "status": "rendered", "n_points": len(pts)}


def _plot_fig3_e2_vs_e8(
    plt: Any, rows: Sequence[Mapping[str, Any]], out_path: Path, tolerance_meV: float
) -> dict[str, Any]:
    """Fig 3: Per-structure E_2 vs E_8 (or paired low/high action) with 4 quadrants."""
    by_key: dict[tuple[str, int], dict[int, float]] = {}
    for r in rows:
        if str(r.get("failure_reason", "")).strip():
            continue
        sid = str(r.get("structure_id", ""))
        seed = _to_int(r.get("seed"), 0)
        K = _to_int(r.get("K"), 1)
        ew = _to_float(r.get("E_W_meV"))
        if sid and np.isfinite(ew):
            by_key.setdefault((sid, seed), {})[K] = ew

    paired = [(v[2], v[8]) for v in by_key.values() if 2 in v and 8 in v]
    xlabel, ylabel = "E_W at K=2 (meV)", "E_W at K=8 (meV)"

    if not paired:
        return _render_missing_figure(
            plt,
            out_path,
            "Figure 3: Per-Structure E_2 vs E_8 (Fixable / Unfixable / Harmed / Good)",
            "No paired structures with both K=2 and K=8 rows found in results.csv (requires T07/T09).",
        )

    e2 = np.array([p[0] for p in paired], dtype=np.float64)
    e8 = np.array([p[1] for p in paired], dtype=np.float64)
    tol = float(tolerance_meV)
    n_fix = int(np.sum((e2 > tol) & (e8 <= tol)))
    n_unfix = int(np.sum((e2 > tol) & (e8 > tol)))
    n_harm = int(np.sum((e2 <= tol) & (e8 > tol)))
    n_good = int(np.sum((e2 <= tol) & (e8 <= tol)))

    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=150)
    lim = max(float(np.max(e2)), float(np.max(e8)), tol * 1.5) * 1.1
    ax.plot([0, lim], [0, lim], color="#757575", linestyle=":", linewidth=1.0, label="E_8 = E_2")
    ax.axvline(tol, color="#c62828", linestyle="--", linewidth=1.1)
    ax.axhline(tol, color="#c62828", linestyle="--", linewidth=1.1)
    ax.scatter(e2, e8, s=42, alpha=0.85, color="#1976d2", edgecolors="k", linewidths=0.4)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"Figure 3: Fixable={n_fix} | Unfixable={n_unfix} | Harmed={n_harm} | Good={n_good}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {
        "path": str(out_path),
        "status": "rendered",
        "n_paired": len(paired),
        "quadrants": {"fixable": n_fix, "unfixable": n_unfix, "harmed": n_harm, "good": n_good},
    }


def _plot_fig4_cost_vs_risk(
    plt: Any, rows: Sequence[Mapping[str, Any]], out_path: Path, tolerance_meV: float
) -> dict[str, Any]:
    """Fig 4: Real wall-clock ms vs exceed-tolerance rate across actions + oracle bound."""
    by_action: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if str(r.get("failure_reason", "")).strip():
            continue
        act = f"{r.get('action', 'direct')}_K{_to_int(r.get('K'), 1)}"
        t_ms = _to_float(r.get("total_ms"))
        ew = _to_float(r.get("E_W_meV"))
        if np.isfinite(t_ms) and np.isfinite(ew):
            by_action.setdefault(act, []).append((t_ms, float(ew > tolerance_meV)))

    if len(by_action) < 2:
        return _render_missing_figure(
            plt,
            out_path,
            "Figure 4: Compute Cost (ms) vs Exceed-Tolerance Risk",
            f"Requires >= 2 distinct actions/policies in results.csv to compare cost-risk trade-offs "
            f"(found {len(by_action)}).",
        )

    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=150)
    pts = []
    for act, vals in sorted(by_action.items()):
        mean_ms = float(np.mean([v[0] for v in vals]))
        risk = float(np.mean([v[1] for v in vals]))
        pts.append((mean_ms, risk, act, len(vals)))
    pts.sort(key=lambda x: x[0])

    ax.plot([p[0] for p in pts], [p[1] for p in pts], "--o", color="#455a64", label="Fixed actions / mixture hull")
    for mean_ms, risk, act, n in pts:
        ax.annotate(f"{act} (n={n})", (mean_ms, risk), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    ax.set_xlabel("Mean end-to-end latency (ms / structure)")
    ax.set_ylabel(f"Exceed-tolerance rate P(E_W > {tolerance_meV:g} meV)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Figure 4: Real Compute Cost vs Target Spectral Risk", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {"path": str(out_path), "status": "rendered", "n_actions": len(pts)}


def _plot_fig5_divergence_signals(
    plt: Any, rows: Sequence[Mapping[str, Any]], out_path: Path
) -> dict[str, Any]:
    """Fig 5: Within-stratum D_M, D_PP, D_PQ vs near-Fermi risk E_W."""
    signals = ("D_M", "D_PP", "D_PQ")
    extracted: dict[str, list[tuple[float, float]]] = {s: [] for s in signals}
    for r in rows:
        if str(r.get("failure_reason", "")).strip():
            continue
        ew = _to_float(r.get("E_W_meV"))
        if not np.isfinite(ew):
            continue
        for s in signals:
            val = _to_float(r.get(s))
            if np.isfinite(val):
                extracted[s].append((val, ew))

    if all(len(v) == 0 for v in extracted.values()):
        return _render_missing_figure(
            plt,
            out_path,
            "Figure 5: Divergence Signals (D_M, D_PP, D_PQ) vs Spectral Risk",
            "No finite D_M, D_PP, or D_PQ values in results.csv (requires multi-step loop / T08-T11).",
        )

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), dpi=150)
    for ax, s in zip(axes, signals):
        pts = extracted[s]
        if pts:
            xs = np.array([p[0] for p in pts], dtype=np.float64)
            ys = np.array([p[1] for p in pts], dtype=np.float64)
            ax.scatter(xs, ys, s=34, alpha=0.85, color="#6a1b9a")
            ax.set_xlabel(s)
            ax.set_ylabel("Near-Fermi E_W (meV)")
            ax.set_title(f"{s} vs E_W (n={len(pts)})")
            ax.grid(True, alpha=0.3)
        else:
            ax.set_facecolor("#f7f7f7")
            ax.text(0.5, 0.5, f"PANEL MISSING\nNo finite {s}", ha="center", va="center", transform=ax.transAxes, color="#b71c1c")
            ax.set_title(s)
    fig.suptitle("Figure 5: Predictive Value of Step & Subspace Divergence Signals", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {"path": str(out_path), "status": "rendered", "counts": {k: len(v) for k, v in extracted.items()}}


def _plot_fig6_failure_cases(
    plt: Any,
    rows: Sequence[Mapping[str, Any]],
    case_studies: Mapping[str, Any] | None,
    out_path: Path,
) -> dict[str, Any]:
    """Fig 6: Extreme failure cases with zoomed bands/occupations if provided."""
    if case_studies and isinstance(case_studies.get("cases"), list) and case_studies["cases"]:
        cases = case_studies["cases"][:3]
        fig, axes = plt.subplots(1, len(cases), figsize=(4.8 * len(cases), 4.4), dpi=150, squeeze=False)
        for idx, case in enumerate(cases):
            ax = axes[0, idx]
            k_dist = np.asarray(case.get("k_dist", []), dtype=np.float64)
            e_ref = np.asarray(case.get("e_ref", []), dtype=np.float64)
            e_pred = np.asarray(case.get("e_pred", []), dtype=np.float64)
            if k_dist.size > 0 and e_ref.ndim == 2 and e_pred.shape == e_ref.shape:
                for b in range(e_ref.shape[1]):
                    ax.plot(k_dist, e_ref[:, b], color="#212121", linewidth=1.2, label="DFT ref" if b == 0 else None)
                    ax.plot(k_dist, e_pred[:, b], color="#d32f2f", linestyle="--", linewidth=1.0, label="Pred" if b == 0 else None)
                ax.axhline(0.0, color="#1976d2", linestyle=":", linewidth=0.9)
                ax.set_xlabel("k-path")
                ax.set_ylabel("E - E_F (eV)")
                ax.set_title(str(case.get("structure_id", f"Case {idx+1}")))
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, "PANEL MISSING: incomplete band arrays", ha="center", va="center", transform=ax.transAxes)
        fig.suptitle("Figure 6: Extreme Failure Case Band Comparison", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return {"path": str(out_path), "status": "rendered", "n_cases": len(cases)}

    # Without zoomed band arrays, do not fabricate bands; report clearly as missing data
    valid_ews = [
        (str(r.get("structure_id", "?")), _to_float(r.get("E_W_meV")))
        for r in rows
        if np.isfinite(_to_float(r.get("E_W_meV")))
    ]
    top_note = ""
    if valid_ews:
        valid_ews.sort(key=lambda x: x[1], reverse=True)
        top_str = ", ".join(f"{sid} ({ew:.2f} meV)" for sid, ew in valid_ews[:3])
        top_note = f"\nWorst observed structures in results.csv: {top_str}"
    return _render_missing_figure(
        plt,
        out_path,
        "Figure 6: Extreme Failure Cases (Zoomed Bands & Occupations)",
        "Missing zoomed k-path band arrays (`case_studies_json` not provided)." + top_note,
    )


def generate_all_figures(
    results_csv: str | Path,
    out_dir: str | Path,
    *,
    tolerance_meV: float = 10.0,
    details_json: str | Path | None = None,
    case_studies_json: str | Path | None = None,
) -> dict[str, Any]:
    """Generate §6.3 Figures 1-6 into `out_dir` and write `figures_manifest.json`."""
    plt = _lazy_import_pyplot()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = load_results_csv(results_csv)
    details = json.loads(Path(details_json).read_text(encoding="utf-8")) if details_json and Path(details_json).is_file() else None
    cases = json.loads(Path(case_studies_json).read_text(encoding="utf-8")) if case_studies_json and Path(case_studies_json).is_file() else None

    manifest: dict[str, Any] = {
        "results_csv": str(results_csv),
        "n_rows": len(rows),
        "tolerance_meV": float(tolerance_meV),
        "figures": {
            "fig1_hmae_vs_ew": _plot_fig1_hmae_vs_ew(plt, rows, out / "fig1_hmae_vs_ew.png", tolerance_meV),
            "fig2_gaps_vs_error": _plot_fig2_gaps_vs_error(plt, rows, details, out / "fig2_gaps_vs_error.png"),
            "fig3_e2_vs_e8": _plot_fig3_e2_vs_e8(plt, rows, out / "fig3_e2_vs_e8.png", tolerance_meV),
            "fig4_cost_vs_risk": _plot_fig4_cost_vs_risk(plt, rows, out / "fig4_cost_vs_risk.png", tolerance_meV),
            "fig5_divergence_signals": _plot_fig5_divergence_signals(plt, rows, out / "fig5_divergence_signals.png"),
            "fig6_failure_cases": _plot_fig6_failure_cases(plt, rows, cases, out / "fig6_failure_cases.png"),
        },
    }
    (out / "figures_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate §6.3 Figures 1-6 from results.csv")
    parser.add_argument("--results-csv", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--tolerance-mev", type=float, default=10.0)
    parser.add_argument("--details-json", type=str, default=None)
    parser.add_argument("--case-studies-json", type=str, default=None)
    args = parser.parse_args(argv)
    manifest = generate_all_figures(
        args.results_csv,
        args.out_dir,
        tolerance_meV=args.tolerance_mev,
        details_json=args.details_json,
        case_studies_json=args.case_studies_json,
    )
    rendered = sum(1 for f in manifest["figures"].values() if f["status"] == "rendered")
    missing = len(manifest["figures"]) - rendered
    print(f"Generated 6 figures in {args.out_dir} ({rendered} rendered, {missing} missing_data)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
