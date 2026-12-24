#!/usr/bin/env python3
"""Render real §6.3 Figure 6 (extreme failure & counterexample band/occupation zooms).

Runs directly on the compute host containing the DFT reference and predicted HDF5
directories (NEVER copies raw HDF5 files), computes FP64 full-BZ Fermi levels and
high-symmetry k-path bands + near-Fermi DOS + k-resolved occupation counts, and writes:
  - `<out-png>` (3-column x 2-row zoomed band + occupation/DOS comparison figure)
  - `<out-json>` (compact derived scalar/curve summary, zero raw matrices)
  - Optionally updates `<figures-manifest>` to mark `fig6_failure_cases` as `rendered`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deeph_metal.physics.io import load_deeph_structure
from deeph_metal.physics.spectral import (
    assemble_bloch_matrix,
    compute_dos_error,
    generate_kmesh,
    solve_fermi_level,
    solve_generalized_eigen,
)


# Standard 3D BZ high-symmetry path in fractional reciprocal coordinates
HIGH_SYM_NODES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    (r"$\Gamma$", (0.0, 0.0, 0.0)),
    ("X", (0.5, 0.0, 0.0)),
    ("M", (0.5, 0.5, 0.0)),
    (r"$\Gamma$", (0.0, 0.0, 0.0)),
    ("R", (0.5, 0.5, 0.5)),
    ("X", (0.5, 0.0, 0.0)),
)


def build_kpath(
    rlat: np.ndarray,
    nodes: Sequence[tuple[str, tuple[float, float, float]]] = HIGH_SYM_NODES,
    points_per_segment: int = 24,
) -> tuple[np.ndarray, np.ndarray, list[float], list[str]]:
    """Construct fractional k-points, cumulative Cartesian distance, and tick locations."""
    kpts_list: list[np.ndarray] = []
    dist_list: list[float] = []
    tick_pos: list[float] = [0.0]
    tick_labels: list[str] = [nodes[0][0]]
    cum_d = 0.0

    for seg in range(len(nodes) - 1):
        k0 = np.asarray(nodes[seg][1], dtype=np.float64)
        k1 = np.asarray(nodes[seg + 1][1], dtype=np.float64)
        dk_cart = float(np.linalg.norm(rlat @ (k1 - k0)))
        start_i = 0 if seg == 0 else 1
        for i in range(start_i, points_per_segment + 1):
            t = i / float(points_per_segment)
            kpts_list.append((1.0 - t) * k0 + t * k1)
            if i > start_i or seg > 0:
                cum_d += dk_cart / float(points_per_segment)
            dist_list.append(cum_d)
        tick_pos.append(cum_d)
        tick_labels.append(nodes[seg + 1][0])

    return np.asarray(kpts_list, dtype=np.float64), np.asarray(dist_list, dtype=np.float64), tick_pos, tick_labels


def _find_pred_h5(pred_run_dir: Path, structure_id: str) -> Path:
    safe = structure_id.replace("/", "__")
    base = structure_id.split("/")[-1]
    for pattern in (
        f"outputs/*/dft/{safe}/hamiltonian*.h5",
        f"outputs/*/{safe}/hamiltonian*.h5",
        f"outputs/*/dft/{structure_id}/hamiltonian*.h5",
        f"outputs/{safe}/hamiltonian*.h5",
        f"outputs/*/dft/{base}/hamiltonian*.h5",
    ):
        hits = sorted(pred_run_dir.glob(pattern))
        if hits:
            return hits[-1]
    # Fallback recursive search
    for p in pred_run_dir.rglob("hamiltonian*.h5"):
        if p.parent.name in {safe, base}:
            return p
    raise FileNotFoundError(f"Could not locate predicted hamiltonian*.h5 for {structure_id} under {pred_run_dir}")


def _solve_bands_on_kpoints(H_R: Mapping[Any, Any], S_R: Mapping[Any, Any], n_ao: int, kpts: np.ndarray) -> np.ndarray:
    eps = np.empty((kpts.shape[0], n_ao), dtype=np.float64)
    for ik in range(kpts.shape[0]):
        S_k = assemble_bloch_matrix(S_R, kpts[ik], n_ao)
        H_k = assemble_bloch_matrix(H_R, kpts[ik], n_ao)
        ev, _, _ = solve_generalized_eigen(H_k, S_k, eigvals_only=True)
        eps[ik] = ev
    return eps


def compute_case_study(
    structure_id: str,
    *,
    dft_root: Path,
    manifest_row: Mapping[str, str],
    results_rows: Sequence[Mapping[str, str]],
    baseline_dir: Path,
    baseline_action: str,
    strong_dir: Path,
    strong_action: str,
    kmesh: tuple[int, int, int] = (6, 6, 6),
    smearing_eV: float = 0.05,
    window_eV: float = 0.25,
    points_per_segment: int = 24,
) -> dict[str, Any]:
    """Compute full-BZ Fermi levels, k-path bands, occupation counts, and near-Fermi DOS for one case."""
    rel = manifest_row.get("source_relpath") or structure_id
    ref_dir = dft_root / rel
    n_elec = float(manifest_row["n_electrons"])

    ref = load_deeph_structure(ref_dir, symmetrize=False, hermitian_tol=1e-3, n_electrons_override=n_elec)
    base_h5 = _find_pred_h5(baseline_dir, structure_id).resolve()
    strong_h5 = _find_pred_h5(strong_dir, structure_id).resolve()
    pred_base = load_deeph_structure(
        ref_dir, h_file=str(base_h5), symmetrize=False, hermitian_tol=1e-3, n_electrons_override=n_elec
    )
    pred_strong = load_deeph_structure(
        ref_dir, h_file=str(strong_h5), symmetrize=False, hermitian_tol=1e-3, n_electrons_override=n_elec
    )

    # Full-BZ Fermi levels using identical S_R and kmesh
    kmesh_pts, kmesh_w = generate_kmesh(kmesh)
    eps_mesh_ref = _solve_bands_on_kpoints(ref.H_R, ref.S_R, ref.n_ao, kmesh_pts)
    eps_mesh_base = _solve_bands_on_kpoints(pred_base.H_R, ref.S_R, ref.n_ao, kmesh_pts)
    eps_mesh_strong = _solve_bands_on_kpoints(pred_strong.H_R, ref.S_R, ref.n_ao, kmesh_pts)

    mu_ref = solve_fermi_level(eps_mesh_ref, kmesh_w, n_elec, smearing_eV=smearing_eV, spinful=ref.spinful)
    mu_base = solve_fermi_level(eps_mesh_base, kmesh_w, n_elec, smearing_eV=smearing_eV, spinful=ref.spinful)
    mu_strong = solve_fermi_level(eps_mesh_strong, kmesh_w, n_elec, smearing_eV=smearing_eV, spinful=ref.spinful)

    # High-symmetry k-path bands
    kpath, kdist, tick_pos, tick_labels = build_kpath(ref.rlat, points_per_segment=points_per_segment)
    e_path_ref = _solve_bands_on_kpoints(ref.H_R, ref.S_R, ref.n_ao, kpath) - mu_ref
    e_path_base = _solve_bands_on_kpoints(pred_base.H_R, ref.S_R, ref.n_ao, kpath) - mu_base
    e_path_strong = _solve_bands_on_kpoints(pred_strong.H_R, ref.S_R, ref.n_ao, kpath) - mu_strong

    # Keep only bands that ever enter [-1.0, +1.0] eV along the path for compact JSON
    band_mask = (
        np.any(np.abs(e_path_ref) <= 1.0, axis=0)
        | np.any(np.abs(e_path_base) <= 1.0, axis=0)
        | np.any(np.abs(e_path_strong) <= 1.0, axis=0)
    )
    if not np.any(band_mask):
        band_mask = np.ones(ref.n_ao, dtype=bool)

    # K-resolved occupied band count along path
    occ_ref = np.sum(e_path_ref <= 0.0, axis=1)
    occ_base = np.sum(e_path_base <= 0.0, axis=1)
    occ_strong = np.sum(e_path_strong <= 0.0, axis=1)

    # Pull official results.csv metrics for exact caption consistency
    def _lookup(act: str) -> dict[str, float]:
        for r in results_rows:
            if r.get("structure_id") == structure_id and r.get("action") == act:
                return {
                    "H_MAE_aligned_meV": float(r["H_MAE_aligned_meV"]),
                    "E_W_meV": float(r["E_W_meV"]),
                    "E95_meV": float(r["E95_meV"]),
                    "cond_S_max": float(r["cond_S_max"]),
                    "occupation_mismatch": float(r["occupation_mismatch"]),
                }
        return {}

    # Near-Fermi DOS curve on [-0.5, 0.5] eV from full BZ mesh
    dos_grid = np.linspace(-0.5, 0.5, 161)
    eta = 0.04
    g_s = 1.0 if ref.spinful else 2.0
    pref = g_s / (np.sqrt(2.0 * np.pi) * eta)

    def _dos_curve(e_mesh: np.ndarray) -> list[float]:
        out = []
        inv_2eta2 = 0.5 / (eta * eta)
        for eg in dos_grid:
            diff = eg - e_mesh
            out.append(float(pref * np.sum(kmesh_w[:, None] * np.exp(-diff * diff * inv_2eta2))))
        return out

    return {
        "structure_id": structure_id,
        "material": manifest_row.get("material") or manifest_row.get("formula") or "unknown",
        "formula": manifest_row.get("formula", ""),
        "metal_class": manifest_row.get("metal_class", ""),
        "split": manifest_row.get("split", ""),
        "n_ao": int(ref.n_ao),
        "n_electrons": float(n_elec),
        "window_eV": float(window_eV),
        "baseline_action": baseline_action,
        "strong_action": strong_action,
        "metrics_baseline": _lookup(baseline_action),
        "metrics_strong": _lookup(strong_action),
        "k_dist": kdist.tolist(),
        "tick_pos": tick_pos,
        "tick_labels": tick_labels,
        "e_ref": e_path_ref[:, band_mask].tolist(),
        "e_base": e_path_base[:, band_mask].tolist(),
        "e_strong": e_path_strong[:, band_mask].tolist(),
        "occ_diff_base": (occ_base - occ_ref).astype(int).tolist(),
        "occ_diff_strong": (occ_strong - occ_ref).astype(int).tolist(),
        "dos_grid_eV": dos_grid.tolist(),
        "dos_ref": _dos_curve(eps_mesh_ref - mu_ref),
        "dos_base": _dos_curve(eps_mesh_base - mu_base),
        "dos_strong": _dos_curve(eps_mesh_strong - mu_strong),
        "dos_err_strong": compute_dos_error(
            eps_mesh_ref - mu_ref, eps_mesh_strong - mu_strong, kmesh_w, window_eV=window_eV, spinful=ref.spinful
        ),
    }


def render_fig6_png(cases: Sequence[Mapping[str, Any]], out_png: Path) -> None:
    """Render 3-column x 2-row Figure 6: zoomed near-Fermi bands + DOS/occupation mismatch."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    n_cases = len(cases)
    fig, axes = plt.subplots(2, n_cases, figsize=(5.4 * n_cases, 7.6), dpi=170, squeeze=False, gridspec_kw={"height_ratios": [1.55, 1.0]})

    for col, c in enumerate(cases):
        ax_b = axes[0, col]
        ax_d = axes[1, col]

        kd = np.asarray(c["k_dist"], dtype=np.float64)
        er = np.asarray(c["e_ref"], dtype=np.float64)
        eb = np.asarray(c["e_base"], dtype=np.float64)
        es = np.asarray(c["e_strong"], dtype=np.float64)
        W = float(c["window_eV"])

        # Highlight primary evaluation window [-W, +W]
        ax_b.axhspan(-W, W, color="#fff8e1", alpha=0.85, zorder=0, label=f"Window ±{W:g} eV")
        ax_b.axhline(0.0, color="#546e7a", linestyle=":", linewidth=1.0, zorder=1)
        for tp in c["tick_pos"]:
            ax_b.axvline(tp, color="#cfd8dc", linewidth=0.8, zorder=0)

        for b in range(er.shape[1]):
            ax_b.plot(kd, er[:, b], color="#111111", linewidth=1.45, alpha=0.92, label="DFT Ref" if b == 0 else None, zorder=3)
            ax_b.plot(kd, eb[:, b], color="#1565c0", linestyle=":", linewidth=1.25, alpha=0.85, label=f"Baseline ({c['baseline_action']})" if b == 0 else None, zorder=4)
            ax_b.plot(kd, es[:, b], color="#c62828", linestyle="--", linewidth=1.25, alpha=0.90, label=f"Strongest ({c['strong_action']})" if b == 0 else None, zorder=5)

        # Shade k-points where occupation count differs for strongest model
        occ_ds = np.asarray(c["occ_diff_strong"], dtype=int)
        occ_db = np.asarray(c["occ_diff_base"], dtype=int)
        for ik in range(len(kd)):
            if occ_ds[ik] != 0:
                ax_b.axvline(kd[ik], color="#ffcdd2", alpha=0.35, linewidth=2.0, zorder=1)

        ax_b.set_xlim(kd[0], kd[-1])
        ax_b.set_ylim(-0.6, 0.6)
        ax_b.set_xticks(c["tick_pos"])
        ax_b.set_xticklabels(c["tick_labels"], fontsize=9.5)
        if col == 0:
            ax_b.set_ylabel(r"$E - \mu$ (eV)", fontsize=10.5)

        ms = c.get("metrics_strong", {})
        mb = c.get("metrics_baseline", {})
        amp_s = ms.get("E_W_meV", float("nan")) / max(ms.get("H_MAE_aligned_meV", 1e-6), 1e-6)
        title_top = f"{c['formula']} ({c['structure_id'].split('/')[-1]}, N_ao={c['n_ao']})"
        subtitle = (
            f"{c['strong_action']}: H-MAE={ms.get('H_MAE_aligned_meV', float('nan')):.2f} meV, "
            f"E_W={ms.get('E_W_meV', float('nan')):.1f} meV ({amp_s:.0f}×)\n"
            f"{c['baseline_action']}: H-MAE={mb.get('H_MAE_aligned_meV', float('nan')):.2f} meV, "
            f"E_W={mb.get('E_W_meV', float('nan')):.1f} meV | κ(S)={ms.get('cond_S_max', float('nan')):.0f}"
        )
        ax_b.set_title(title_top + "\n" + subtitle, fontsize=9.2, fontweight="bold", pad=6)
        if col == 0:
            ax_b.legend(fontsize=7.8, loc="upper right", framealpha=0.92)

        # Bottom panel: Near-Fermi DOS comparison + k-path occupation mismatch badge
        eg = np.asarray(c["dos_grid_eV"], dtype=np.float64)
        ax_d.axvspan(-W, W, color="#fff8e1", alpha=0.85, zorder=0)
        ax_d.axvline(0.0, color="#546e7a", linestyle=":", linewidth=1.0)
        ax_d.plot(eg, c["dos_ref"], color="#111111", linewidth=1.5, label="DFT Ref DOS")
        ax_d.plot(eg, c["dos_base"], color="#1565c0", linestyle=":", linewidth=1.3, label=f"{c['baseline_action']} DOS")
        ax_d.plot(eg, c["dos_strong"], color="#c62828", linestyle="--", linewidth=1.3, label=f"{c['strong_action']} DOS")
        ax_d.set_xlim(-0.5, 0.5)
        ax_d.set_xlabel(r"$E - \mu$ (eV)", fontsize=10)
        if col == 0:
            ax_d.set_ylabel("DOS (states / eV / cell)", fontsize=9.5)
        n_occ_mis_s = int(np.sum(occ_ds != 0))
        n_occ_mis_b = int(np.sum(occ_db != 0))
        ax_d.text(
            0.03,
            0.93,
            f"BZ occ mismatch: {ms.get('occupation_mismatch', 0.0)*100:.1f}% ({c['strong_action']}), "
            f"{mb.get('occupation_mismatch', 0.0)*100:.1f}% ({c['baseline_action']})\n"
            f"Path ΔN_occ≠0 k-pts: {n_occ_mis_s}/{len(kd)} ({c['strong_action']}), {n_occ_mis_b}/{len(kd)} ({c['baseline_action']})",
            transform=ax_d.transAxes,
            ha="left",
            va="top",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cfd8dc", "alpha": 0.9},
        )
        ax_d.grid(True, alpha=0.28)
        if col == 0:
            ax_d.legend(fontsize=7.8, loc="lower right", framealpha=0.92)

    fig.suptitle(
        "Figure 6: Real MP-12k Metal Extreme Failure & Low-H-MAE Counterexample Band / DOS Zooms",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render real §6.3 Figure 6 counterexample & failure band zooms")
    p.add_argument("--manifest-csv", required=True)
    p.add_argument("--results-csv", required=True)
    p.add_argument("--dft-root", required=True)
    p.add_argument("--baseline-dir", required=True)
    p.add_argument("--baseline-action", default="adamw")
    p.add_argument("--strong-dir", required=True)
    p.add_argument("--strong-action", default="prefix")
    p.add_argument("--cases", nargs="+", required=True, help="List of structure_ids (strictly non-locked_test)")
    p.add_argument("--kmesh", type=int, nargs=3, default=[6, 6, 6])
    p.add_argument("--out-png", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--figures-manifest", default=None, help="Optional figures_manifest.json to update")
    args = p.parse_args(argv)

    with Path(args.manifest_csv).open("r", encoding="utf-8", newline="") as f:
        m_rows = {r["structure_id"]: dict(r) for r in csv.DictReader(f)}
    with Path(args.results_csv).open("r", encoding="utf-8", newline="") as f:
        r_rows = [dict(r) for r in csv.DictReader(f)]

    # Strict locked_test refusal
    for sid in args.cases:
        if sid not in m_rows:
            raise KeyError(f"structure_id {sid!r} not in {args.manifest_csv}")
        if m_rows[sid].get("split", "").strip() == "locked_test":
            raise PermissionError(f"Refusing to plot locked_test structure {sid!r}!")

    cases_out = [
        compute_case_study(
            sid,
            dft_root=Path(args.dft_root),
            manifest_row=m_rows[sid],
            results_rows=r_rows,
            baseline_dir=Path(args.baseline_dir),
            baseline_action=args.baseline_action,
            strong_dir=Path(args.strong_dir),
            strong_action=args.strong_action,
            kmesh=(int(args.kmesh[0]), int(args.kmesh[1]), int(args.kmesh[2])),
        )
        for sid in args.cases
    ]

    out_png = Path(args.out_png)
    render_fig6_png(cases_out, out_png)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"cases": cases_out}, indent=2) + "\n", encoding="utf-8")

    if args.figures_manifest and Path(args.figures_manifest).is_file():
        mf_path = Path(args.figures_manifest)
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        mf.setdefault("figures", {})["fig6_failure_cases"] = {
            "path": str(out_png),
            "status": "rendered",
            "n_cases": len(cases_out),
            "structure_ids": list(args.cases),
        }
        mf_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")

    print(f"[fig6] Rendered {len(cases_out)} real cases -> {out_png} ({out_png.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
