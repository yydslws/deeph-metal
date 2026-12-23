"""Bloch spectral analysis, near-Fermi metrics, subspace diagnostics, and Route B response operator.

Core numerical dependencies: strictly `numpy` and `scipy` (FP64 / complex128).
Implements §3.2, §3.3, and §4.B of the DeepH Metal Electronic Structure Research Plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.linalg as la
import scipy.optimize as opt
import scipy.sparse as sp


class IllConditionedOverlapError(RuntimeError):
    """Raised when S(k) is non-positive-definite or severely ill-conditioned."""


# ---------------------------------------------------------------------------
# K-mesh & Bloch assembly
# ---------------------------------------------------------------------------


def generate_kmesh(
    grid: tuple[int, int, int] = (6, 6, 6),
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Generate uniform full-BZ fractional k-points `(n_k, 3)` and uniform weights `(n_k,)`."""
    nx, ny, nz = (int(grid[0]), int(grid[1]), int(grid[2]))
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"kmesh dimensions must be positive integers, got {grid}")
    sx, sy, sz = (float(shift[0]), float(shift[1]), float(shift[2]))
    kx = (np.arange(nx, dtype=np.float64) + sx) / nx
    ky = (np.arange(ny, dtype=np.float64) + sy) / ny
    kz = (np.arange(nz, dtype=np.float64) + sz) / nz
    gx, gy, gz = np.meshgrid(kx, ky, kz, indexing="ij")
    kpoints = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    weights = np.full(kpoints.shape[0], 1.0 / kpoints.shape[0], dtype=np.float64)
    return kpoints, weights


def assemble_bloch_matrix(
    blocks: Mapping[tuple[int, int, int], sp.spmatrix | np.ndarray],
    kpt: np.ndarray,
    n_ao: int,
    *,
    enforce_hermitian: bool = False,
) -> np.ndarray:
    """Assemble dense complex128 Bloch matrix M(k) = sum_R exp(i 2*pi k.R) M(R)."""
    k = np.asarray(kpt, dtype=np.float64).reshape(3)
    out = np.zeros((n_ao, n_ao), dtype=np.complex128)
    two_pi_i = 2.0j * np.pi
    for r, mat in blocks.items():
        phase = np.exp(two_pi_i * (k[0] * r[0] + k[1] * r[1] + k[2] * r[2]))
        if sp.issparse(mat):
            out += phase * mat.toarray()
        else:
            out += phase * np.asarray(mat, dtype=np.complex128)
    if enforce_hermitian:
        out = 0.5 * (out + out.conj().T)
    return out


# ---------------------------------------------------------------------------
# Overlap conditioning, orthogonalization, and FP64 generalized eigensolver
# ---------------------------------------------------------------------------


@dataclass
class OverlapConditioning:
    """Conditioning summary for a single Bloch overlap matrix S(k)."""

    lambda_min: float
    lambda_max: float
    cond: float
    is_pd: bool
    is_ill_conditioned: bool


def analyze_overlap_conditioning(
    S_k: np.ndarray,
    *,
    min_eig_tol: float = 1e-10,
    cond_warn_tol: float = 1e6,
) -> tuple[OverlapConditioning, np.ndarray, np.ndarray]:
    """Diagonalize Hermitian S(k) to obtain exact conditioning and eigendecomposition.

    Returns `(conditioning, eigvals, eigvecs)` where `S_k = eigvecs @ diag(eigvals) @ eigvecs^H`.
    """
    S_herm = 0.5 * (np.asarray(S_k, dtype=np.complex128) + np.asarray(S_k, dtype=np.complex128).conj().T)
    evals, evecs = la.eigh(S_herm)
    lmin = float(evals[0])
    lmax = float(evals[-1])
    is_pd = lmin > min_eig_tol
    cond = float(lmax / lmin) if lmin > 0.0 else float("inf")
    is_ill = (not is_pd) or (cond >= cond_warn_tol)
    return OverlapConditioning(lmin, lmax, cond, is_pd, is_ill), evals, evecs


def compute_overlap_inv_sqrt(
    S_k: np.ndarray,
    *,
    min_eig_tol: float = 1e-10,
    cond_warn_tol: float = 1e6,
) -> tuple[np.ndarray, np.ndarray, OverlapConditioning]:
    """Compute symmetric Löwdin factors S^{1/2} and S^{-1/2} in FP64/complex128.

    Raises `IllConditionedOverlapError` if S(k) is not positive definite (`lambda_min <= min_eig_tol`).
    """
    cond_info, evals, evecs = analyze_overlap_conditioning(
        S_k, min_eig_tol=min_eig_tol, cond_warn_tol=cond_warn_tol
    )
    if not cond_info.is_pd:
        raise IllConditionedOverlapError(
            f"Overlap matrix S(k) is not positive definite: lambda_min={cond_info.lambda_min:.3e} <= {min_eig_tol:.3e}"
        )
    sqrt_e = np.sqrt(evals)
    inv_sqrt_e = 1.0 / sqrt_e
    S_half = (evecs * sqrt_e) @ evecs.conj().T
    S_inv_half = (evecs * inv_sqrt_e) @ evecs.conj().T
    return S_half, S_inv_half, cond_info


def orthogonalize_hamiltonian(H_k: np.ndarray, S_inv_half: np.ndarray) -> np.ndarray:
    """Compute symmetric orthogonalized Hamiltonian A_k = S_k^{-1/2} H_k S_k^{-1/2}."""
    A_k = S_inv_half @ np.asarray(H_k, dtype=np.complex128) @ S_inv_half
    return 0.5 * (A_k + A_k.conj().T)


def solve_generalized_eigen(
    H_k: np.ndarray,
    S_k: np.ndarray,
    *,
    min_eig_tol: float = 1e-10,
    cond_warn_tol: float = 1e6,
    eigvals_only: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, OverlapConditioning]:
    """Solve H_k C_k = S_k C_k E_k in FP64 via scipy.linalg.eigh (Cholesky).

    Returns `(eigvals, eigvecs_or_None, overlap_conditioning)`.
    """
    S_arr = np.asarray(S_k, dtype=np.complex128)
    H_arr = np.asarray(H_k, dtype=np.complex128)
    cond_info, _, _ = analyze_overlap_conditioning(
        S_arr, min_eig_tol=min_eig_tol, cond_warn_tol=cond_warn_tol
    )
    if not cond_info.is_pd:
        raise IllConditionedOverlapError(
            f"Overlap matrix S(k) is not positive definite: lambda_min={cond_info.lambda_min:.3e}"
        )
    S_herm = 0.5 * (S_arr + S_arr.conj().T)
    H_herm = 0.5 * (H_arr + H_arr.conj().T)
    if eigvals_only:
        evals = la.eigh(H_herm, S_herm, eigvals_only=True)
        return np.asarray(evals, dtype=np.float64), None, cond_info
    evals, evecs = la.eigh(H_herm, S_herm, eigvals_only=False)
    return np.asarray(evals, dtype=np.float64), np.asarray(evecs, dtype=np.complex128), cond_info


# ---------------------------------------------------------------------------
# Fermi-Dirac occupation & chemical potential mu solver
# ---------------------------------------------------------------------------


def fermi_dirac(x: np.ndarray | float, tau: float) -> np.ndarray:
    """Numerically stable Fermi-Dirac function f_tau(x) = 1 / (1 + exp(x / tau))."""
    if tau <= 0.0:
        arr = np.asarray(x, dtype=np.float64)
        return np.where(arr < 0.0, 1.0, np.where(arr > 0.0, 0.0, 0.5))
    z = np.asarray(x, dtype=np.float64) / float(tau)
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    ez_neg = np.exp(-z[pos])
    out[pos] = ez_neg / (1.0 + ez_neg)
    ez_pos = np.exp(z[~pos])
    out[~pos] = 1.0 / (1.0 + ez_pos)
    return out


def fermi_dirac_derivative(x: np.ndarray | float, tau: float) -> np.ndarray:
    """Exact derivative f'_tau(x) = -(1 / tau) * f_tau(x) * (1 - f_tau(x))."""
    if tau <= 0.0:
        raise ValueError("tau must be strictly positive for smooth Fermi-Dirac derivative")
    f = fermi_dirac(x, tau)
    return -(1.0 / float(tau)) * f * (1.0 - f)


def solve_fermi_level(
    eigvals: np.ndarray,
    k_weights: np.ndarray,
    n_electrons: float,
    *,
    smearing_eV: float = 0.05,
    spinful: bool = False,
    xtol: float = 1e-12,
) -> float:
    """Solve chemical potential mu from electron count N(mu) = g_s sum_{k,n} w_k f_sigma(e_{kn} - mu).

    Parameters
    ----------
    eigvals:
        Array of shape `(n_k, n_orb)` containing eigenvalues in eV.
    k_weights:
        Array of shape `(n_k,)` summing to 1.0 (normalized internally).
    n_electrons:
        Target valence electron count per unit cell.
    smearing_eV:
        Fermi-Dirac smearing temperature in eV (`> 0`).
    spinful:
        If False, spin degeneracy `g_s = 2.0`; if True, `g_s = 1.0`.
    """
    e = np.asarray(eigvals, dtype=np.float64)
    if e.ndim != 2:
        raise ValueError(f"eigvals must be 2D (n_k, n_orb), got shape {e.shape}")
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    if w.shape[0] != e.shape[0]:
        raise ValueError(f"k_weights length {w.shape[0]} != n_k {e.shape[0]}")
    w = w / float(np.sum(w))
    g_s = 1.0 if spinful else 2.0
    max_electrons = g_s * e.shape[1]
    if not (0.0 < float(n_electrons) < max_electrons):
        raise ValueError(
            f"n_electrons={n_electrons} must lie strictly in (0, {max_electrons}) for n_orb={e.shape[1]}, spinful={spinful}"
        )
    sigma = float(smearing_eV)
    if sigma <= 0.0:
        raise ValueError(f"smearing_eV must be positive, got {sigma}")

    def residual(mu: float) -> float:
        occ = fermi_dirac(e - mu, sigma)
        return float(g_s * np.sum(w[:, None] * occ) - n_electrons)

    pad = max(40.0 * sigma, 2.0)
    lo = float(np.min(e)) - pad
    hi = float(np.max(e)) + pad
    # Expand bracket defensively if needed
    for _ in range(10):
        if residual(lo) <= 0.0 <= residual(hi):
            break
        pad *= 2.0
        lo = float(np.min(e)) - pad
        hi = float(np.max(e)) + pad

    return float(opt.brentq(residual, lo, hi, xtol=xtol, rtol=1e-13, maxiter=200))


def infer_electron_count_from_fermi(
    eigvals: np.ndarray,
    k_weights: np.ndarray,
    fermi_energy_eV: float,
    *,
    smearing_eV: float = 0.05,
    spinful: bool = False,
) -> float:
    """Compute effective electron count N(E_F) from a reference Fermi level."""
    e = np.asarray(eigvals, dtype=np.float64)
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    w = w / float(np.sum(w))
    g_s = 1.0 if spinful else 2.0
    occ = fermi_dirac(e - float(fermi_energy_eV), float(smearing_eV))
    return float(g_s * np.sum(w[:, None] * occ))


# ---------------------------------------------------------------------------
# Near-Fermi spectral metrics, subspace projectors, smooth window, DOS, gaps
# ---------------------------------------------------------------------------


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute weighted quantile q in [0, 1] for 1D values with non-negative weights."""
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if v.size == 0 or float(np.sum(w)) <= 0.0:
        return float("nan")
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cum = np.cumsum(w_s)
    total = float(cum[-1])
    target = float(q) * total
    idx = int(np.searchsorted(cum, target, side="left"))
    idx = min(max(idx, 0), v_s.size - 1)
    return float(v_s[idx])


def compute_near_fermi_energy_metrics(
    e_ref: np.ndarray,
    e_pred: np.ndarray,
    k_weights: np.ndarray,
    *,
    window_eV: float = 0.25,
    tolerance_meV: float = 10.0,
) -> dict[str, Any]:
    """Compute primary metric E_W, E95, rank_delta, occupation_mismatch, and gap fallback.

    Parameters
    ----------
    e_ref, e_pred:
        Gauge-invariant shifted eigenvalues `e = eps - mu` of shape `(n_k, n_orb)`,
        sorted ascending along axis=1 at each k-point.
    k_weights:
        Normalized k-point weights of shape `(n_k,)`.
    """
    er = np.sort(np.asarray(e_ref, dtype=np.float64), axis=1)
    ep = np.sort(np.asarray(e_pred, dtype=np.float64), axis=1)
    if er.shape != ep.shape:
        raise ValueError(f"Eigenvalue shape mismatch: ref {er.shape} vs pred {ep.shape}")
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    w = w / float(np.sum(w))

    W = float(window_eV)
    mask_ref = np.abs(er) <= W
    mask_pred = np.abs(ep) <= W
    abs_diff = np.abs(ep - er)

    weights_2d = np.broadcast_to(w[:, None], er.shape)
    denom = float(np.sum(weights_2d[mask_ref]))
    n_win_states_ref = int(np.sum(mask_ref))
    n_win_states_pred = int(np.sum(mask_pred))
    empty_k_frac = float(np.sum(w[np.sum(mask_ref, axis=1) == 0]))

    if denom > 0.0:
        e_w_eV = float(np.sum(weights_2d[mask_ref] * abs_diff[mask_ref]) / denom)
        e_w_meV = 1000.0 * e_w_eV
        e95_meV = 1000.0 * weighted_quantile(abs_diff[mask_ref], weights_2d[mask_ref], 0.95)
        empty_window = False
        exceeds_tol = bool(e_w_meV > float(tolerance_meV))
    else:
        e_w_eV = float("nan")
        e_w_meV = float("nan")
        e95_meV = float("nan")
        empty_window = True
        exceeds_tol = False

    # Per-k rank delta inside [-W, +W]
    r_ref = np.sum(mask_ref, axis=1).astype(np.float64)
    r_pred = np.sum(mask_pred, axis=1).astype(np.float64)
    rank_delta_abs = float(np.sum(w * np.abs(r_pred - r_ref)))
    rank_delta_signed = float(np.sum(w * (r_pred - r_ref)))

    # Weighted fraction of k-points with mismatched occupied band count
    occ_count_ref = np.sum(er <= 0.0, axis=1)
    occ_count_pred = np.sum(ep <= 0.0, axis=1)
    occupation_mismatch = float(np.sum(w[occ_count_ref != occ_count_pred]))

    # Full-spectrum MAE for regression safety checks
    full_band_mae_meV = 1000.0 * float(np.sum(weights_2d * abs_diff) / er.shape[1])

    # Band-edge / gap diagnostics (especially useful when window is empty, e.g. MoS2)
    vbm_ref = float(np.max(er[er <= 0.0])) if np.any(er <= 0.0) else float("nan")
    cbm_ref = float(np.min(er[er > 0.0])) if np.any(er > 0.0) else float("nan")
    vbm_pred = float(np.max(ep[ep <= 0.0])) if np.any(ep <= 0.0) else float("nan")
    cbm_pred = float(np.min(ep[ep > 0.0])) if np.any(ep > 0.0) else float("nan")
    gap_ref = (cbm_ref - vbm_ref) if (np.isfinite(vbm_ref) and np.isfinite(cbm_ref)) else float("nan")
    gap_pred = (cbm_pred - vbm_pred) if (np.isfinite(vbm_pred) and np.isfinite(cbm_pred)) else float("nan")

    return {
        "window_eV": W,
        "tolerance_meV": float(tolerance_meV),
        "E_W_eV": e_w_eV,
        "E_W_meV": e_w_meV,
        "E95_meV": e95_meV,
        "exceeds_tol": exceeds_tol,
        "empty_window": empty_window,
        "empty_window_k_fraction": empty_k_frac,
        "n_window_states_ref": n_win_states_ref,
        "n_window_states_pred": n_win_states_pred,
        "rank_delta": rank_delta_abs,
        "rank_delta_signed": rank_delta_signed,
        "occupation_mismatch": occupation_mismatch,
        "full_band_mae_meV": full_band_mae_meV,
        "vbm_error_meV": 1000.0 * abs(vbm_pred - vbm_ref) if np.isfinite(vbm_ref) and np.isfinite(vbm_pred) else float("nan"),
        "cbm_error_meV": 1000.0 * abs(cbm_pred - cbm_ref) if np.isfinite(cbm_ref) and np.isfinite(cbm_pred) else float("nan"),
        "band_gap_ref_eV": gap_ref,
        "band_gap_pred_eV": gap_pred,
        "band_gap_error_meV": 1000.0 * abs(gap_pred - gap_ref) if np.isfinite(gap_ref) and np.isfinite(gap_pred) else float("nan"),
    }


def compute_robustness_sweep(
    e_ref: np.ndarray,
    e_pred: np.ndarray,
    k_weights: np.ndarray,
    *,
    windows_eV: Sequence[float] = (0.1, 0.25, 0.5),
    tolerances_meV: Sequence[float] = (5.0, 10.0, 20.0),
) -> dict[str, Any]:
    """Evaluate E_W and exceed-tolerance across §3.3 robustness grid W in {0.1, 0.25, 0.5} & delta in {5, 10, 20}."""
    by_window: dict[str, Any] = {}
    for w_val in windows_eV:
        base = compute_near_fermi_energy_metrics(
            e_ref, e_pred, k_weights, window_eV=float(w_val), tolerance_meV=float(tolerances_meV[0])
        )
        ew = base["E_W_meV"]
        tol_flags = {
            f"delta_{int(d) if float(d).is_integer() else d}meV": (bool(ew > float(d)) if np.isfinite(ew) else False)
            for d in tolerances_meV
        }
        by_window[f"W_{w_val:g}eV"] = {
            "E_W_meV": ew,
            "E95_meV": base["E95_meV"],
            "rank_delta": base["rank_delta"],
            "empty_window": base["empty_window"],
            "exceeds": tol_flags,
        }
    return by_window


def compute_dos_error(
    e_ref: np.ndarray,
    e_pred: np.ndarray,
    k_weights: np.ndarray,
    *,
    window_eV: float = 0.25,
    broadening_eV: float = 0.05,
    n_grid: int = 201,
    spinful: bool = False,
) -> dict[str, float]:
    """Compute Gaussian-broadened near-Fermi DOS MAE, L1 integral error, and DOS(E_F) error."""
    er = np.asarray(e_ref, dtype=np.float64)
    ep = np.asarray(e_pred, dtype=np.float64)
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    w = w / float(np.sum(w))
    g_s = 1.0 if spinful else 2.0
    eta = float(broadening_eV)
    if eta <= 0.0:
        raise ValueError(f"broadening_eV must be positive, got {eta}")

    grid = np.linspace(-float(window_eV), float(window_eV), int(n_grid), dtype=np.float64)
    pref = g_s / (np.sqrt(2.0 * np.pi) * eta)

    def _dos(e_arr: np.ndarray) -> np.ndarray:
        # Stream over energy grid to keep memory small
        dos_vals = np.empty_like(grid)
        inv_2eta2 = 0.5 / (eta * eta)
        for idx, eg in enumerate(grid):
            diff = eg - e_arr
            dos_vals[idx] = pref * float(np.sum(w[:, None] * np.exp(-diff * diff * inv_2eta2)))
        return dos_vals

    dos_ref = _dos(er)
    dos_pred = _dos(ep)
    abs_err = np.abs(dos_pred - dos_ref)
    dos_mae = float(np.mean(abs_err))
    dos_l1 = float(np.trapezoid(abs_err, grid))
    dos_ref_int = float(np.trapezoid(dos_ref, grid))
    dos_rel_l1 = float(dos_l1 / dos_ref_int) if dos_ref_int > 1e-12 else float("nan")

    ef_idx = int(np.argmin(np.abs(grid)))
    dos_ef_ref = float(dos_ref[ef_idx])
    dos_ef_pred = float(dos_pred[ef_idx])
    dos_ef_rel = float(abs(dos_ef_pred - dos_ef_ref) / dos_ef_ref) if dos_ef_ref > 1e-12 else float("nan")
    return {
        "dos_mae_states_per_eV": dos_mae,
        "dos_l1_error": dos_l1,
        "dos_rel_l1_error": dos_rel_l1,
        "dos_at_ef_ref": dos_ef_ref,
        "dos_at_ef_pred": dos_ef_pred,
        "dos_at_ef_rel_error": dos_ef_rel,
    }


def smooth_window_weights(e: np.ndarray, window_eV: float, edge_width_eV: float = 0.025) -> np.ndarray:
    """Smooth window function g(e) = f_tau(e - W) - f_tau(e + W) in (0, 1)."""
    W = float(window_eV)
    tau = float(edge_width_eV)
    return fermi_dirac(e - W, tau) - fermi_dirac(e + W, tau)


def compute_kpoint_subspace_metrics(
    U_ref: np.ndarray,
    e_ref: np.ndarray,
    U_pred: np.ndarray,
    e_pred: np.ndarray,
    *,
    window_eV: float = 0.25,
    smooth_width_eV: float = 0.025,
) -> dict[str, Any]:
    """Compute hard-window projector error (equal/unequal rank + principal angles) and smooth g(A - mu I) error.

    Both `U_ref` and `U_pred` must be orthonormal eigenvectors in the symmetric orthogonalized basis
    (`U = S^{1/2} C`, satisfying `U^H U = I`).
    """
    er = np.asarray(e_ref, dtype=np.float64).ravel()
    ep = np.asarray(e_pred, dtype=np.float64).ravel()
    Ur = np.asarray(U_ref, dtype=np.complex128)
    Up = np.asarray(U_pred, dtype=np.complex128)

    idx_r = np.flatnonzero(np.abs(er) <= float(window_eV))
    idx_p = np.flatnonzero(np.abs(ep) <= float(window_eV))
    r_ref = int(idx_r.size)
    r_pred = int(idx_p.size)

    if r_ref == 0 and r_pred == 0:
        proj_err = float("nan")
        frob_sq = 0.0
        sin_theta_max = float("nan")
        both_empty = True
        equal_rank = True
    else:
        both_empty = False
        equal_rank = r_ref == r_pred
        if r_ref > 0 and r_pred > 0:
            ov = Ur[:, idx_r].conj().T @ Up[:, idx_p]
            svals = la.svdvals(ov)
            svals = np.clip(svals, 0.0, 1.0)
            ov_frob_sq = float(np.sum(svals**2))
            frob_sq = max(0.0, float(r_ref + r_pred) - 2.0 * ov_frob_sq)
            if equal_rank:
                sin_theta_max = float(np.sqrt(max(0.0, 1.0 - float(np.min(svals)) ** 2)))
            else:
                sin_theta_max = 1.0
        else:
            frob_sq = float(r_ref + r_pred)
            sin_theta_max = 1.0
        # Unified normalization: ||P - P_hat||_F^2 / (2r) when equal rank, /(r + r_hat) when unequal
        proj_err = float(frob_sq / float(r_ref + r_pred))

    # Smooth-window operator check: g(A - mu I) = U diag(g(e)) U^H
    gr = smooth_window_weights(er, window_eV, smooth_width_eV)
    gp = smooth_window_weights(ep, window_eV, smooth_width_eV)
    gr_sq = float(np.sum(gr**2))
    gp_sq = float(np.sum(gp**2))
    denom_smooth = gr_sq + gp_sq
    if denom_smooth > 1e-14:
        # ||G_r - G_p||_F^2 = sum g_r^2 + sum g_p^2 - 2 sum_{m,n} g_r(m) g_p(n) |<u_m|v_n>|^2
        full_ov = Ur.conj().T @ Up
        cross = float(np.sum((gr[:, None] * gp[None, :]) * (np.abs(full_ov) ** 2)))
        smooth_frob_sq = max(0.0, denom_smooth - 2.0 * cross)
        smooth_proj_err = float(smooth_frob_sq / denom_smooth)
    else:
        smooth_frob_sq = 0.0
        smooth_proj_err = float("nan")

    return {
        "rank_ref": r_ref,
        "rank_pred": r_pred,
        "rank_delta": abs(r_pred - r_ref),
        "rank_delta_signed": r_pred - r_ref,
        "both_empty": both_empty,
        "equal_rank": equal_rank,
        "projector_frob_sq": frob_sq,
        "projector_error": proj_err,
        "sin_theta_max": sin_theta_max,
        "smooth_projector_frob_sq": smooth_frob_sq,
        "smooth_projector_error": smooth_proj_err,
    }


def compute_cluster_gaps(
    e_ref: np.ndarray,
    k_weights: np.ndarray,
    *,
    window_eV: float = 0.25,
) -> dict[str, float]:
    """Compute intra-cluster min gap and inter-cluster gap around the reference near-Fermi window."""
    er = np.sort(np.asarray(e_ref, dtype=np.float64), axis=1)
    n_k, n_orb = er.shape
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    w = w / float(np.sum(w))

    intra_gaps: list[float] = []
    intra_w: list[float] = []
    inter_gaps: list[float] = []
    inter_w: list[float] = []

    for ik in range(n_k):
        idx = np.flatnonzero(np.abs(er[ik]) <= float(window_eV))
        if idx.size >= 2:
            diffs = np.diff(er[ik, idx])
            intra_gaps.append(float(np.min(diffs)))
            intra_w.append(float(w[ik]))
        if idx.size >= 1:
            candidates: list[float] = []
            lo = int(idx[0])
            hi = int(idx[-1])
            if lo > 0:
                candidates.append(float(er[ik, lo] - er[ik, lo - 1]))
            if hi < n_orb - 1:
                candidates.append(float(er[ik, hi + 1] - er[ik, hi]))
            if candidates:
                inter_gaps.append(min(candidates))
                inter_w.append(float(w[ik]))

    def _agg(vals: list[float], wts: list[float]) -> tuple[float, float]:
        if not vals:
            return float("nan"), float("nan")
        arr = np.asarray(vals, dtype=np.float64)
        wa = np.asarray(wts, dtype=np.float64)
        return 1000.0 * float(np.min(arr)), 1000.0 * float(np.sum(wa * arr) / np.sum(wa))

    intra_min_meV, intra_mean_meV = _agg(intra_gaps, intra_w)
    inter_min_meV, inter_mean_meV = _agg(inter_gaps, inter_w)
    return {
        "intra_gap_min_meV": intra_min_meV,
        "intra_gap_mean_meV": intra_mean_meV,
        "inter_gap_min_meV": inter_min_meV,
        "inter_gap_mean_meV": inter_mean_meV,
    }


def compute_realspace_h_mae(
    H_ref_R: Mapping[tuple[int, int, int], sp.spmatrix | np.ndarray],
    H_pred_R: Mapping[tuple[int, int, int], sp.spmatrix | np.ndarray],
    S_R: Mapping[tuple[int, int, int], sp.spmatrix | np.ndarray],
) -> dict[str, float]:
    """Compute raw and global-gauge-aligned real-space H-MAE (meV) over the union support.

    Global gauge alignment solves min_c sum_R ||(H_pred(R) - c S(R)) - H_ref(R)||_F^2
    so a pure shift H_pred = H_ref + c S yields H_MAE_aligned_meV == 0 strictly.
    """
    all_cells = sorted(set(H_ref_R.keys()) | set(H_pred_R.keys()))
    if not all_cells:
        return {
            "H_MAE_raw_meV": float("nan"),
            "H_MAE_aligned_meV": float("nan"),
            "global_gauge_shift_eV": 0.0,
            "n_compared_entries": 0,
        }

    # Pass 1: find least-squares global scalar shift c minimizing ||dH - c S||_F^2
    num = 0.0
    den = 0.0
    raw_abs_sum = 0.0
    n_entries = 0

    sample = next(iter(H_ref_R.values()))
    shape = sample.shape

    def _to_csc(m: sp.spmatrix | np.ndarray | None) -> sp.csc_matrix:
        if m is None:
            return sp.csc_matrix(shape, dtype=np.complex128)
        return m.tocsc().astype(np.complex128) if sp.issparse(m) else sp.csc_matrix(m, dtype=np.complex128)

    for r in all_cells:
        hr = _to_csc(H_ref_R.get(r))
        hp = _to_csc(H_pred_R.get(r))
        sr = _to_csc(S_R.get(r))
        dh = (hp - hr).tocsc()

        # Union sparsity pattern of hr, hp, sr for consistent denominator
        union_mask = (hr != 0) + (hp != 0)
        n_cell = int(union_mask.nnz)
        if n_cell == 0 and dh.nnz == 0:
            continue
        n_entries += max(n_cell, int(dh.nnz))
        if dh.nnz > 0:
            raw_abs_sum += float(np.sum(np.abs(dh.data)))
        if sr.nnz > 0:
            num += float(np.real(dh.conj().multiply(sr).sum()))
            den += float(np.sum(np.abs(sr.data) ** 2))

    c_opt = float(num / den) if den > 1e-15 else 0.0

    # Pass 2: compute aligned MAE with H_pred - c_opt * S
    aligned_abs_sum = 0.0
    aligned_entries = 0
    for r in all_cells:
        hr = _to_csc(H_ref_R.get(r))
        hp = _to_csc(H_pred_R.get(r))
        sr = _to_csc(S_R.get(r))
        dh_al = (hp - c_opt * sr - hr).tocsc()
        union_mask = (hr != 0) + (hp != 0) + ((sr != 0) if abs(c_opt) > 0.0 else 0)
        n_cell = int(union_mask.nnz)
        if n_cell == 0 and dh_al.nnz == 0:
            continue
        aligned_entries += max(n_cell, int(dh_al.nnz))
        if dh_al.nnz > 0:
            aligned_abs_sum += float(np.sum(np.abs(dh_al.data)))

    raw_mae_meV = 1000.0 * (raw_abs_sum / n_entries) if n_entries > 0 else 0.0
    aligned_mae_meV = 1000.0 * (aligned_abs_sum / aligned_entries) if aligned_entries > 0 else 0.0
    return {
        "H_MAE_raw_meV": float(raw_mae_meV),
        "H_MAE_aligned_meV": float(aligned_mae_meV),
        "global_gauge_shift_eV": c_opt,
        "n_compared_entries": int(n_entries),
    }


# ---------------------------------------------------------------------------
# Route A projected divergence features (D_PP, D_PQ)
# ---------------------------------------------------------------------------


def compute_projected_step_divergence(
    delta_A_steps: Sequence[np.ndarray],
    U_window: np.ndarray,
) -> dict[str, float]:
    """Compute step-wise RMS of ||P dA_j P||_F (D_PP) and ||(I-P) dA_j P||_F (D_PQ) for Route A (§4.A).

    Parameters
    ----------
    delta_A_steps:
        Sequence of orthogonalized per-step deviations `dA_j = A_j - A_bar` (already gauge-centered).
    U_window:
        Orthonormal columns `(n_ao, r)` spanning the coarse near-Fermi subspace `P = U_window U_window^H`.
    """
    if not delta_A_steps or U_window.shape[1] == 0:
        return {"D_PP": float("nan"), "D_PQ": float("nan")}
    U = np.asarray(U_window, dtype=np.complex128)
    pp_sq: list[float] = []
    pq_sq: list[float] = []
    for dA in delta_A_steps:
        dA_arr = np.asarray(dA, dtype=np.complex128)
        dA_U = dA_arr @ U  # (n_ao, r)
        Ut_dA_U = U.conj().T @ dA_U  # (r, r)
        # ||P dA P||_F^2 = ||U^H dA U||_F^2
        n_pp_sq = float(np.sum(np.abs(Ut_dA_U) ** 2))
        # ||(I - P) dA P||_F^2 = ||dA U||_F^2 - ||U^H dA U||_F^2
        n_total_sq = float(np.sum(np.abs(dA_U) ** 2))
        n_pq_sq = max(0.0, n_total_sq - n_pp_sq)
        pp_sq.append(n_pp_sq)
        pq_sq.append(n_pq_sq)
    return {
        "D_PP": float(np.sqrt(np.mean(pp_sq))),
        "D_PQ": float(np.sqrt(np.mean(pq_sq))),
    }


# ---------------------------------------------------------------------------
# Route B response operator G_mn & Delta-mu first-order verification (T10, §4.B)
# ---------------------------------------------------------------------------


def build_response_kernel_G(
    e_k: np.ndarray,
    tau_eV: float,
    *,
    deg_eps: float | None = None,
) -> np.ndarray:
    """Construct the Fermi-Dirac difference-quotient response matrix G_mn (§4.B).

    G_mn = [f_tau(e_m) - f_tau(e_n)] / (e_m - e_n)   if |e_m - e_n| > eps,
         = f'_tau((e_m + e_n) / 2)                    otherwise.

    Finite and smooth in the exact degenerate limit e_m == e_n.
    """
    e = np.asarray(e_k, dtype=np.float64).ravel()
    tau = float(tau_eV)
    if tau <= 0.0:
        raise ValueError(f"tau_eV must be positive, got {tau}")
    eps = float(deg_eps) if deg_eps is not None else max(1e-7 * tau, 1e-10)

    f = fermi_dirac(e, tau)
    de = e[:, None] - e[None, :]
    mid = 0.5 * (e[:, None] + e[None, :])
    near_deg = np.abs(de) <= eps

    G = np.empty((e.size, e.size), dtype=np.float64)
    # Safe division on non-degenerate entries
    safe_de = np.where(near_deg, 1.0, de)
    G_diff = (f[:, None] - f[None, :]) / safe_de
    G_deriv = fermi_dirac_derivative(mid, tau)
    G[:] = np.where(near_deg, G_deriv, G_diff)
    return G


def compute_route_b_response(
    e_ref_list: Sequence[np.ndarray],
    U_ref_list: Sequence[np.ndarray],
    delta_A_list: Sequence[np.ndarray],
    k_weights: np.ndarray,
    *,
    tau_eV: float = 0.05,
    include_delta_mu: bool = True,
    remove_global_gauge: bool = False,
    denom_tol: float = 1e-12,
    deg_eps: float | None = None,
) -> dict[str, Any]:
    """Compute Route B response loss L_resp, shared Delta-mu, and first-order Delta-f matrices (§4.B).

    Parameters
    ----------
    e_ref_list:
        List of length `n_k` of reference shifted energies `e*_k = eps*_k - mu*` (eV).
    U_ref_list:
        List of length `n_k` of reference orthonormal eigenvectors `U*_k` (`A*_k U*_k = U*_k diag(eps*_k)`).
    delta_A_list:
        List of length `n_k` of orthogonalized perturbations `dA_k = A_hat_k - A*_k`.
    k_weights:
        Array of k-point weights summing to 1.
    """
    n_k = len(e_ref_list)
    if not (len(U_ref_list) == n_k and len(delta_A_list) == n_k):
        raise ValueError("e_ref_list, U_ref_list, and delta_A_list must have equal length")
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    if w.size != n_k:
        raise ValueError(f"k_weights length {w.size} != n_k {n_k}")
    w = w / float(np.sum(w))

    # Optional global gauge removal: subtract weighted trace mean across k
    global_c = 0.0
    if remove_global_gauge:
        tr_sum = 0.0
        dim_sum = 0.0
        for ik in range(n_k):
            dA = np.asarray(delta_A_list[ik], dtype=np.complex128)
            tr_sum += float(w[ik] * np.real(np.trace(dA)))
            dim_sum += float(w[ik] * dA.shape[0])
        global_c = tr_sum / dim_sum if dim_sum > 0.0 else 0.0

    B_list: list[np.ndarray] = []
    for ik in range(n_k):
        U = np.asarray(U_ref_list[ik], dtype=np.complex128)
        dA = np.asarray(delta_A_list[ik], dtype=np.complex128)
        if global_c != 0.0:
            dA = dA - global_c * np.eye(dA.shape[0], dtype=np.complex128)
        B_k = U.conj().T @ dA @ U
        B_list.append(B_k)

    # First-order chemical potential shift (shared real scalar across all k)
    mu_num = 0.0
    mu_den = 0.0
    for ik in range(n_k):
        fp = fermi_dirac_derivative(e_ref_list[ik], tau_eV)
        diag_B = np.real(np.diag(B_list[ik]))
        mu_num += float(w[ik] * np.sum(fp * diag_B))
        mu_den += float(w[ik] * np.sum(fp))

    delta_mu_valid = bool(abs(mu_den) > float(denom_tol))
    if include_delta_mu and delta_mu_valid:
        delta_mu = float(mu_num / mu_den)
    else:
        delta_mu = 0.0

    loss_resp = 0.0
    delta_F_eigen: list[np.ndarray] = []
    delta_rho_ao: list[np.ndarray] = []
    for ik in range(n_k):
        G_k = build_response_kernel_G(e_ref_list[ik], tau_eV, deg_eps=deg_eps)
        B_eff = B_list[ik] - delta_mu * np.eye(B_list[ik].shape[0], dtype=np.complex128)
        dF_k = G_k * B_eff
        loss_resp += float(w[ik] * np.sum(np.abs(dF_k) ** 2))
        U = np.asarray(U_ref_list[ik], dtype=np.complex128)
        delta_F_eigen.append(dF_k)
        delta_rho_ao.append(U @ dF_k @ U.conj().T)

    return {
        "loss_resp": float(loss_resp),
        "delta_mu": float(delta_mu),
        "delta_mu_valid": delta_mu_valid,
        "delta_mu_denominator": float(mu_den),
        "global_gauge_removed_eV": float(global_c),
        "delta_F_eigen": delta_F_eigen,
        "delta_rho_ao": delta_rho_ao,
    }


def verify_first_order_occupation_response(
    A_ref_list: Sequence[np.ndarray],
    delta_A_list: Sequence[np.ndarray],
    k_weights: np.ndarray,
    n_electrons: float,
    *,
    tau_eV: float = 0.05,
    spinful: bool = False,
    alphas: Sequence[float] = (1.0, 1e-1, 1e-2, 1e-3),
) -> dict[str, Any]:
    """T10 numerical verification helper: compare first-order Route B response vs exact finite difference.

    For each scaling factor `alpha` in `alphas`, compares:
    - First-order `alpha * delta_mu` vs exact `mu(A* + alpha dA) - mu(A*)`
    - First-order `alpha * delta_rho_k` vs exact `f_tau(A* + alpha dA - mu_hat I) - f_tau(A* - mu* I)`
    """
    n_k = len(A_ref_list)
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    w = w / float(np.sum(w))

    eps_ref_list: list[np.ndarray] = []
    U_ref_list: list[np.ndarray] = []
    for A in A_ref_list:
        A_h = 0.5 * (np.asarray(A, dtype=np.complex128) + np.asarray(A, dtype=np.complex128).conj().T)
        ev, U = la.eigh(A_h)
        eps_ref_list.append(ev)
        U_ref_list.append(U)
    eps_ref = np.stack(eps_ref_list, axis=0)
    mu_ref = solve_fermi_level(eps_ref, w, n_electrons, smearing_eV=tau_eV, spinful=spinful)
    e_ref_list = [eps_ref[ik] - mu_ref for ik in range(n_k)]

    rho_ref_list = [
        (U_ref_list[ik] * fermi_dirac(e_ref_list[ik], tau_eV)) @ U_ref_list[ik].conj().T
        for ik in range(n_k)
    ]

    # Unit-scale first-order response
    resp = compute_route_b_response(
        e_ref_list, U_ref_list, delta_A_list, w, tau_eV=tau_eV, include_delta_mu=True
    )

    records: list[dict[str, float]] = []
    for alpha in alphas:
        a = float(alpha)
        eps_pert_list: list[np.ndarray] = []
        U_pert_list: list[np.ndarray] = []
        for ik in range(n_k):
            Ap = np.asarray(A_ref_list[ik], dtype=np.complex128) + a * np.asarray(delta_A_list[ik], dtype=np.complex128)
            Ap = 0.5 * (Ap + Ap.conj().T)
            ev, U = la.eigh(Ap)
            eps_pert_list.append(ev)
            U_pert_list.append(U)
        eps_pert = np.stack(eps_pert_list, axis=0)
        mu_pert = solve_fermi_level(eps_pert, w, n_electrons, smearing_eV=tau_eV, spinful=spinful)

        exact_dmu = float(mu_pert - mu_ref)
        pred_dmu = float(a * resp["delta_mu"])
        dmu_abs_err = abs(pred_dmu - exact_dmu)
        dmu_rel_err = dmu_abs_err / abs(exact_dmu) if abs(exact_dmu) > 1e-15 else dmu_abs_err

        rem_sq = 0.0
        exact_sq = 0.0
        for ik in range(n_k):
            rho_p = (U_pert_list[ik] * fermi_dirac(eps_pert[ik] - mu_pert, tau_eV)) @ U_pert_list[ik].conj().T
            exact_drho = rho_p - rho_ref_list[ik]
            pred_drho = a * resp["delta_rho_ao"][ik]
            rem_sq += float(w[ik] * np.sum(np.abs(exact_drho - pred_drho) ** 2))
            exact_sq += float(w[ik] * np.sum(np.abs(exact_drho) ** 2))
        rem_norm = float(np.sqrt(rem_sq))
        exact_norm = float(np.sqrt(exact_sq))
        rel_err = rem_norm / exact_norm if exact_norm > 1e-15 else rem_norm

        records.append(
            {
                "alpha": a,
                "exact_delta_mu": exact_dmu,
                "pred_delta_mu": pred_dmu,
                "delta_mu_abs_err": dmu_abs_err,
                "delta_mu_rel_err": dmu_rel_err,
                "exact_drho_rms": exact_norm,
                "remainder_drho_rms": rem_norm,
                "drho_rel_err": rel_err,
            }
        )

    return {
        "mu_ref_eV": mu_ref,
        "delta_mu_valid": resp["delta_mu_valid"],
        "unit_delta_mu": resp["delta_mu"],
        "unit_loss_resp": resp["loss_resp"],
        "scaling": records,
    }
