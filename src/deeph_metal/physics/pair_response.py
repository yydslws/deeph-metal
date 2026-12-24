"""Truth-free two-prediction occupation-response scores (B+C run, §3.1-3.2, T30).

Input is strictly: two predicted Hamiltonians, one overlap S(k), k weights, electron count.
No reference Hamiltonian, reference Fermi level, reference window or label is accepted.

All matrices are Lowdin-orthogonalised, A_k = S_k^{-1/2} H_k S_k^{-1/2}, so H -> H + c S is A -> A + c I.
Scores returned (names are fixed by reports/bc_v1/protocol.yaml):

    U_resp          primary, symmetrised two-anchor first-order occupation response (dimensionless)
    U_resp_a/_b     single-anchor versions (anchor a = the deployed output model)
    U_nodmu         gauge removed but no global delta-mu correction (ablation)
    U_kmu           delta-mu solved per k (negative control: violates global electron count)
    U_exact         exact difference of the two predicted density matrices (C3)
    D_orth_meV      gauge-removed orthogonalised matrix disagreement, RMS per orbital (C1)
    D_band_meV      mean |e_a - e_b| over the union of both predicted windows (C2)
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.linalg as la

from .spectral import (
    IllConditionedOverlapError,
    assemble_bloch_matrix,
    build_response_kernel_G,
    compute_overlap_inv_sqrt,
    fermi_dirac,
    fermi_dirac_derivative,
    orthogonalize_hamiltonian,
    solve_fermi_level,
)

SCORE_NAMES = (
    "U_resp", "U_resp_a", "U_resp_b", "U_nodmu", "U_kmu", "U_exact", "D_orth_meV", "D_band_meV",
)


def _hermitian(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.complex128)
    return 0.5 * (A + A.conj().T)


def _anchor_response(
    e: np.ndarray, U: Sequence[np.ndarray], dA: Sequence[np.ndarray], w: np.ndarray, tau: float, denom_tol: float
) -> dict[str, Any]:
    """Weighted squared response norms for one anchor. `e` is (n_k, n) relative to the anchor's own mu."""
    fp = fermi_dirac_derivative(e, tau)
    diag = np.empty_like(e)
    B: list[np.ndarray] = []
    for ik, u in enumerate(U):
        b = u.conj().T @ dA[ik] @ u
        B.append(b)
        diag[ik] = np.real(np.diagonal(b))
    den = float(np.sum(w[:, None] * fp))
    ok = abs(den) > denom_tol
    dmu = float(np.sum(w[:, None] * fp * diag) / den) if ok else float("nan")

    n = e.shape[1]
    ix = np.arange(n)
    sq = sq0 = sqk = 0.0
    dn = 0.0
    for ik, b in enumerate(B):
        G2 = build_response_kernel_G(e[ik], tau) ** 2
        g2d = G2[ix, ix]
        base = float(np.sum(G2 * np.abs(b) ** 2))
        # only the diagonal depends on the scalar shift
        def shifted(m: float) -> float:
            return base + float(np.sum(g2d * ((diag[ik] - m) ** 2 - diag[ik] ** 2)))
        sq0 += w[ik] * base
        if ok:
            sq += w[ik] * shifted(dmu)
            dn += w[ik] * float(np.sum(fp[ik] * (diag[ik] - dmu)))
        dk = float(np.sum(fp[ik]))
        sqk += w[ik] * shifted(float(np.sum(fp[ik] * diag[ik]) / dk) if abs(dk) > denom_tol else 0.0)
    return {
        "sq": max(sq, 0.0) if ok else float("nan"), "sq_nodmu": max(sq0, 0.0), "sq_kmu": max(sqk, 0.0),
        "dmu_eV": dmu, "denominator": den, "valid": ok, "particle_residual": float(dn) if ok else float("nan"),
    }


def score_orthogonal_pair(
    A_a: Sequence[np.ndarray],
    A_b: Sequence[np.ndarray],
    k_weights: np.ndarray,
    n_electrons: float,
    *,
    tau_eV: float = 0.05,
    window_eV: float = 0.25,
    spinful: bool = False,
    denom_tol: float = 1e-12,
    eig: tuple[Sequence[tuple[np.ndarray, np.ndarray]], Sequence[tuple[np.ndarray, np.ndarray]]] | None = None,
) -> dict[str, Any]:
    """Score one structure from two orthogonalised predictions. Never returns NaN as "low risk".

    `eig` optionally supplies cached per-k (eigenvalues, eigenvectors) of A_a and A_b; the caller then
    accounts for the diagonalisation time separately.
    """
    if len(A_a) != len(A_b) or len(A_a) == 0:
        raise ValueError("A_a and A_b must be non-empty and have equal length")
    w = np.asarray(k_weights, dtype=np.float64).ravel()
    if w.size != len(A_a) or np.any(w < 0) or not np.sum(w) > 0:
        raise ValueError("k_weights must be non-negative and match the number of k points")
    w = w / np.sum(w)
    A = [[_hermitian(x) for x in A_a], [_hermitian(x) for x in A_b]]
    n = A[0][0].shape[0]
    if any(x.shape != (n, n) for s in A for x in s):
        raise ValueError("incompatible matrix shapes: refusing to pad (mark structure incompatible)")
    if not all(np.isfinite(x).all() for s in A for x in s):
        raise ValueError("non-finite matrix elements")

    t: dict[str, float] = {}
    eps, U, mu = [], [], []
    for s, tag in ((0, "a"), (1, "b")):
        t0 = time.perf_counter()
        sol = [la.eigh(x) for x in A[s]] if eig is None else list(eig[s])
        eps.append(np.stack([x[0] for x in sol]))
        U.append([x[1] for x in sol])
        mu.append(solve_fermi_level(eps[s], w, n_electrons, smearing_eV=tau_eV, spinful=spinful))
        t[f"eig_{tag}_ms"] = 1e3 * (time.perf_counter() - t0)
    e = [eps[0] - mu[0], eps[1] - mu[1]]

    t0 = time.perf_counter()
    c = float(sum(w[k] * np.real(np.trace(A[1][k] - A[0][k])) for k in range(w.size)) / n)
    eye = np.eye(n)
    dA = [A[1][k] - A[0][k] - c * eye for k in range(w.size)]
    D_orth = np.sqrt(sum(w[k] * np.sum(np.abs(dA[k]) ** 2) for k in range(w.size)) / n)
    t["matrix_ms"] = 1e3 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    ra = _anchor_response(e[0], U[0], dA, w, tau_eV, denom_tol)
    t["resp_a_ms"] = 1e3 * (time.perf_counter() - t0)
    t0 = time.perf_counter()
    rb = _anchor_response(e[1], U[1], [-x for x in dA], w, tau_eV, denom_tol)
    t["resp_b_ms"] = 1e3 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    ex = 0.0
    fa, fb = fermi_dirac(e[0], tau_eV), fermi_dirac(e[1], tau_eV)
    for k in range(w.size):
        # ||Ua fa Ua^+ - Ub fb Ub^+||_F^2, evaluated from the overlap of the eigenvectors
        M = np.abs(U[0][k].conj().T @ U[1][k]) ** 2
        ex += w[k] * float(np.sum(M * (fa[k][:, None] - fb[k][None, :]) ** 2))
    t["exact_ms"] = 1e3 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    win_a, win_b = np.abs(e[0]) <= window_eV, np.abs(e[1]) <= window_eV
    union = win_a | win_b
    ww = np.broadcast_to(w[:, None], e[0].shape)
    ws = float(np.sum(ww[union]))
    D_band = float(np.sum(ww[union] * np.abs(e[0] - e[1])[union]) / ws) if ws > 0 else float("nan")
    t["band_ms"] = 1e3 * (time.perf_counter() - t0)

    reasons = []
    if not (ra["valid"] and rb["valid"]):
        reasons.append("response_denominator_too_small")
    if not win_a.any():
        reasons.append("empty_predicted_window_a")
    if not win_b.any():
        reasons.append("empty_predicted_window_b")
    rt = lambda x: float(np.sqrt(x / n))
    return {
        "U_resp": rt(0.5 * (ra["sq"] + rb["sq"])),
        "U_resp_a": rt(ra["sq"]),
        "U_resp_b": rt(rb["sq"]),
        "U_nodmu": rt(0.5 * (ra["sq_nodmu"] + rb["sq_nodmu"])),
        "U_kmu": rt(0.5 * (ra["sq_kmu"] + rb["sq_kmu"])),
        "U_exact": rt(ex),
        "D_orth_meV": 1e3 * float(D_orth),
        "D_band_meV": 1e3 * D_band,
        "n_window_a": float(np.sum(ww[win_a])),
        "n_window_b": float(np.sum(ww[win_b])),
        "dos_ef_pred": float(-ra["denominator"] * (1.0 if spinful else 2.0)),
        "gauge_shift_eV": c,
        "dmu_a_meV": 1e3 * ra["dmu_eV"],
        "dmu_b_meV": 1e3 * rb["dmu_eV"],
        "dmu_exact_meV": 1e3 * (mu[1] - mu[0] - c),
        "particle_residual_a": ra["particle_residual"],
        "particle_residual_b": rb["particle_residual"],
        "score_valid": not reasons,
        "reason": ";".join(reasons),
        "n_orb": n,
        "tau_eV": float(tau_eV),
        "timing": t,
    }


def score_realspace_pair(
    H_a: Mapping[tuple[int, int, int], Any],
    H_b: Mapping[tuple[int, int, int], Any],
    S: Mapping[tuple[int, int, int], Any],
    kpoints: np.ndarray,
    k_weights: np.ndarray,
    n_electrons: float,
    *,
    taus_eV: Sequence[float] = (0.05,),
    window_eV: float = 0.25,
    spinful: bool = False,
    support_tol: float = 0.0,
) -> list[dict[str, Any]]:
    """Fourier transform, orthogonalise with a shared S and score at each temperature."""
    cells_a, cells_b = set(H_a), set(H_b)
    miss = len(cells_a ^ cells_b) / max(len(cells_a | cells_b), 1)
    base = {"missing_cell_fraction": float(miss)}
    if miss > support_tol:
        return [dict(base, score_valid=False, reason="incompatible_support", tau_eV=float(x), timing={}) for x in taus_eV]
    n = next(iter(H_a.values())).shape[0]
    t0 = time.perf_counter()
    A_a, A_b, cond = [], [], 0.0
    try:
        for k in np.asarray(kpoints):
            _, Si, ci = compute_overlap_inv_sqrt(assemble_bloch_matrix(S, k, n))
            cond = max(cond, ci.cond)
            A_a.append(orthogonalize_hamiltonian(assemble_bloch_matrix(H_a, k, n), Si))
            A_b.append(orthogonalize_hamiltonian(assemble_bloch_matrix(H_b, k, n), Si))
    except IllConditionedOverlapError as exc:
        return [dict(base, score_valid=False, reason=f"overlap_not_positive_definite:{exc}", tau_eV=float(x), timing={}) for x in taus_eV]
    prep = 1e3 * (time.perf_counter() - t0)
    out = []
    for tau in taus_eV:
        r = score_orthogonal_pair(A_a, A_b, k_weights, n_electrons, tau_eV=tau, window_eV=window_eV, spinful=spinful)
        r.update(base, cond_S_max=float(cond))
        r["timing"]["fourier_orth_ms"] = prep
        out.append(r)
    return out
