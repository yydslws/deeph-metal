"""Five property distances between two Hamiltonians sharing one overlap, one k mesh and one electron count.

A_k = X_k H_k X_k with X_k = S_k^{-1/2}; F_k = U f(e) U^+ per spin; the spin factor (2 without spin polarisation)
enters populations and DOS only. No function here knows which argument is a reference: `five(ref, pred)` is used
with a DFT reference for labels (A1) and with two predictions for truth-free direct differences (A2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from ..physics.spectral import assemble_bloch_matrix, build_response_kernel_G, fermi_dirac, fermi_dirac_derivative, solve_fermi_level

SPIN = 2.0


@dataclass
class Basis:
    """Shared per-structure data. atom[i], shell[i] = atom index and angular momentum of orbital i."""
    X: np.ndarray      # (nk, n, n) S^{-1/2}
    Xi: np.ndarray     # (nk, n, n) S^{+1/2}
    w: np.ndarray
    ne: float
    atom: np.ndarray
    shell: np.ndarray
    cond: float = float("nan")


@dataclass
class State:
    A: np.ndarray
    e: np.ndarray      # relative to its own mu
    U: np.ndarray
    mu: float
    tau: float

    @property
    def F(self) -> np.ndarray:
        return (self.U * fermi_dirac(self.e, self.tau)[:, None, :]) @ self.U.conj().transpose(0, 2, 1)


def herm(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + np.swapaxes(M.conj(), -1, -2))


def bloch(M_R: Mapping[tuple[int, int, int], Any], kpts: np.ndarray, n: int) -> np.ndarray:
    return herm(np.stack([assemble_bloch_matrix(M_R, k, n) for k in kpts]))


def make_basis(S_k: np.ndarray, w: np.ndarray, ne: float, atom: Sequence[int], shell: Sequence[int], tol: float = 1e-10) -> Basis:
    s, V = np.linalg.eigh(herm(np.asarray(S_k, complex)))
    if s.min() <= tol:
        raise ValueError(f"overlap not positive definite: {s.min():.3e}")
    Vh = V.conj().transpose(0, 2, 1)
    w = np.asarray(w, float)
    return Basis((V * s[:, None, :] ** -0.5) @ Vh, (V * s[:, None, :] ** 0.5) @ Vh, w / w.sum(), float(ne),
                 np.asarray(atom, int), np.asarray(shell, int), float((s[:, -1] / s[:, 0]).max()))


def solve(A: np.ndarray, b: Basis, tau: float) -> State:
    A = herm(A)
    e, U = np.linalg.eigh(A)
    mu = solve_fermi_level(e, b.w, b.ne, smearing_eV=tau)
    return State(A, e - mu, U, float(mu), tau)


def state(H_k: np.ndarray, b: Basis, tau: float) -> State:
    return solve(b.X @ H_k @ b.X, b, tau)


def populations(s: State, b: Basis) -> np.ndarray:
    """Mulliken orbital populations, Re diag(D S) with D = X F X and S = Xi^2; sums to the electron count."""
    return SPIN * np.einsum("k,kij,kji->i", b.w, b.X @ s.F, b.Xi, optimize=True).real


def dos(e: np.ndarray, w: np.ndarray, grid: np.ndarray, sigma: float) -> np.ndarray:
    m = (e > grid[0] - 8 * sigma) & (e < grid[-1] + 8 * sigma)
    x, ww = e[m], np.broadcast_to(w[:, None], e.shape)[m]
    out = np.zeros(grid.size)
    for i in range(0, x.size, 4000):
        out += np.exp(-0.5 * ((grid[:, None] - x[None, i:i + 4000]) / sigma) ** 2) @ ww[i:i + 4000]
    return SPIN * out / (sigma * np.sqrt(2 * np.pi))


def _wq(v: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(v); c = np.cumsum(w[o])
    return float(v[o][min(np.searchsorted(c, q * c[-1]), v.size - 1)])


def five(ref: State, pred: State, b: Basis, *, window: float = 0.25, dos_half: float = 0.5, dos_step: float = 0.002,
         sigma: float = 0.05, union_window: bool = False) -> dict[str, Any]:
    """All five distances. Energies in meV, E_occ and E_sub dimensionless, E_pop in electrons, E_DOS in states/atom."""
    w, n, nat = b.w, ref.e.shape[1], int(b.atom.max()) + 1
    ww = np.broadcast_to(w[:, None], ref.e.shape)
    ir, ip = np.abs(ref.e) <= window, np.abs(pred.e) <= window
    r: dict[str, Any] = dict(n_window_ref=int(ir.sum()), n_window_pred=int(ip.sum()), mu_shift_meV=1e3 * (pred.mu - ref.mu))
    m = (ir | ip) if union_window else ir
    d = np.abs(pred.e - ref.e)
    ok = bool(m.any())
    r["E_W"] = 1e3 * float((ww[m] * d[m]).sum() / ww[m].sum()) if ok else float("nan")
    r["E_W_p95"] = 1e3 * _wq(d[m], ww[m], .95) if ok else float("nan")
    r["window_count_diff"] = float((ww * (ip.astype(int) - ir)).sum())
    r["valid_energy"], r["reason_energy"] = ok, "" if ok else "empty_window"
    M = np.abs(ref.U.conj().transpose(0, 2, 1) @ pred.U) ** 2
    fr, fp = fermi_dirac(ref.e, ref.tau), fermi_dirac(pred.e, pred.tau)
    sq = float(np.einsum("k,kij,kij->", w, M, (fr[:, :, None] - fp[:, None, :]) ** 2, optimize=True))
    r["E_occ"] = float(np.sqrt(max(sq, 0) / n))
    r["E_occ_per_electron"] = float(np.sqrt(max(sq, 0) / b.ne))
    r["E_occ_relative"] = float(np.sqrt(max(sq, 0) / float((ww * fr ** 2).sum())))
    r["valid_occ"], r["reason_occ"] = True, ""
    kr, kp = ir.sum(1), ip.sum(1)
    cross = np.einsum("kij,ki,kj->k", M, ir.astype(float), ip.astype(float), optimize=True)
    den = float((w * (kr + kp)).sum())
    r["E_sub"] = float(max((w * (kr + kp - 2 * cross)).sum(), 0) / den) if den > 0 else float("nan")
    r["rank_diff"] = float((w * np.abs(kr - kp)).sum())
    ang = [np.linalg.svd(ref.U[k][:, ir[k]].conj().T @ pred.U[k][:, ip[k]], compute_uv=False)[-1] for k in range(w.size) if kr[k] == kp[k] > 0]
    r["max_principal_angle_deg"] = float(np.degrees(np.arccos(np.clip(min(ang), 0, 1)))) if ang else float("nan")
    g = lambda e: 1 / (1 + np.exp(np.clip((np.abs(e) - window) / 0.025, -60, 60)))
    gr, gp = g(ref.e), g(pred.e)
    gd = float((ww * (gr ** 2 + gp ** 2)).sum())
    r["E_sub_smooth"] = float(np.einsum("k,kij,kij->", w, M, (gr[:, :, None] - gp[:, None, :]) ** 2, optimize=True) / gd) if gd > 1e-12 else float("nan")
    r["valid_sub"], r["reason_sub"] = den > 0, "" if den > 0 else "both_windows_empty"
    qr, qp = populations(ref, b), populations(pred, b)
    r["pop_sum_err"] = float(max(abs(qr.sum() - b.ne), abs(qp.sum() - b.ne)))
    at = np.bincount(b.atom, qp - qr, nat)
    r["E_pop"] = float(np.abs(at).mean())
    key = b.atom * 8 + b.shell
    sh = np.bincount(key, qp - qr, nat * 8)
    for l, name in enumerate("spdf"):
        has = np.isin(np.arange(nat) * 8 + l, key)
        if has.any():
            r[f"E_pop_{name}"] = float(np.abs(sh[np.arange(nat) * 8 + l][has]).mean())
    r["E_pop_shell"] = float(np.abs(sh[np.unique(key)]).mean())
    r["valid_pop"], r["reason_pop"] = r["pop_sum_err"] < 1e-6 * max(b.ne, 1), "" if r["pop_sum_err"] < 1e-6 * max(b.ne, 1) else "population_sum"
    grid = np.arange(-dos_half, dos_half + dos_step / 2, dos_step)
    dr, dp = dos(ref.e, w, grid, sigma), dos(pred.e, w, grid, sigma)
    r["E_DOS"] = float(np.trapezoid(np.abs(dp - dr), grid) / nat)
    r["DOS_ref_int"] = float(np.trapezoid(dr, grid) / nat)
    r["valid_dos"], r["reason_dos"] = True, ""
    return r


def residual(ref: State, pred: State, b: Basis) -> tuple[np.ndarray, float]:
    """Orthogonalised residual with the best global H -> H + cS shift removed (labels only)."""
    d = pred.A - ref.A
    n = d.shape[-1]
    c = float((b.w * np.trace(d, axis1=1, axis2=2).real).sum() / n)
    return d - c * np.eye(n), c


def clusters(e: np.ndarray, gap: float) -> np.ndarray:
    return np.concatenate([np.zeros((e.shape[0], 1), int), np.cumsum(np.diff(e, axis=1) > gap, axis=1)], axis=1)


def components(ref: State, D: np.ndarray, b: Basis, *, window: float = 0.25, gap: float = 0.005) -> dict[str, float]:
    """RMS-per-orbital pieces of the residual in the anchor eigenbasis, meV. Squares of PP+PQ+QQ add to the total."""
    B = ref.U.conj().transpose(0, 2, 1) @ D @ ref.U
    a2, n = np.abs(B) ** 2, B.shape[-1]
    p = np.abs(ref.e) <= window
    pp = p[:, :, None] & p[:, None, :]
    pq = p[:, :, None] ^ p[:, None, :]
    c = clusters(ref.e, gap)
    same = c[:, :, None] == c[:, None, :]
    s = lambda mask: 1e3 * float(np.sqrt(np.einsum("k,kij->", b.w, a2 * mask) / n))
    return dict(R_all=s(np.ones_like(pp)), R_PP=s(pp), R_PQ=s(pq), R_QQ=s(~(pp | pq)), R_intra=s(same), R_inter=s(~same), R_PP_intra=s(pp & same), R_PP_inter=s(pp & ~same))


def response(anchor: State, D: np.ndarray, b: Basis, *, with_dmu: bool = True, denom_tol: float = 1e-12) -> dict[str, Any]:
    """First-order change of F for a residual D, one chemical-potential shift shared by all k."""
    w, n = b.w, D.shape[-1]
    B = anchor.U.conj().transpose(0, 2, 1) @ D @ anchor.U
    fp = fermi_dirac_derivative(anchor.e, anchor.tau)
    diag = np.einsum("kii->ki", B).real
    den = float((w[:, None] * fp).sum())
    ok = abs(den) > denom_tol
    dmu = float((w[:, None] * fp * diag).sum() / den) if (ok and with_dmu) else 0.0
    G = np.stack([build_response_kernel_G(x, anchor.tau) for x in anchor.e])
    dF = G * (B - dmu * np.eye(n))
    sq = float(np.einsum("k,kij->", w, np.abs(dF) ** 2))
    bad = with_dmu and not ok
    return dict(value=float("nan") if bad else float(np.sqrt(sq / n)), dmu=dmu, denominator=den, valid=not bad, dF=dF)
