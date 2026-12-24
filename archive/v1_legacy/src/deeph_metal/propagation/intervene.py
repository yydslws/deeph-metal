"""Block interventions on the true residual H_pred - H_ref in the fixed reference eigenbasis (T56-T58).

A_k = C_k^+ (H_pred - H_ref - c S) C_k with C^+ S C = 1 and one c for the whole mesh. P = reference states within
`window` of mu_ref, Q = the rest; the mask never moves with a repair. Every intervention re-diagonalises
diag(e_ref) + A_keep on all k and solves one shared mu at the fixed electron count. No first-order formula is used here.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Any

import numpy as np

from ..physics.spectral import fermi_dirac, solve_fermi_level
from .metrics import SPIN, Basis, State, _wq, five, herm, residual

BLOCKS = ("PP", "PQ", "QQ")
COMBOS = [tuple(b for b, on in zip(BLOCKS, f"{i:03b}") if on == "1") for i in range(8)]   # kept blocks; [0] = all repaired, [7] = untouched


def near_mask(e: np.ndarray, window: float, tol: float = 1e-6) -> np.ndarray:
    """|e| <= window; a numerically exact multiplet touching the window is taken whole. e is ascending per k."""
    p = np.abs(e) <= window
    c = np.concatenate([np.zeros((e.shape[0], 1), int), np.cumsum(np.diff(e, axis=1) > tol, axis=1)], axis=1)
    n = e.shape[1]; key = c + n * np.arange(e.shape[0])[:, None]
    return (np.bincount(key.ravel(), p.ravel(), n * e.shape[0]) > 0)[key]


@dataclass
class Frame:
    ref: State
    b: Basis
    A: np.ndarray            # gauge-free residual, reference eigenbasis
    p: np.ndarray            # (nk, n) near mask
    c: float                 # removed shift, eV
    herm_err: float

    def mask(self, name: str) -> np.ndarray:
        p, q = self.p, ~self.p
        return {"PP": p[:, :, None] & p[:, None], "PQ": p[:, :, None] ^ p[:, None], "QQ": q[:, :, None] & q[:, None]}[name]

    def keep(self, names) -> np.ndarray:
        return self.A * sum((self.mask(n) for n in names), np.zeros(self.A.shape, bool))

    def norm2(self, X: np.ndarray) -> float:
        return float(np.einsum("k,kij->", self.b.w, X.real ** 2 + X.imag ** 2))


def frame(ref: State, pred: State, b: Basis, window: float, gauge: str = "trace") -> Frame:
    """gauge "trace": the mesh-wide mean shift (frozen main definition). "mu": c = mu_pred - mu_ref, so the untouched
    residual moves no chemical potential. Removing PQ is identical in both; removing PP or QQ alone is not."""
    D, c = residual(ref, pred, b)
    if gauge == "mu": s = pred.mu - ref.mu - c; D, c = D - s * np.eye(D.shape[-1]), c + s
    A = ref.U.conj().transpose(0, 2, 1) @ D @ ref.U
    err = float(np.abs(A - np.swapaxes(A.conj(), 1, 2)).max() / max(np.abs(A).max(), 1e-300))
    return Frame(ref, b, herm(A), near_mask(ref.e, window), c, err)


def _spectrum(f: Frame, X: np.ndarray):
    e0 = f.ref.e; n = e0.shape[1]
    M = X.astype(complex); M[:, np.arange(n), np.arange(n)] += e0
    e, U = np.linalg.eigh(M)
    mu = solve_fermi_level(e, f.b.w, f.b.ne, smearing_eV=f.ref.tau)
    return e - mu, U, float(mu)


def electron_error(f: Frame, e: np.ndarray) -> float:
    return abs(SPIN * float((f.b.w[:, None] * fermi_dirac(e, f.ref.tau)).sum()) - f.b.ne)


def full(f: Frame, X: np.ndarray, *, window: float = .25, sigma: float = .05) -> dict[str, Any]:
    """All five properties of diag(e_ref) + X against the reference."""
    e, U, mu = _spectrum(f, X)
    r = five(f.ref, State(None, e, f.ref.U @ U, mu, f.ref.tau), f.b, window=window, sigma=sigma)
    r["mu"], r["mu_shift_meV"], r["ne_err"] = mu, 1e3 * mu, electron_error(f, e)
    return r


def fast(f: Frame, X: np.ndarray, *, window: float = .25) -> dict[str, float]:
    """E_occ and E_W only; identical formulas to metrics.five."""
    e, U, mu = _spectrum(f, X)
    M = U.real ** 2 + U.imag ** 2; fr, fp = fermi_dirac(f.ref.e, f.ref.tau), fermi_dirac(e, f.ref.tau)
    sq = float(np.einsum("k,kij,kij->", f.b.w, M, (fr[:, :, None] - fp[:, None]) ** 2, optimize=True))
    m = np.abs(f.ref.e) <= window; ww = np.broadcast_to(f.b.w[:, None], e.shape)
    return dict(E_occ=float(np.sqrt(max(sq, 0) / e.shape[1])), E_W=1e3 * float((ww[m] * np.abs(e - f.ref.e)[m]).sum() / ww[m].sum()) if m.any() else float("nan"), mu_shift_meV=1e3 * mu)


def random_repair(f: Frame, budget2: float, rng: np.random.Generator) -> np.ndarray:
    """Remove whole Hermitian element groups (i<=j with its conjugate) of the true residual, in random order, until the
    removed weighted squared norm equals budget2; the last group is removed partially. Returns the kept residual."""
    n = f.A.shape[1]; iu, ju = np.triu_indices(n); v = f.A[:, iu, ju]
    g = (f.b.w[:, None] * (v.real ** 2 + v.imag ** 2) * np.where(iu == ju, 1., 2.)).ravel()
    o = rng.permutation(np.flatnonzero(g > 0)); c = np.cumsum(g[o]); m = int(np.searchsorted(c, budget2 * (1 - 1e-14)))
    s = np.ones(g.size)
    if m >= o.size:
        s[o] = 0
    else:
        s[o[:m]] = 0; s[o[m]] = 1 - np.sqrt(max(budget2 - (c[m - 1] if m else 0.), 0) / g[o[m]])
    v = v * s.reshape(v.shape); K = np.zeros_like(f.A); K[:, iu, ju] = v; K[:, ju, iu] = v.conj()
    return K


def random_injection(f: Frame, name: str, norm: float, rng: np.random.Generator):
    """Random Hermitian perturbation of the reference inside one block with sqrt(norm2) = norm."""
    G = herm(rng.normal(size=f.A.shape) + 1j * rng.normal(size=f.A.shape)) * f.mask(name); s = f.norm2(G)
    return None if s == 0 else G * norm / np.sqrt(s)


def shapley(E: dict[tuple, float]) -> dict[str, float]:
    """Mean marginal error reduction over the 6 removal orders. E maps kept blocks -> error."""
    out = dict.fromkeys(BLOCKS, 0.)
    for o in permutations(BLOCKS):
        k = set(BLOCKS)
        for b in o:
            before = E[tuple(x for x in BLOCKS if x in k)]; k.discard(b); out[b] += (before - E[tuple(x for x in BLOCKS if x in k)]) / 6
    return out


PQ_BINS = (0., .1, .5, 2., np.inf)


def pq_parts(f: Frame):
    """PQ split by |e_i - e_j| and by whether the pair straddles mu."""
    e = f.ref.e; d = np.abs(e[:, :, None] - e[:, None]); cross = (e[:, :, None] > 0) != (e[:, None] > 0); m = f.mask("PQ")
    for lo, hi in zip(PQ_BINS[:-1], PQ_BINS[1:]):
        for nm, side in (("cross", cross), ("same", ~cross)):
            yield f"{lo:g}-{hi:g}eV_{nm}", m & side & (d >= lo) & (d < hi)
