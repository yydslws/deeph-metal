"""FP64 GPU (JAX) backend for pair_response: same definitions and field names, batched over k.

Only predicted Hamiltonians, the overlap, k weights and the electron count enter. Every timed stage is run
`repeat` times and the last pass is reported, so XLA compilation is excluded.
"""
from __future__ import annotations

import time
from functools import partial
from typing import Any, Mapping, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from .spectral import fermi_dirac, fermi_dirac_derivative, solve_fermi_level  # noqa: E402


def _dense(blocks: Mapping[tuple[int, int, int], Any]) -> tuple[np.ndarray, np.ndarray]:
    R = sorted(blocks)
    M = np.stack([b.toarray() if hasattr(b, "toarray") else np.asarray(b) for b in (blocks[r] for r in R)])
    return np.asarray(R, dtype=np.float64), (M.real if not np.any(M.imag) else M)


@jax.jit
def _bloch_add(acc, phase, M):
    return acc + jnp.einsum("kr,rij->kij", phase, M)


def _bloch(blocks, kpts, r_chunk=16):
    R, M = _dense(blocks)
    n = M.shape[1]
    pad = (-len(R)) % r_chunk      # zero blocks keep one compiled shape per matrix size
    ph = np.exp(2j * np.pi * (kpts @ R.T))
    if pad:
        M = np.concatenate([M, np.zeros((pad, n, n), M.dtype)])
        ph = np.concatenate([ph, np.zeros((len(kpts), pad))], axis=1)
    acc = jnp.zeros((len(kpts), n, n), dtype=jnp.complex128)
    for i in range(0, len(M), r_chunk):
        acc = _bloch_add(acc, jnp.asarray(ph[:, i:i + r_chunk]), jnp.asarray(M[i:i + r_chunk]))
    return acc


@jax.jit
def _herm(A):
    return 0.5 * (A + jnp.conj(jnp.swapaxes(A, -1, -2)))


@jax.jit
def _inv_sqrt(S):
    s, V = jnp.linalg.eigh(_herm(S))
    return s, (V / jnp.sqrt(jnp.maximum(s, 1e-300))[:, None, :]) @ jnp.conj(jnp.swapaxes(V, -1, -2))


@jax.jit
def _orth(H, X):
    return _herm(X @ H @ X)


@jax.jit
def _eigh(A):
    return jnp.linalg.eigh(A)


@jax.jit
def _eigvalsh(A):
    return jnp.linalg.eigvalsh(A)


def _f(x, tau):
    return jax.nn.sigmoid(-x / tau)


def _fp(x, tau):
    return -_f(x, tau) * _f(-x, tau) / tau


@jax.jit
def _delta(Aa, Ab, w):
    n = Aa.shape[-1]
    d = Ab - Aa
    c = jnp.sum(w * jnp.real(jnp.trace(d, axis1=1, axis2=2))) / n
    d = d - c * jnp.eye(n)
    return c, d, jnp.sqrt(jnp.sum(w * jnp.sum(jnp.abs(d) ** 2, axis=(1, 2))) / n)


@partial(jax.jit, static_argnames=("ablations",))
def _anchor(e, U, dA, w, tau, tol, ablations):
    B = jnp.conj(jnp.swapaxes(U, -1, -2)) @ dA @ U
    b = jnp.real(jnp.diagonal(B, axis1=1, axis2=2))
    fp = _fp(e, tau)
    den = jnp.sum(w[:, None] * fp)
    ok = jnp.abs(den) > tol
    dmu = jnp.sum(w[:, None] * fp * b) / jnp.where(ok, den, 1.0)
    de = e[:, :, None] - e[:, None, :]
    near = jnp.abs(de) <= jnp.maximum(1e-7 * tau, 1e-10)
    f = _f(e, tau)
    G = jnp.where(near, _fp(0.5 * (e[:, :, None] + e[:, None, :]), tau), (f[:, :, None] - f[:, None, :]) / jnp.where(near, 1.0, de))
    base = jnp.sum(G**2 * jnp.abs(B) ** 2, axis=(1, 2))
    g2 = jnp.diagonal(G, axis1=1, axis2=2) ** 2
    sq = jnp.sum(w * (base + jnp.sum(g2 * ((b - dmu) ** 2 - b**2), axis=1)))
    out = dict(sq=sq, dmu=dmu, den=den, ok=ok, dn=jnp.sum(w[:, None] * fp * (b - dmu)))
    if ablations:
        dk = jnp.sum(fp, axis=1)
        okk = jnp.abs(dk) > tol
        mk = jnp.where(okk, jnp.sum(fp * b, axis=1) / jnp.where(okk, dk, 1.0), 0.0)
        out["sq0"] = jnp.sum(w * base)
        out["sqk"] = jnp.sum(w * (base + jnp.sum(g2 * ((b - mk[:, None]) ** 2 - b**2), axis=1)))
    return out


@jax.jit
def _exact(Ua, Ub, fa, fb, w):
    M = jnp.abs(jnp.conj(jnp.swapaxes(Ua, -1, -2)) @ Ub) ** 2
    return jnp.sum(w * jnp.sum(M * (fa[:, :, None] - fb[:, None, :]) ** 2, axis=(1, 2)))


def score_models_gpu(
    H: Mapping[str, Mapping[tuple[int, int, int], Any]], S, kpoints, k_weights, n_electrons: float,
    pairs: Sequence[Sequence[str]], *, taus_eV: Sequence[float] = (0.05,), window_eV: float = 0.25,
    spinful: bool = False, denom_tol: float = 1e-12, repeat: int = 2,
) -> list[dict[str, Any]]:
    """Score every (a, b) in `pairs` at every temperature; spectra are shared between pairs."""
    w = np.asarray(k_weights, dtype=np.float64)
    w = w / w.sum()
    kpts, wj, t = np.asarray(kpoints), jnp.asarray(w), {}

    def timed(name, fn):
        for _ in range(max(1, repeat)):
            t0 = time.perf_counter()
            out = jax.block_until_ready(fn())
            t[name] = 1e3 * (time.perf_counter() - t0)
        return out

    Sk = timed("overlap_fourier_ms", lambda: _bloch(S, kpts))
    s, X = timed("overlap_eig_ms", lambda: _inv_sqrt(Sk))
    s = np.asarray(s)
    n = s.shape[1]
    if not s.min() > 1e-10:
        return [dict(model_a=a, model_b=b, tau_eV=float(x), score_valid=False, reason="overlap_not_positive_definite") for a, b in pairs for x in taus_eV]
    cond = float(np.max(s[:, -1] / s[:, 0]))
    A, e, U = {}, {}, {}
    for m in H:
        A[m] = timed(f"fourier_{m}_ms", lambda m=m: _orth(_bloch(H[m], kpts), X))
        timed(f"eigvals_{m}_ms", lambda m=m: _eigvalsh(A[m]))
        ev, U[m] = timed(f"eig_{m}_ms", lambda m=m: _eigh(A[m]))
        e[m] = np.asarray(ev)
        if not np.isfinite(e[m]).all():
            raise ValueError(f"non-finite eigenvalues for {m}")
    rows = []
    rt = lambda x: float(np.sqrt(max(float(x), 0.0) / n)) if np.isfinite(x) else float("nan")  # noqa: E731
    for a, b in pairs:
        if a not in H or b not in H:
            rows.append(dict(model_a=a, model_b=b, tau_eV=float(taus_eV[0]), score_valid=False, reason="missing_prediction"))
            continue
        c, d, D = timed("matrix_ms", lambda: _delta(A[a], A[b], wj))
        for tau in taus_eV:
            mu = {m: solve_fermi_level(e[m], w, n_electrons, smearing_eV=tau, spinful=spinful) for m in (a, b)}
            ea, eb = e[a] - mu[a], e[b] - mu[b]
            ja, jb = jnp.asarray(ea), jnp.asarray(eb)
            # timed without ablations; ablation numbers come from a separate untimed call
            timed("resp_a_ms", lambda: _anchor(ja, U[a], d, wj, tau, denom_tol, False))
            timed("resp_b_ms", lambda: _anchor(jb, U[b], -d, wj, tau, denom_tol, False))
            ra = {k: np.asarray(v) for k, v in _anchor(ja, U[a], d, wj, tau, denom_tol, True).items()}
            rb = {k: np.asarray(v) for k, v in _anchor(jb, U[b], -d, wj, tau, denom_tol, True).items()}
            ex = timed("exact_ms", lambda: _exact(U[a], U[b], _f(ja, tau), _f(jb, tau), wj))
            t0 = time.perf_counter()
            wa, wb = np.abs(ea) <= window_eV, np.abs(eb) <= window_eV
            un, ww = wa | wb, np.broadcast_to(w[:, None], ea.shape)
            ws = float(ww[un].sum())
            band = 1e3 * float(np.sum(ww[un] * np.abs(ea - eb)[un]) / ws) if ws > 0 else float("nan")
            t["band_ms"] = 1e3 * (time.perf_counter() - t0)
            ok = bool(ra["ok"]) and bool(rb["ok"])
            why = [x for x, y in (("response_denominator_too_small", not ok), ("empty_predicted_window_a", not wa.any()), ("empty_predicted_window_b", not wb.any())) if y]
            nan = float("nan")
            row = dict(
                model_a=a, model_b=b, tau_eV=float(tau), n_orb=n, cond_S_max=cond, score_valid=not why, reason=";".join(why),
                U_resp=rt(0.5 * (ra["sq"] + rb["sq"])) if ok else nan, U_resp_a=rt(ra["sq"]) if ra["ok"] else nan, U_resp_b=rt(rb["sq"]) if rb["ok"] else nan,
                U_nodmu=rt(0.5 * (ra["sq0"] + rb["sq0"])), U_kmu=rt(0.5 * (ra["sqk"] + rb["sqk"])), U_exact=rt(np.asarray(ex)),
                D_orth_meV=1e3 * float(D), D_band_meV=band, n_window_a=float(ww[wa].sum()), n_window_b=float(ww[wb].sum()),
                dos_ef_pred=float(-ra["den"] * (1.0 if spinful else 2.0)), gauge_shift_eV=float(c),
                # same definition as spectral.compute_dos_error (50 meV Gaussian at the predicted Fermi level)
                dos_gauss50_a=float((1.0 if spinful else 2.0) / (np.sqrt(2 * np.pi) * 0.05) * np.sum(ww * np.exp(-0.5 * (ea / 0.05) ** 2))),
                dmu_a_meV=1e3 * float(ra["dmu"]) if ra["ok"] else nan, dmu_b_meV=1e3 * float(rb["dmu"]) if rb["ok"] else nan,
                dmu_exact_meV=1e3 * float(mu[b] - mu[a] - float(c)),
                particle_residual_a=float(ra["dn"]) if ra["ok"] else nan, particle_residual_b=float(rb["dn"]) if rb["ok"] else nan)
            tt = {k: v for k, v in t.items() if not k.startswith(("eig_", "eigvals_", "fourier_"))}
            for g in ("eig", "eigvals", "fourier"):
                tt[f"{g}_a_ms"], tt[f"{g}_b_ms"] = t[f"{g}_{a}_ms"], t[f"{g}_{b}_ms"]
            row.update({f"t_{k}": v for k, v in tt.items()})
            rows.append(row)
    return rows


__all__ = ["score_models_gpu", "fermi_dirac", "fermi_dirac_derivative"]
