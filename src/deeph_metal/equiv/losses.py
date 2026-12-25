"""Training losses on flat Hamiltonian blocks. Reciprocal-space terms stream 2m k points per structure from a disk cache.

Reference eigenbasis: H*_k V_k = S_k V_k diag(eps*), V^+ S V = 1, B_k = V_k^+ (H_k - H*_k) V_k, e = eps* - mu*.
G_k = f[e_m, e_n] (divided difference, continuous through degeneracy). First-order occupation response with one chemical-
potential shift shared by all k:  L = (1/N) sum_k w_k || G_k o (B_k - dmu) ||^2,  dmu = sum w f' B_nn / D*,  D* = sum w f'.
Expanding the square gives S2 - 2 dmu C + M2* dmu^2 with S2, C and dmu linear averages over k. Two independent k batches make
each product unbiased; reusing one batch for both factors does not.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

ARMS = ("L0", "L1", "L2", "L3", "L3gg", "L4resp", "L4occ")  # L3: ||G||_F sampling; L3gg: same estimator, ||G o G||_F sampling


def fermi(e, tau): return torch.sigmoid(-e / tau)
def dfermi(e, tau): f = fermi(e, tau); return -f * (1 - f) / tau


def divided(e, tau):
    """f[e_m, e_n] = -sinh(x) / (x (cosh x + cosh y)) / (2 tau), x = (e_m-e_n)/2tau, y = (e_m+e_n)/2tau, without overflow."""
    a, b = e[..., :, None], e[..., None, :]; x = ((a - b) / (2 * tau)).abs(); y = (a + b) / (2 * tau); m = torch.maximum(x, y.abs())
    shc = torch.where(x < 1e-3, 1 + x ** 2 / 6, -torch.expm1(-2 * x) / (2 * x.clamp(min=1e-3))); num = shc * torch.exp(torch.where(x < 1e-3, -m, x - m))
    return -num / (0.5 * (torch.exp(x - m) + torch.exp(-x - m) + torch.exp(y - m) + torch.exp(-y - m))) / (2 * tau)


def solve_mu(e, w, ne, tau, it=80):
    lo, hi = e.min() - 40 * tau, e.max() + 40 * tau
    for _ in range(it): mu = (lo + hi) / 2; n = 2 * (w[:, None] * fermi(e - mu, tau)).sum(); lo, hi = torch.where(n < ne, mu, lo), torch.where(n < ne, hi, mu)
    return (lo + hi) / 2


def half_mesh(cell, length: float = 35.0):
    """Gamma-centred odd mesh with n_i |a_i| >= length (Angstrom), reduced by k -> -k. Returns fractional k and weights."""
    n = [max(1, math.ceil(length * x)) for x in np.linalg.norm(np.linalg.inv(torch.as_tensor(cell, dtype=torch.float64).cpu().numpy()).T, axis=1)]; n = [x + (x % 2 == 0) for x in n]
    g = np.stack(np.meshgrid(*[np.arange(-(x // 2), x // 2 + 1) for x in n], indexing="ij"), -1).reshape(-1, 3); s = (g[:, 0] > 0) | ((g[:, 0] == 0) & ((g[:, 1] > 0) | ((g[:, 1] == 0) & (g[:, 2] >= 0))))
    g = g[s]; w = np.where((g == 0).all(1), 1.0, 2.0); return g / np.array(n), w / w.sum()


class Bloch:
    """Flat blocks -> H_k for fractional k, via the lattice vectors of one structure. Works in the dtype of the blocks."""
    def __init__(self, R, eflat, row, col, norb):
        self.R, r = torch.unique(R, dim=0, return_inverse=True); self.r, self.idx, self.n = r[eflat], row * norb + col, norb

    def to(self, dev):
        b = object.__new__(Bloch); b.n = self.n; b.R, b.r, b.idx = (x.to(dev, non_blocking=True) for x in (self.R, self.r, self.idx)); return b

    def __call__(self, flat, k):
        ph = 2 * math.pi * (torch.as_tensor(k, dtype=torch.float64, device=flat.device) @ self.R.T); c, s = torch.cos(ph).to(flat)[:, self.r], torch.sin(ph).to(flat)[:, self.r]; z = flat.new_zeros(len(ph), self.n ** 2)
        M = torch.complex(z.index_add(1, self.idx, c * flat), z.index_add(1, self.idx, s * flat)).reshape(-1, self.n, self.n); return (M + M.mH) / 2


def statistics(e, w, tau, uniform=0.1):
    """D*, M2* and sampling densities over k (e relative to mu*).

    p uses ||G_k||_F, the scale of the loss value; p_gg uses ||G_k o G_k||_F, the scale of its gradient 2 G^2 o B for a residual
    without preferred matrix elements. Both mix in 10 % uniform weight, so w/p <= 10. p_naive ~ sum_n |f'| has no such bound.
    """
    f1 = dfermi(e, tau); G = [divided(x, tau) for x in e]; mix = lambda a: (1 - uniform) * w * a / (w * a).sum() + uniform * w; b = w * f1.abs().sum(1)
    return dict(D=float((w[:, None] * f1).sum()), M2=float((w[:, None] * f1 ** 2).sum()), p=mix(torch.stack([x.norm() for x in G])), p_gg=mix(torch.stack([(x ** 2).norm() for x in G])), p_naive=b / b.sum())


def build_cache(g, out, tau=0.05, length=35.0, dev="cpu", chunk=4):
    """One FP64 pass over the dense half mesh. Writes V.npy (complex64), e.npy (float32) and meta.npz; training maps V read-only."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); kp, w = half_mesh(g["cell"], length); N = g["norb"]; bl = Bloch(*(g[k].to(dev) for k in ("R", "eflat", "row", "col")), N); S, H = g["S"].to(dev), g["H"].to(dev)
    V = np.lib.format.open_memmap(out / "V.tmp.npy", mode="w+", dtype=np.complex64, shape=(len(kp), N, N)); E = []; cond = 0.0
    for a in range(0, len(kp), chunk):
        Sk, Hk = bl(S, kp[a:a + chunk]), bl(H, kp[a:a + chunk]); L = torch.linalg.cholesky(Sk); A = torch.linalg.solve_triangular(L, Hk, upper=False); A = torch.linalg.solve_triangular(L, A.mH, upper=False)
        e, U = torch.linalg.eigh((A + A.mH) / 2); V[a:a + chunk] = torch.linalg.solve_triangular(L.mH, U, upper=True).cpu().numpy(); E.append(e.cpu()); cond = cond or float(torch.linalg.cond(Sk[0]))  # Gamma only, for the record: a FP64 SVD per k point would dominate the run time on a GPU
    e = torch.cat(E); wt = torch.as_tensor(w); mu = float(solve_mu(e, wt, g["nelect"], tau)); st = statistics(e - mu, wt, tau); V.flush(); (out / "V.tmp.npy").rename(out / "V.npy"); np.save(out / "e.npy", (e - mu).numpy().astype(np.float32))
    np.savez(out / "meta.npz", k=kp, w=w, mu=mu, tau=tau, ne=g["nelect"], D=st["D"], M2=st["M2"], p=st["p"].numpy(), p_gg=st["p_gg"].numpy(), p_naive=st["p_naive"].numpy(), cond=cond); return dict(nk=len(kp), norb=N, mu=mu, cond=cond)


class KCache:
    """Read-only handle. The eigenvectors stay on disk until k points are drawn, or are read into host memory (ram)."""
    def __init__(self, d, ram=False):
        d = Path(d); m = dict(np.load(d / "meta.npz")); self.V = np.load(d / "V.npy", mmap_mode=None if ram else "r"); self.e = torch.from_numpy(np.load(d / "e.npy")); self.k = m["k"]; self.nk, self.N = self.e.shape
        self.w, self.p, self.p_gg, self.p_naive = (torch.as_tensor(m[x], dtype=torch.float64) for x in ("w", "p", "p_gg", "p_naive")); self.mu, self.tau, self.ne, self.D, self.M2 = (float(m[x]) for x in ("mu", "tau", "ne", "D", "M2"))

    def draw(self, density, n, rng): return torch.multinomial(density, n, replacement=True, generator=rng)

    def load(self, idx, dev, dtype=torch.float32):
        u, inv = np.unique(np.asarray(idx), return_inverse=True); C = torch.complex64 if dtype == torch.float32 else torch.complex128
        return torch.from_numpy(np.ascontiguousarray(self.V[u])).to(dev, C)[torch.as_tensor(inv, device=dev)], self.e[torch.as_tensor(np.asarray(idx))].to(dev, dtype)


def residual(bl, dH, V, k): return V.mH @ bl(dH, k) @ V


def kstats(B, e, tau):
    """Per-k linear statistics: ||G o B||_F^2, sum f' B_nn, sum f'^2 B_nn."""
    G = divided(e, tau); f1 = dfermi(e, tau); d = torch.diagonal(B, dim1=-2, dim2=-1).real; return (G ** 2 * (B.real ** 2 + B.imag ** 2)).sum((-2, -1)), (f1 * d).sum(-1), (f1 ** 2 * d).sum(-1)


def response_full(st, w, D, M2, N):
    a, b, c = st; dmu = (w * b).sum() / D; return ((w * a).sum() - 2 * dmu * (w * c).sum() + M2 * dmu ** 2) / N


def response_debiased(st, ratio, D, M2, N):
    """st and ratio = w_k / p_k hold 2m draws; the first m and the last m are the independent batches."""
    m = len(ratio) // 2; a, b, c = ((ratio * x).reshape(2, m).mean(1) for x in st); u = b / D; return ((a[0] + a[1]) / 2 - (u[0] * c[1] + u[1] * c[0]) + M2 * u[0] * u[1]) / N


def response_biased(st, ratio, D, M2, N):
    """Plug-in estimate that uses one batch for every factor: its expectation carries the covariance of dmu with C and the variance of dmu."""
    a, b, c = ((ratio * x).mean() for x in st); u = b / D; return (a - 2 * u * c + M2 * u ** 2) / N


def blocks_loss(B, e, wr, p_cut=3.0, weights=(1.0, 1.0, 0.1)):
    """NextHAM-style split into low (P: e* <= 3 eV) and high (Q) blocks after removing the mean shift."""
    N = B.shape[-1]; c = (wr[:, None] * torch.diagonal(B, dim1=-2, dim2=-1).real).sum() / N / wr.sum(); X = B - c * torch.eye(N, dtype=B.dtype, device=B.device); a2 = X.real ** 2 + X.imag ** 2; p = e <= p_cut; P, Q = p.to(a2), (~p).to(a2)
    s = lambda u, v: torch.einsum("k,kij,ki,kj->", wr, a2, u, v) / torch.einsum("k,ki,kj->", wr, u, v).clamp(min=1e-9); return weights[0] * s(P, P) + weights[1] * (s(P, Q) + s(Q, P)) / 2 + weights[2] * s(Q, Q)


def occupation_full(B, e, w, mu_ne_tau, N):
    """||F_pred - F_ref||^2 on the full mesh with the exact divided-difference gradient (finite at degeneracy)."""
    ne, tau = mu_ne_tau; A = B.detach() + torch.diag_embed(e).to(B.dtype); x, U = torch.linalg.eigh((A + A.mH) / 2); mu = solve_mu(x.double(), w.double(), ne, tau).to(x); x = x - mu; M = (U.mH * fermi(e, tau)[:, None, :]) @ U; M = torch.diag_embed(fermi(x, tau)).to(U.dtype) - M
    val = torch.einsum("k,kij->", w, M.real ** 2 + M.imag ** 2) / N; f1 = dfermi(x, tau); W = w[:, None]; c = (W * f1 * torch.diagonal(M, dim1=1, dim2=2).real).sum() / (W * f1).sum(); X = W[..., None] * divided(x, tau) * M - torch.diag_embed(c * W * f1).to(U.dtype)
    s = ((2 / N * U @ X @ U.mH).conj() * B).real.sum(); return val + s - s.detach()


def loss_h(P, H, eptr_flat):
    """Per-structure MAE + RMSE over stored matrix elements (eV)."""
    d = (P - H.to(P)); out = 0
    for a, z in zip(eptr_flat[:-1], eptr_flat[1:]): x = d[a:z]; out = out + x.abs().mean() + (x ** 2).mean().sqrt()
    return out / (len(eptr_flat) - 1)


def aux_loss(arm, cache, bl, dH, m, rng, full=None):
    """Reciprocal-space loss of one structure; dH = flat (prediction - reference). full = preloaded (V, e) of all k for L4."""
    if arm == "L0": return dH.new_zeros(())
    if arm in ("L4resp", "L4occ"):
        V, e = full; w = cache.w.to(dH); B = residual(bl, dH, V, cache.k)
        return response_full(kstats(B, e, cache.tau), w, cache.D, cache.M2, cache.N) if arm == "L4resp" else occupation_full(B, e, w, (cache.ne, cache.tau), cache.N)
    q = dict(L1=cache.w, L2=cache.p_naive, L3=cache.p, L3gg=cache.p_gg)[arm]; idx = cache.draw(q, 2 * m, rng); V, e = cache.load(idx, dH.device, dH.dtype); B = residual(bl, dH, V, cache.k[idx]); r = (cache.w / q)[idx].to(dH)
    if arm == "L1": return blocks_loss(B, e, r)
    return (response_biased if arm == "L2" else response_debiased)(kstats(B, e, cache.tau), r, cache.D, cache.M2, cache.N)
