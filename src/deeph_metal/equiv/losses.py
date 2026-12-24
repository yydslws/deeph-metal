"""Auxiliary losses for the six training arms. The model output is the only differentiable input.

All work happens in the fixed reference generalised eigenbasis V_k = S^{-1/2} U*: V^+ H* V = diag(eps*), V^+ S V = 1.
M3 and M1 need the spectrum of the prediction. Their gradients use the divided-difference formula, which stays finite at
degeneracies, so they are not handicapped by the 1/(e_m - e_n) terms of autograd through eigh.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def fermi(e, tau): return torch.sigmoid(-e / tau)
def dfermi(e, tau): f = fermi(e, tau); return -f * (1 - f) / tau


def divided(e, tau):
    """f[e_m, e_n], continuous through degeneracy: f_m - f_n = -(e_m-e_n)/(2tau) * sinhc(d/2tau) * sech terms."""
    a, b = e[..., :, None], e[..., None, :]
    x = (a - b) / (2 * tau); y = (a + b) / (2 * tau)
    # f(a)-f(b) = -sinh(x) / (cosh(x) + cosh(y)); evaluated in log space to avoid overflow
    ax = x.abs(); m = torch.maximum(ax, y.abs())
    shc = torch.where(ax < 1e-3, 1 + ax ** 2 / 6, -torch.expm1(-2 * ax) / (2 * ax.clamp(min=1e-3)))  # e^{-ax} sinh(ax)/ax, small-ax branch below
    num = torch.where(ax < 1e-3, shc * torch.exp(-m), shc * torch.exp(ax - m))
    den = 0.5 * (torch.exp(ax - m) + torch.exp(-ax - m) + torch.exp(y - m) + torch.exp(-y - m))
    return -num / den / (2 * tau)


def solve_mu(e, w, ne, tau, it=80):
    lo, hi = e.min() - 40 * tau, e.max() + 40 * tau
    for _ in range(it):
        mu = (lo + hi) / 2; n = 2 * (w[:, None] * fermi(e - mu, tau)).sum(); lo, hi = torch.where(n < ne, mu, lo), torch.where(n < ne, hi, mu)
    return (lo + hi) / 2


class Ref:
    """Cached reference data of one structure for one (mesh, tau). Built in FP64, stored in the training precision."""

    def __init__(self, g, kpts, w, ne, tau=0.05, dev="cpu", dtype=torch.float32, p_cut=3.0, w_band=0.5):
        no, nat = g["S"].shape[1], g["natoms"]; N = no * nat; D = torch.float64; self.N, self.no, self.ne, self.tau, self.nat = N, no, float(ne), tau, nat
        R, r = torch.unique(g["R"].to(D), dim=0, return_inverse=True); i, j = g["edge_index"].cpu(); o = torch.arange(no)
        self.idx = (r[:, None, None] * N * N + (i[:, None, None] * no + o[None, :, None]) * N + j[:, None, None] * no + o[None, None, :]).reshape(-1).to(dev); self.nR = len(R)
        ph = 2 * math.pi * torch.as_tensor(kpts, dtype=D) @ R.cpu().T; self.c, self.s = torch.cos(ph).to(dev), torch.sin(ph).to(dev)
        self.w = torch.as_tensor(w, dtype=D, device=dev); self.w = self.w / self.w.sum()
        S, H = self.bloch(g["S"].to(dev)), self.bloch(g["H"].to(dev)); L = torch.linalg.cholesky(S); A = torch.linalg.solve_triangular(L, H, upper=False); A = torch.linalg.solve_triangular(L, A.mH, upper=False).mH
        e, U = torch.linalg.eigh((A + A.mH) / 2); V = torch.linalg.solve_triangular(L.mH, U, upper=True)
        self.mu = solve_mu(e, self.w, ne, tau); self.H = g["H"].to(dev, dtype); C = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.e_abs, self.e, self.V = e.to(dtype), (e - self.mu).to(dtype), V.to(C); self.f = fermi(e - self.mu, tau).to(dtype)
        fp = dfermi(e - self.mu, tau); self.den = float((self.w[:, None] * fp).sum()); self.fp, self.G2 = fp.to(dtype), (divided(e - self.mu, tau) ** 2).to(dtype)
        p = (e - self.mu) <= p_cut; self.pp, self.pq, self.qq = ((p[:, :, None] & p[:, None]).to(dtype), (p[:, :, None] ^ p[:, None]).to(dtype), (~p[:, :, None] & ~p[:, None]).to(dtype))
        self.gw = torch.sigmoid((w_band - (e - self.mu).abs()) / .05).to(dtype); self.c, self.s, self.w = self.c.to(dtype), self.s.to(dtype), self.w.to(dtype); self.valid = abs(self.den) > 1e-6

    def bytes(self): return sum(v.element_size() * v.nelement() for v in self.__dict__.values() if torch.is_tensor(v))
    def to(self, dev): 
        for k, v in list(self.__dict__.items()):
            if torch.is_tensor(v): self.__dict__[k] = v.to(dev, non_blocking=True)
        return self

    def bloch(self, H):
        """Edge blocks (E,no,no), real -> Hermitian (nk,N,N). index_add accumulates repeated entries."""
        HR = torch.zeros(self.nR * self.N ** 2, dtype=H.dtype, device=H.device).index_add(0, self.idx, H.reshape(-1)).reshape(self.nR, -1)
        c, s = self.c.to(H.dtype), self.s.to(H.dtype); M = torch.complex(c @ HR, s @ HR).reshape(-1, self.N, self.N); return (M + M.mH) / 2

    def residual(self, H): return self.V.mH @ self.bloch(H - self.H) @ self.V
    def gauge(self, B): d = torch.diagonal(B, dim1=1, dim2=2).real; return (self.w[:, None] * d).sum() / self.N


def _sub(B, c): return B - c * torch.eye(B.shape[-1], dtype=B.dtype, device=B.device)
def _wsum(r, X2): return torch.einsum("k,kij->", r.w, X2)
def _surrogate(value, grad, X):
    """Scalar with the given value whose gradient with respect to the Hermitian matrix X is `grad` (Re<grad, dX>)."""
    s = (grad.conj() * X).real.sum(); return value + s - s.detach()


def loss_response(r, B, with_dmu=True):
    c = (r.w[:, None] * r.fp * torch.diagonal(B, dim1=1, dim2=2).real).sum() / r.den if with_dmu else r.gauge(B)
    X = _sub(B, c); return _wsum(r, r.G2 * (X.real ** 2 + X.imag ** 2)) / r.N


def loss_blocks(r, B, weights=(1.0, 1.0, 0.1)):
    """NextHAM-style split into low-energy (P: e* <= 3 eV) and high-energy (Q) blocks, each normalised by its size."""
    X = _sub(B, r.gauge(B)); a2 = X.real ** 2 + X.imag ** 2
    return sum(c * _wsum(r, m * a2) / _wsum(r, m).clamp(min=1) for c, m in zip(weights, (r.pp, r.pq, r.qq)))


def _spectrum(r, B):
    A = B.detach() + torch.diag_embed(r.e_abs).to(B.dtype); e, U = torch.linalg.eigh((A + A.mH) / 2); mu = solve_mu(e.double(), r.w.double(), r.ne, r.tau).to(e.dtype); return e - mu, U


def loss_band(r, B):
    e, U = _spectrum(r, B); d = e - r.e; Z = (r.w[:, None] * r.gw).sum().clamp(min=1e-12); val = (r.w[:, None] * r.gw * d ** 2).sum() / Z
    g = 2 * r.w[:, None] * r.gw * d / Z; fp = r.w[:, None] * dfermi(e, r.tau); g = g - g.sum() * fp / fp.sum()
    return _surrogate(val, (U * g[:, None, :]) @ U.mH, B)


def loss_occ(r, B):
    e, U = _spectrum(r, B); M = (U.mH * r.f[:, None, :]) @ U; M = torch.diag_embed(fermi(e, r.tau)).to(U.dtype) - M; val = _wsum(r, M.real ** 2 + M.imag ** 2) / r.N
    fp = dfermi(e, r.tau); W = r.w[:, None, None]; X = W * divided(e, r.tau) * M; c = (r.w[:, None] * fp * torch.diagonal(M, dim1=1, dim2=2).real).sum() / (r.w[:, None] * fp).sum()
    X = X - torch.diag_embed(c * r.w[:, None] * fp).to(X.dtype); return _surrogate(val, 2 / r.N * U @ X @ U.mH, B)


AUX = dict(M0=None, M1=loss_band, M2=loss_blocks, M3=loss_occ, M4=loss_response, M5=lambda r, B: loss_response(r, B, False))


def loss_h(P, H, ptr):
    """Per-structure masked MAE + RMSE (eV); every stored block is supervised with the same unit and weight."""
    out = 0
    for a, b in zip(ptr[:-1], ptr[1:]): d = P[a:b] - H[a:b]; out = out + d.abs().mean() + (d ** 2).mean().sqrt()
    return out / (len(ptr) - 1)


def aux_loss(arm, refs, P, ptr):
    f = AUX[arm]; vals = [f(r, r.residual(P[a:b])) for r, a, b in zip(refs, ptr[:-1], ptr[1:]) if r.valid or arm not in ("M4",)]
    return sum(vals) / max(len(vals), 1)
