"""Analytic screened long-range head: node charges from a constrained quadratic energy, potential projected on overlaps.

Units eV and Angstrom. mode: none | coulomb_qeq (bare 1/G^2) | yukawa_tf (Thomas-Fermi) | lindhard (static Lindhard function).
Only scalars, |G| and structure factors enter, so any proper or improper rotation of the crystal leaves charges and potentials
unchanged, and a common factor per (Z, l) shell commutes with the rotation of that shell (Schur).

The product of two Gaussian form factors is exp(-sigma^2 G^2). At sigma = 0.9 it suppresses the 2k_F component by 2.5e-3 (Cu) to
5e-5 (Al) and no Friedel oscillation survives; the defaults sigma0 = 0.5, sigma_min = 0.3, G_max = 9 keep it. All modes share them.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus

E2 = 14.399645  # e^2 / (4 pi eps0), eV Angstrom
MODES = ("none", "coulomb_qeq", "yukawa_tf", "lindhard")


def lindhard_pi(x, gamma: float = 0.015):
    """Static 3D Lindhard function in units of its x -> 0 limit, x = G / 2k_F; gamma rounds the logarithmic kink at x = 1."""
    a = 1 + gamma ** 2; small = x < 1e-3; y = torch.where(small, torch.ones_like(x) * 0.5, x)
    full = 0.5 + (1 - y ** 2) / (8 * y) * torch.log(((1 + y) ** 2 + gamma ** 2) / ((1 - y) ** 2 + gamma ** 2))
    return torch.where(small, 0.5 + 0.5 * (1 - x ** 2) * (1 / a + (1 - 3 * gamma ** 2) / (3 * a ** 3) * x ** 2), full)


def denominator(g2, mode, ktf, kf, gamma):
    """D(G) = G^2 eps(G), shared by the lattice sum and the self-energy integral."""
    if mode == "yukawa_tf": return g2 + ktf ** 2
    if mode == "lindhard": return g2 + ktf ** 2 * lindhard_pi(g2.sqrt() / (2 * kf), gamma)
    return g2


def self_energy(sigma, mode, ktf=None, kf=None, gmax: float = 9.0, gamma: float = 0.015, n: int = 64):
    """J_ii of one isolated Gaussian charge, (2 e^2 / pi) int_0^Gmax G^2 exp(-sigma^2 G^2) / D(G) dG, Gauss-Legendre."""
    x, w = np.polynomial.legendre.leggauss(n); G = torch.as_tensor((x + 1) * gmax / 2).to(sigma); w = torch.as_tensor(w * gmax / 2).to(sigma); g2 = G ** 2
    return 2 * E2 / math.pi * (torch.exp(-g2[None] * sigma[:, None] ** 2) @ (w * g2 / denominator(g2, mode, ktf, kf, gamma)))


def reciprocal_vectors(cell, gmax: float):
    """Half of the nonzero G with |G| <= gmax (the other half is the inversion image)."""
    B = 2 * math.pi * torch.linalg.inv(cell).T; n = [int(gmax * float(v.norm()) / (2 * math.pi)) + 1 for v in cell]
    m = torch.cartesian_prod(*[torch.arange(-k, k + 1, device=cell.device) for k in n])
    m = m[(m[:, 0] > 0) | ((m[:, 0] == 0) & ((m[:, 1] > 0) | ((m[:, 1] == 0) & (m[:, 2] > 0))))].to(cell)
    G = m @ B; return G[(G ** 2).sum(1) <= gmax ** 2]


def kernel(pos, cell, sigma, mode, ktf=None, kf=None, gmax: float = 9.0, gamma: float = 0.015):
    """J_ij (eV per e^2): Gaussian-smeared screened Coulomb interaction summed over nonzero G. Positive semidefinite."""
    G = reciprocal_vectors(cell, gmax); g2 = (G ** 2).sum(1); den = denominator(g2, mode, ktf, kf, gamma)
    ph = G @ pos.T; amp = (2 * 4 * math.pi * E2 / torch.linalg.det(cell).abs() / den).sqrt()[:, None] * torch.exp(-0.5 * g2[:, None] * sigma[None] ** 2)
    c, s = amp * torch.cos(ph), amp * torch.sin(ph); return c.T @ c + s.T @ s


def solve_charges(J, chi, u, j_self):
    """Minimise chi.q + u q^2 / 2 + q.J.q / 2 with sum(q) = 0. Returns q and the non-local potential J q - j_self q.

    The linear system keeps the full positive semidefinite J. The potential drops the r = 0 self term (about 16 eV per e at
    sigma = 0.5), a one-atom quantity the short-range branch already represents; other atoms and all periodic images remain.
    """
    n = len(chi); K = torch.zeros(n + 1, n + 1, dtype=J.dtype, device=J.device); K[:n, :n] = J + torch.diag(u); K[:n, n] = 1; K[n, :n] = 1
    q = torch.linalg.solve(K, torch.cat([-chi, chi.new_zeros(1)]))[:n]; return q, J @ q - j_self * q


def project(phi, alpha_row, alpha_col, S, b):
    """Edge blocks [mean + (a_i dPhi_i + a_j dPhi_j)/2] S with dPhi = Phi - cell mean.

    Shell factors act on the fluctuation only: with a factor on the full potential, Phi -> Phi + c would not give H -> H + cS.
    """
    n = len(b["aptr"]) - 1; cnt = torch.bincount(b["batch"], minlength=n).to(phi); mean = phi.new_zeros(n).index_add(0, b["batch"], phi) / cnt
    m = mean.index_select(0, b["batch"]); d = phi - m; i, j = b["edge_index"][:, b["eflat"]]
    return (m.index_select(0, i) + 0.5 * (alpha_row * d.index_select(0, i) + alpha_col * d.index_select(0, j))) * S


class ScreeningHead(nn.Module):
    def __init__(self, n_scalar: int, nz: int, lmax: int, mode: str = "lindhard", hidden: int = 64, gmax: float = 9.0, gamma: float = 0.015, u_min: float = 0.5, sigma0: float = 0.5, sigma_min: float = 0.3):
        super().__init__(); assert mode in MODES; self.mode, self.gmax, self.gamma, self.u_min, self.sigma_min = mode, gmax, gamma, u_min, sigma_min
        inv = lambda y: math.log(math.expm1(y))
        self.node = nn.Sequential(nn.Linear(n_scalar + nz, hidden), nn.SiLU(), nn.Linear(hidden, 2)); self.glob = nn.Sequential(nn.Linear(n_scalar + nz, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        nn.init.normal_(self.node[-1].weight, std=1e-2); nn.init.zeros_(self.glob[-1].weight)  # small but nonzero chi: with chi = 0 only the last layer would receive a gradient
        with torch.no_grad(): self.node[-1].bias.copy_(torch.tensor([0.0, inv(1.5)])); self.glob[-1].bias.copy_(torch.tensor([inv(1.9), inv(1.4)]))  # u ~ 2 eV, k_TF ~ 1.9, k_F ~ 1.6 per Angstrom
        self.alpha = nn.Parameter(torch.zeros(nz, lmax + 1)); self.sig = nn.Parameter(torch.full((nz,), inv(sigma0 - sigma_min)))

    def parameters_physical(self, h, b):
        nz = self.sig.shape[0]; f = torch.cat([h, torch.nn.functional.one_hot(b["x"], nz).to(h)], 1); n = len(b["aptr"]) - 1; o = self.node(f).double()
        m = f.new_zeros(n, f.shape[1]).index_add(0, b["batch"], f) / torch.bincount(b["batch"], minlength=n).to(f)[:, None]; k = softplus(self.glob(m).double())
        return dict(chi=o[:, 0], u=softplus(o[:, 1]) + self.u_min, ktf=k[:, 0], kf=k[:, 1] + 0.2, sigma=(softplus(self.sig.double()) + self.sigma_min)[b["x"]], alpha=1 + torch.tanh(self.alpha.double()))

    def forward(self, h, b):
        """Returns the flat FP64 correction and a dict with q, phi and the physical parameters."""
        p = self.parameters_physical(h, b); q, phi = [], []
        for n, (a, z) in enumerate(zip(b["aptr"][:-1], b["aptr"][1:])):
            v = (p["sigma"][a:z], self.mode, p["ktf"][n], p["kf"][n], self.gmax, self.gamma); J = kernel(b["pos"][a:z].double(), b["cell"][n].double(), *v)
            x, y = solve_charges(J, p["chi"][a:z], p["u"][a:z], self_energy(*v)); q.append(x); phi.append(y)
        p["q"], p["phi"] = torch.cat(q), torch.cat(phi); i, j = b["edge_index"][:, b["eflat"]]
        a, w = p["alpha"].reshape(-1), p["alpha"].shape[1]; return project(p["phi"], a.index_select(0, b["x"][i] * w + b["lrow"]), a.index_select(0, b["x"][j] * w + b["lcol"]), b["S"].double(), b), p
