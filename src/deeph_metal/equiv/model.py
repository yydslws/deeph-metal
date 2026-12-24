"""MetalDeepHE3: H = prior + short-range DeepH-E3 correction + screened long-range head, Hermitian by construction.

The backbone is the unmodified upstream `Net` (github.com/Xiaoxun-Gong/DeepH-E3, MIT, 036bf95b); set DEEPHE3_PATH.
Its layer norm averages over every node that shares a `batch` index. We pass one index per atom, which turns it into an
ordinary per-atom layer norm: the short-range branch is then strictly local and does not depend on the cell size.
"""
from __future__ import annotations

import os
import sys
import types

import torch
from e3nn import o3
from torch import nn

from .blocks import YZX, Blocks
from .lindhard import ScreeningHead

PRIORS = ("h0", "spline2c", "none")


def _upstream():
    if "torch_scatter" not in sys.modules:
        try:
            import torch_scatter  # noqa: F401
        except ImportError:  # stand-in for the one function the network uses
            m = types.ModuleType("torch_scatter")
            def scatter(src, index, dim=0, dim_size=None, reduce="add"):
                assert dim == 0 and reduce in ("add", "sum", "mean"); n = int(index.max()) + 1 if dim_size is None else dim_size
                out = src.new_zeros((n,) + src.shape[1:]).index_add(0, index, src)
                return out / src.new_zeros(n).index_add(0, index, src.new_ones(len(index))).clamp(min=1).view(-1, *[1] * (src.dim() - 1)) if reduce == "mean" else out
            m.scatter = scatter; sys.modules["torch_scatter"] = m
    if "deephe3" not in sys.modules:  # skip the package __init__, which imports a file-format layer we do not use
        k = types.ModuleType("deephe3"); k.__path__ = [os.path.join(os.environ["DEEPHE3_PATH"], "deephe3")]; sys.modules["deephe3"] = k
    from deephe3.model import Net
    return Net


class _Data(types.SimpleNamespace):
    def __getitem__(self, k): return getattr(self, k)


class MetalDeepHE3(nn.Module):
    def __init__(self, orbital_map, r_max, mid="64x0e+32x1o+16x2e+8x3o+8x4e", blocks=3, lmax=4, knots=24, num_basis=64, n_scalar=32, prior="h0", lr_mode="lindhard", norm_scope="atom"):
        super().__init__(); assert prior in PRIORS and norm_scope in ("atom", "cell")
        self.cfg = dict(orbital_map={int(k): list(v) for k, v in orbital_map.items()}, r_max=float(r_max), mid=mid, blocks=blocks, lmax=lmax, knots=knots, num_basis=num_basis, n_scalar=n_scalar, prior=prior, lr_mode=lr_mode, norm_scope=norm_scope)
        self.map = Blocks(self.cfg["orbital_map"]); nz, npair, nc = self.map.nz, self.map.nz ** 2, self.map.nch; mid = o3.Irreps(mid); mul = {ir.l: m for m, ir in mid}; need = {(ir.l, ir.p): m for m, ir in self.map.irreps}; have = {(ir.l, ir.p) for _, ir in mid}
        post = [(max(m, need.get((ir.l, ir.p), 0)), ir) for m, ir in mid] + [(max(mul.get(l, 8) // 2, 4, m), o3.Irrep(l, p)) for (l, p), m in need.items() if (l, p) not in have]
        post = o3.Irreps(sorted(post, key=lambda t: (t[1].l, -t[1].p * (-1) ** t[1].l))); sc = f"{mid[0].mul}x0e"
        self.net = _upstream()(num_species=nz, irreps_embed_node=sc, irreps_edge_init=sc, irreps_sh=o3.Irreps([(1, (l, (-1) ** l)) for l in range(lmax + 1)]), irreps_mid_node=mid, irreps_post_node=mid, irreps_out_node=f"{n_scalar}x0e",
                               irreps_mid_edge=mid, irreps_post_edge=post, irreps_out_edge=self.map.irreps, num_block=blocks, r_max=r_max, use_sc=True, no_parity=False, use_sbf=False, num_basis=num_basis)
        self.head = ScreeningHead(n_scalar, nz, self.map.lmax_orb, lr_mode) if lr_mode != "none" else None
        # normaliser fitted on the training split: per ordered species pair, functions of the edge length only
        z = lambda *s: torch.zeros(*s, dtype=torch.float64)
        self.register_buffer("onmean", z(nz, nc)); self.register_buffer("onstd", z(nz, nc) + 1); self.register_buffer("a", z(npair, knots, nc)); self.register_buffer("rms", z(npair, knots, nc) + 1); self.register_buffer("comp2ch", self.map.comp2ch)
        self.register_buffer("isl0", ((self.map.l == 0) & self.map.natural).double()); self.register_buffer("nat", self.map.natural.double())
        self.ylm = o3.SphericalHarmonics(o3.Irreps([(1, (l, (-1) ** l)) for l in range(int(self.map.l.max()) + 1)]), normalize=True, normalization="component")
        self.register_buffer("yidx", torch.cat([torch.arange(int(l) ** 2, (int(l) + 1) ** 2) for l in self.map.l]))

    def _interp(self, r):
        x = (r / self.cfg["r_max"]).clamp(0, 1 - 1e-9) * (self.cfg["knots"] - 1); i = x.long(); return i, (x - i)[:, None]

    def _y(self, v): return self.ylm(v[:, YZX])[:, self.yidx] * self.nat[self.comp2ch]

    def normaliser(self, b):
        """(mean, scale) in irreps space, FP64: two-centre mean of the target and rms of what is left."""
        v, p = b["vec"].double(), b["ptype"]; r = v.norm(dim=1); on = (r < 1e-6)[:, None]; i, f = self._interp(r); z = p // self.map.nz
        s = (1 - f) * self.rms[p, i] + f * self.rms[p, i + 1]; m = ((1 - f) * self.a[p, i] + f * self.a[p, i + 1])[:, self.comp2ch] * self._y(torch.where(on, torch.ones_like(v), v))
        m = torch.where(on, self.onmean[z][:, self.comp2ch] * (self.isl0)[self.comp2ch], m); s = torch.where(on, self.onstd[z], s)[:, self.comp2ch]
        return (torch.zeros_like(m) if self.cfg["prior"] == "none" else m), s

    @torch.no_grad()
    def fit_normaliser(self, batches):
        """Training split only. Target is H - H0 for prior h0, H otherwise."""
        dev = self.a.device; nz, K, nc = self.map.nz, self.cfg["knots"], self.map.nch; ch = self.comp2ch; dim = (2 * self.map.l + 1).double().to(dev); pool = lambda x: x.new_zeros(len(x), nc).index_add(1, ch, x)
        T = [(self.map.to_irreps((b["H"] - b["H0"] if self.cfg["prior"] == "h0" else b["H"]).double().to(dev), {**b, "groups": [(p, e.to(dev), f.to(dev)) for p, e, f in b["groups"]]}), b["vec"].double().to(dev), b["ptype"].to(dev)) for b in batches]
        y, v, p = (torch.cat(x) for x in zip(*T)); r = v.norm(dim=1); on = r < 1e-6; mean_on = self.cfg["prior"] != "none"
        for z in range(nz):
            w = on & (p == z * nz + z)
            if w.any(): m = pool(y[w]).mean(0) * self.isl0 * mean_on; self.onmean[z] = m; self.onstd[z] = (pool((y[w] - m[ch]) ** 2).mean(0) / dim).sqrt().clamp(min=1e-3)
        for q in range(nz * nz):
            w = ~on & (p == q)
            if not w.any(): continue
            i, f = self._interp(r[w]); n = torch.arange(int(w.sum()), device=dev); P = torch.zeros(len(n), K, dtype=torch.float64, device=dev); P[n, i] = 1 - f[:, 0]; P[n, i + 1] = f[:, 0]; Y = self._y(v[w]); t = y[w]
            G = P.T @ P; D2 = torch.diff(torch.eye(K, dtype=torch.float64, device=dev), n=2, dim=0); reg = 1e-6 * G.diagonal().max() * (torch.eye(K, dtype=torch.float64, device=dev) + 10 * D2.T @ D2)  # knots without data are smooth continuations
            a = torch.linalg.solve(G + reg, P.T @ (pool(t * Y) / dim)) * self.nat * mean_on; self.a[q] = a; res = t - (P @ a)[:, ch] * Y; self.rms[q] = torch.linalg.solve(G + reg, P.T @ (pool(res ** 2) / dim)).clamp(min=0).sqrt().clamp(min=2e-5)
        return self

    def forward(self, b, return_info=False):
        """Flat Hamiltonian blocks (eV) in the dtype of the network."""
        dt = torch.get_default_dtype(); v = b["vec"].to(dt); group = torch.arange(b["natoms"], device=v.device) if self.cfg["norm_scope"] == "atom" else b["batch"]
        d = _Data(x=b["x"], edge_index=b["edge_index"], batch=group, edge_attr=torch.cat([v.norm(dim=1, keepdim=True), v], 1)); h, y = self.net(d); m, s = self.normaliser(b); info = {}
        H = self.map.to_flat(m + s * y.double(), b)
        if self.cfg["prior"] == "h0": H = H + b["H0"]
        if self.head is not None: lr, info = self.head(h, b); H = H + lr
        H = (0.5 * (H + H.index_select(0, b["tperm"]))).to(dt); return (H, info) if return_info else H
