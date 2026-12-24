"""DeepH-E3 `Net` (unmodified upstream module) with an explicit AO output map.

Set DEEPHE3_PATH to a checkout of github.com/Xiaoxun-Gong/DeepH-E3 (MIT, tested at 036bf95b).
Output = two-centre average a_c(r) Y_l(direction) fitted on the training split + rms_c(r) * network. Both factors are
functions of edge length only, so equivariance is untouched; they only condition the regression.
"""
from __future__ import annotations

import os
import sys
import types

import torch
from e3nn import o3
from torch import nn

from .data import YZX, Blocks


def _upstream():
    if "torch_scatter" not in sys.modules:
        try:
            import torch_scatter  # noqa: F401
        except ImportError:  # minimal stand-in for the single function used by the network
            m = types.ModuleType("torch_scatter")
            def scatter(src, index, dim=0, dim_size=None, reduce="add"):
                assert dim == 0 and reduce in ("add", "sum", "mean")
                n = int(index.max()) + 1 if dim_size is None else dim_size
                out = src.new_zeros((n,) + src.shape[1:]).index_add(0, index, src)
                return out / src.new_zeros(n).index_add(0, index, src.new_ones(len(index))).clamp(min=1).view(-1, *[1] * (src.dim() - 1)) if reduce == "mean" else out
            m.scatter = scatter; sys.modules["torch_scatter"] = m
    p = os.environ["DEEPHE3_PATH"]
    if "deephe3" not in sys.modules:  # skip deephe3/__init__ (imports the file-format layer we do not use)
        k = types.ModuleType("deephe3"); k.__path__ = [os.path.join(p, "deephe3")]; sys.modules["deephe3"] = k
    from deephe3.model import Net
    return Net


class _Batch(types.SimpleNamespace):
    def __getitem__(self, k): return getattr(self, k)


class HNet(nn.Module):
    def __init__(self, ls, r_max, mid="64x0e+32x1o+16x2e+8x3o+8x4e", blocks=3, lmax=4, knots=24, num_basis=64):
        super().__init__()
        self.cfg = dict(ls=list(ls), r_max=float(r_max), mid=mid, blocks=blocks, lmax=lmax, knots=knots, num_basis=num_basis)
        self.map = Blocks(ls); mid = o3.Irreps(mid)
        have = {(ir.l, ir.p) for _, ir in mid}; mul = {ir.l: m for m, ir in mid}
        post = o3.Irreps(sorted([(m, ir) for m, ir in mid] + [(max(mul.get(ir.l, 8) // 2, 4), ir) for _, ir in self.map.irreps if (ir.l, ir.p) not in have], key=lambda t: (t[1].l, -t[1].p * (-1) ** t[1].l)))
        need = {(ir.l, ir.p): m for m, ir in self.map.irreps}
        post = o3.Irreps([(max(m, need.get((ir.l, ir.p), 0)), ir) for m, ir in post])
        Net = _upstream(); sc = f"{mid[0].mul}x0e"
        self.net = Net(num_species=1, irreps_embed_node=sc, irreps_edge_init=sc, irreps_sh=o3.Irreps([(1, (l, (-1) ** l)) for l in range(lmax + 1)]), irreps_mid_node=mid, irreps_post_node=mid,
                       irreps_out_node="1x0e", irreps_mid_edge=mid, irreps_post_edge=post, irreps_out_edge=self.map.irreps, num_block=blocks, r_max=r_max, use_sc=True, no_parity=False, use_sbf=False, num_basis=num_basis)
        nc = len(self.map.items); self.register_buffer("ch", self.map.channel); self.register_buffer("C", self.map.C.to(torch.get_default_dtype()))
        self.register_buffer("onmean", torch.zeros(nc)); self.register_buffer("onstd", torch.ones(nc)); self.register_buffer("a", torch.zeros(knots, nc)); self.register_buffer("rms", torch.ones(knots, nc))
        self.register_buffer("isl0", (self.map.l == 0) & self.map.natural)
        self.ylm = o3.SphericalHarmonics(o3.Irreps([(1, (l, (-1) ** l)) for l in range(int(self.map.l.max()) + 1)]), normalize=True, normalization="component")

    def _interp(self, r):
        x = (r / self.cfg["r_max"]).clamp(0, 1 - 1e-6) * (self.cfg["knots"] - 1); i = x.long(); return i, (x - i)[:, None]

    def _y(self, v):
        Y = self.ylm(v[:, YZX].double()).to(v.dtype); idx = torch.cat([torch.arange(int(l) ** 2, (int(l) + 1) ** 2) for l in self.map.l]).to(v.device); return Y[:, idx] * self.map.natural.to(v)[self.ch]

    def baseline(self, v):
        r = v.norm(dim=1); on = r < 1e-6; i, f = self._interp(r)
        s = ((1 - f) * self.rms[i] + f * self.rms[i + 1])[:, self.ch]; b = ((1 - f) * self.a[i] + f * self.a[i + 1])[:, self.ch] * self._y(torch.where(on[:, None], torch.ones_like(v), v))
        o = on[:, None]; return torch.where(o, (self.onmean * self.isl0)[self.ch][None], b), torch.where(o, self.onstd[self.ch][None], s)

    @torch.no_grad()
    def fit_baseline(self, gs):
        """Training split only."""
        dev = self.a.device; v = torch.cat([g["vec"].double() for g in gs]).to(dev); y = self.map.to_irreps(torch.cat([g["H"] for g in gs])).to(dev); r = v.norm(dim=1); on = r < 1e-6; nc = self.a.shape[1]; ch = self.ch
        dim = (2 * self.map.l + 1).double().to(dev); pool = lambda x: torch.zeros(len(x), nc, dtype=torch.float64, device=dev).index_add(1, ch, x)
        m = pool(y[on]).mean(0) * self.isl0; self.onmean.copy_(m); d = y[on] - m[ch]; self.onstd.copy_((pool(d ** 2).mean(0) / dim).sqrt().clamp(min=1e-4))
        v, y, r = v[~on], y[~on], r[~on]; K = self.cfg["knots"]; i, f = self._interp(r); Phi = torch.zeros(len(r), K, dtype=torch.float64, device=dev); Phi[torch.arange(len(r)), i] = 1 - f[:, 0].double(); Phi[torch.arange(len(r)), i + 1] = f[:, 0].double()
        Y = self._y(v); t = pool(y * Y) / dim; G = Phi.T @ Phi; reg = 1e-3 * G.diagonal().max() * torch.eye(K, device=dev, dtype=torch.float64) * 1e-3; a = torch.linalg.solve(G + reg, Phi.T @ t); self.a.copy_(a * self.map.natural.to(a))
        res = y - (Phi @ self.a.double())[:, ch] * Y; q = pool(res ** 2) / dim; self.rms.copy_((torch.linalg.solve(G + reg, Phi.T @ q).clamp(min=0)).sqrt().clamp(min=2e-5))
        return float((res.abs()).mean() * 1e3), float(d.abs().mean() * 1e3)

    def forward(self, b):
        v = b["vec"].to(self.C.dtype); d = _Batch(x=torch.zeros(b["natoms"], dtype=torch.long, device=v.device), edge_index=b["edge_index"], batch=b["batch"], edge_attr=torch.cat([v.norm(dim=1, keepdim=True), v], 1))
        out = self.net(d); y = out[1] if isinstance(out, tuple) else out; base, sc = self.baseline(v)
        H = ((base + sc * y) @ self.C.T).reshape(-1, self.map.no, self.map.no)
        return 0.5 * (H + H[b["rev"]].transpose(1, 2))
