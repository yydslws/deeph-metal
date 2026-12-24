"""Variable-size orbital blocks (Z_i, Z_j) <-> one shared set of e3nn irreps, plus graph construction and batching.

DeepH-v1 real harmonics (m = -l..l; l=1: y,z,x) equal e3nn's order once vectors are passed as (y,z,x).
A matrix over all edges is one flat vector; block e occupies ptr[e]:ptr[e+1] in row-major order.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch
from e3nn import o3

YZX = [1, 2, 0]


def orbital_rotation(ls, R) -> torch.Tensor:
    """D with H' = D_i H D_j^T for a proper or improper rotation R of Cartesian (x,y,z) vectors."""
    R = torch.as_tensor(np.asarray(R), dtype=torch.float64); det = torch.det(R).sign(); Q = (R * det)[YZX][:, YZX]
    return torch.block_diag(*[(1.0 if det > 0 else (-1.0) ** l) * o3.Irrep(l, 1).D_from_matrix(Q) for l in ls]).to(torch.float64)


class Blocks:
    """Orthogonal Clebsch-Gordan maps C^(a,b) for every ordered species pair p = a * nz + b.

    The shared irreps hold, for each (l, parity), the largest multiplicity over all pairs; sel[p] picks the
    components a pair uses. comp2ch maps a shared component to its channel (one l-multiplet).
    """

    def __init__(self, orbital_map: dict[int, list[int]]):
        self.zs = sorted(orbital_map); self.ls = [list(orbital_map[z]) for z in self.zs]; self.nz = len(self.zs)
        self.no = [sum(2 * l + 1 for l in ls) for ls in self.ls]; self.lmax_orb = max(max(ls) for ls in self.ls)
        items = []
        for A in self.ls:
            for B in self.ls:
                oa, ob = np.cumsum([0] + [2 * l + 1 for l in A]), np.cumsum([0] + [2 * l + 1 for l in B])
                items.append([(l, (-1) ** (l1 + l2), int(oa[a]), l1, int(ob[b]), l2) for a, l1 in enumerate(A) for b, l2 in enumerate(B) for l in range(abs(l1 - l2), l1 + l2 + 1)])
        count = [Counter((t[0], t[1]) for t in it) for it in items]; keys = sorted(set().union(*count), key=lambda k: (k[0], -k[1])); mult = {k: max(c[k] for c in count) for k in keys}
        self.irreps = o3.Irreps([(mult[k], k) for k in keys]); self.dim = self.irreps.dim
        ch0, d0, c, d, ch_l, ch_p = {}, {}, 0, 0, [], []
        for k in keys:
            ch0[k], d0[k] = c, d; c += mult[k]; d += mult[k] * (2 * k[0] + 1); ch_l += [k[0]] * mult[k]; ch_p += [k[1]] * mult[k]
        self.l = torch.tensor(ch_l); self.natural = torch.tensor([p == (-1) ** l for l, p in zip(ch_l, ch_p)]); self.nch = c
        self.comp2ch = torch.repeat_interleave(torch.arange(c), 2 * self.l + 1); self.sel, self.C, self.used = [], [], torch.zeros(len(items), c, dtype=torch.bool)
        for p, it in enumerate(items):
            na, nb = self.no[p // self.nz], self.no[p % self.nz]; seen = Counter(); sel, cols = [], []
            for l, par, oa, l1, ob, l2 in it:
                n = seen[(l, par)]; seen[(l, par)] += 1; w = o3.wigner_3j(l1, l2, l, dtype=torch.float64) * (2 * l + 1) ** .5; self.used[p, ch0[(l, par)] + n] = True
                for m in range(2 * l + 1):
                    full = torch.zeros(na, nb, dtype=torch.float64); full[oa:oa + 2 * l1 + 1, ob:ob + 2 * l2 + 1] = w[:, :, m]; cols.append(full.reshape(-1)); sel.append(d0[(l, par)] + n * (2 * l + 1) + m)
            self.sel.append(torch.tensor(sel)); self.C.append(torch.stack(cols, 1))

    def to_irreps(self, flat, b):
        """Flat blocks -> (E, dim); components a pair does not use stay zero."""
        out = flat.new_zeros(len(b["ptype"]), self.dim)
        for p, e, f in b["groups"]: out[e[:, None], self.sel[p].to(e.device)] = flat[f] @ self.C[p].to(flat)
        return out

    def to_flat(self, y, b):
        idx, val = [], []
        for p, e, f in b["groups"]: idx.append(f.reshape(-1)); val.append((y.index_select(0, e).index_select(1, self.sel[p].to(e.device)) @ self.C[p].to(y).T).reshape(-1))
        return y.new_zeros(b["nflat"]).index_copy(0, torch.cat(idx), torch.cat(val))


def _groups(ptype, ptr):
    """[(pair type, edge ids, (E_p, na*nb) flat indices)]"""
    out = []
    for p in torch.unique(ptype).tolist():
        e = torch.nonzero(ptype == p)[:, 0]; n = int(ptr[e[0] + 1] - ptr[e[0]]); out.append((p, e, ptr[e][:, None] + torch.arange(n, device=ptr.device)))
    return out


def graph(s: dict, blk: Blocks, numbers: dict[str, int], dev="cpu") -> dict:
    """Structure dict (io.openmx.read_dir or a packed record) -> tensors. Index arrays are derived on `dev`, only compact arrays are stored."""
    D, I = torch.float64, torch.long; t = lambda x, d=D: torch.as_tensor(np.ascontiguousarray(x)).to(dev, d); ap = t(s["pairs"], I); z = t([blk.zs.index(numbers[e]) for e in s["el"]], I); no = t(blk.no, I)[z]
    i, j = ap[:, 3], ap[:, 4]; cnt = no[i] * no[j]; z0 = cnt.new_zeros(1); ptr = torch.cat([z0, cnt.cumsum(0)]); oo = torch.cat([z0, no.cumsum(0)]); n = int(ptr[-1]); e = torch.repeat_interleave(torch.arange(len(ap), device=dev), cnt, output_size=n); k = torch.arange(n, device=dev) - ptr[e]; nb = no[j][e]; mu, nu = k // nb, k % nb
    ell = torch.zeros(blk.nz, max(blk.no), dtype=I, device=dev)
    for q, ls in enumerate(blk.ls): ell[q, :blk.no[q]] = torch.repeat_interleave(torch.tensor(ls, device=dev), torch.tensor([2 * l + 1 for l in ls], device=dev))
    g = dict(name=s["name"], natoms=len(z), x=z, cell=t(s["cell"]), pos=t(s["pos"]), vec=t(s["vec"]), R=ap[:, :3].to(D), edge_index=ap[:, 3:].T.contiguous(), ptype=z[i] * blk.nz + z[j], ptr=ptr, eflat=e, tperm=ptr[t(s["rev"], I)[e]] + nu * no[i][e] + mu,
             row=oo[i][e] + mu, col=oo[j][e] + nu, lrow=ell[z[i][e], mu], lcol=ell[z[j][e], nu], norb=int(oo[-1]), nelect=s.get("nelect"))
    g.update({m: t(s[m]) for m in ("S", "H0", "H") if m in s}); return g


def collate(gs: list[dict]) -> dict:
    """Disjoint union. Per-structure offsets: aptr (atoms), eptr (edges), fptr (flat entries)."""
    A = np.cumsum([0] + [g["natoms"] for g in gs]).tolist(); E = np.cumsum([0] + [len(g["vec"]) for g in gs]).tolist(); F = np.cumsum([0] + [len(g["eflat"]) for g in gs]).tolist(); c = lambda k, off=None: torch.cat([g[k] + (off[n] if off else 0) for n, g in enumerate(gs)])
    b = dict(natoms=A[-1], aptr=A, eptr=E, fptr=F, nflat=F[-1], x=c("x"), pos=c("pos"), vec=c("vec"), ptype=c("ptype"), eflat=c("eflat", E), tperm=c("tperm", F), lrow=c("lrow"), lcol=c("lcol"), cell=torch.stack([g["cell"] for g in gs]),
             edge_index=torch.cat([g["edge_index"] + A[n] for n, g in enumerate(gs)], 1), batch=torch.cat([torch.full((g["natoms"],), n, dtype=torch.long, device=g["x"].device) for n, g in enumerate(gs)]), names=[g["name"] for g in gs])
    ptr = torch.cat([g["ptr"][:-1] + F[n] for n, g in enumerate(gs)] + [gs[0]["ptr"].new_tensor([F[-1]])]); b["groups"] = _groups(b["ptype"], ptr)
    for m in ("S", "H0", "H"):
        if all(m in g for g in gs): b[m] = c(m)
    return b


def to(b, dev):
    mv = lambda v: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v
    return {k: ([(p, mv(e), mv(f)) for p, e, f in v] if k == "groups" else mv(v)) for k, v in b.items()}
