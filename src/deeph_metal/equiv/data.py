"""Bidirectional adapter: DeepH-v1 structure directory <-> edge tensors in e3nn order.

DeepH-v1 stores real harmonics with m = -l..l (l=1: y,z,x). That is e3nn's order once vectors are passed as (y,z,x),
so the orbital map is the identity; tests/test_prop_equiv.py checks it on overlaps of a rigidly rotated crystal.
"""
from __future__ import annotations

import numpy as np
import torch
from e3nn import o3

from .io import read_dir, read_h5, write_h5  # noqa: F401

YZX = [1, 2, 0]


def orbital_rotation(ls, R) -> torch.Tensor:
    """Orbital matrix D for a proper or improper rotation R of Cartesian (x,y,z) vectors: H' = D H D^T."""
    R = torch.as_tensor(np.asarray(R), dtype=torch.float64); det = torch.det(R).sign(); Q = (R * det)[YZX][:, YZX]
    return torch.block_diag(*[(1.0 if det > 0 else (-1.0) ** l) * o3.Irrep(l, 1).D_from_matrix(Q) for l in ls]).to(torch.float64)


class Blocks:
    """Orthogonal map between H blocks (E, no, no) and irreps channels, grouped by (l, parity)."""

    def __init__(self, ls):
        self.ls, off = ls, np.cumsum([0] + [2 * l + 1 for l in ls]); self.items = []
        for a, l1 in enumerate(ls):
            for b, l2 in enumerate(ls):
                for l in range(abs(l1 - l2), l1 + l2 + 1):
                    self.items.append((l, (-1) ** (l1 + l2), int(off[a]), l1, int(off[b]), l2))
        self.items.sort(key=lambda t: (t[0], -t[1])); self.no = int(off[-1])
        self.irreps = o3.Irreps([(1, (t[0], t[1])) for t in self.items]).simplify()
        C = torch.zeros(self.no * self.no, self.no * self.no, dtype=torch.float64); k = 0; self.channel = []
        for c, (l, p, oa, l1, ob, l2) in enumerate(self.items):
            w = o3.wigner_3j(l1, l2, l, dtype=torch.float64) * (2 * l + 1) ** .5
            for m in range(2 * l + 1):
                full = torch.zeros(self.no, self.no, dtype=torch.float64); full[oa:oa + 2 * l1 + 1, ob:ob + 2 * l2 + 1] = w[:, :, m]; C[:, k] = full.reshape(-1); k += 1; self.channel.append(c)
        self.C, self.channel = C, torch.tensor(self.channel)
        self.l = torch.tensor([t[0] for t in self.items]); self.natural = torch.tensor([t[1] == (-1) ** t[0] for t in self.items])

    def to_irreps(self, H): return H.reshape(len(H), -1) @ self.C.to(H)
    def to_blocks(self, y): return (y @ self.C.to(y).T).reshape(len(y), self.no, self.no)


def graph(s, dtype=torch.float32) -> dict:
    t = lambda x, d=dtype: torch.as_tensor(np.ascontiguousarray(x), dtype=d)
    ap = s["pairs"]; g = dict(edge_index=t(ap[:, 3:].T, torch.long), R=t(ap[:, :3], torch.float64), vec=t(s["vec"]), rev=t(s["rev"], torch.long), natoms=len(s["pos"]), name=s["name"], S=t(s["S"], torch.float64))
    if "H" in s: g["H"] = t(s["H"], torch.float64)
    return g


def collate(gs) -> dict:
    a = np.cumsum([0] + [g["natoms"] for g in gs]); e = np.cumsum([0] + [len(g["vec"]) for g in gs]); out = dict(ptr=e.tolist(), natoms=int(a[-1]), batch=torch.cat([torch.full((g["natoms"],), i, dtype=torch.long) for i, g in enumerate(gs)]), graphs=gs)
    out["edge_index"] = torch.cat([g["edge_index"] + int(a[i]) for i, g in enumerate(gs)], 1); out["rev"] = torch.cat([g["rev"] + int(e[i]) for i, g in enumerate(gs)]); out["vec"] = torch.cat([g["vec"] for g in gs])
    if "H" in gs[0]: out["H"] = torch.cat([g["H"] for g in gs])
    return out


def to(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else [to(x, dev) for x in v] if k == "graphs" else v) for k, v in b.items()}
