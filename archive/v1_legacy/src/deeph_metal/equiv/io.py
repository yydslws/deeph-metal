"""DeepH-v1 directory reader/writer without a torch dependency."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


def read_h5(p):
    with h5py.File(p) as h:
        return h["atom_pairs"][:], h["chunk_shapes"][:], h["chunk_boundaries"][:], np.asarray(h["entries"][:], float)


def read_dir(d, h_name="hamiltonian.h5", need_h=True) -> dict:
    """Single-species structures only: every block has the same shape."""
    d = Path(d); info = json.loads((d / "info.json").read_text()); L = (d / "POSCAR").read_text().splitlines()
    cell = np.array([[float(x) for x in l.split()] for l in L[2:5]]) * float(L[1]); el = L[5].split(); n = int(L[6].split()[0])
    assert len(el) == 1, "adapter supports one species"
    x = np.array([[float(v) for v in l.split()[:3]] for l in L[8:8 + n]]); pos = x @ cell if L[7].strip()[0].lower() == "d" else x
    ap, cs, cb, s = read_h5(d / "overlap.h5"); ls = info["elements_orbital_map"][el[0]]; no = sum(2 * l + 1 for l in ls)
    assert (cs == no).all() and len(np.unique(ap, axis=0)) == len(ap)
    out = dict(cell=cell, pos=pos, ls=ls, no=no, pairs=ap, S=s.reshape(-1, no, no), name=d.name, element=el[0])
    if need_h:
        bp, _, bb, h = read_h5(d / h_name); ix = {tuple(q): k for k, q in enumerate(bp.tolist())}
        assert set(ix) == {tuple(q) for q in ap.tolist()}, "H and S supports differ"
        out["H"] = np.stack([h[bb[ix[tuple(q)]]:bb[ix[tuple(q)] + 1]].reshape(no, no) for q in ap.tolist()])
    ix = {tuple(q): k for k, q in enumerate(ap.tolist())}
    out["rev"] = np.array([ix[(-a, -b, -c, j, i)] for a, b, c, i, j in ap.tolist()])
    out["vec"] = pos[ap[:, 4]] + ap[:, :3] @ cell - pos[ap[:, 3]]
    return out


def write_h5(p, pairs, H):
    n, no = len(H), H.shape[1]
    with h5py.File(p, "w") as h:
        h["atom_pairs"], h["chunk_shapes"], h["chunk_boundaries"], h["entries"] = pairs, np.full((n, 2), no), np.arange(n + 1) * no * no, np.asarray(H, float).ravel()
