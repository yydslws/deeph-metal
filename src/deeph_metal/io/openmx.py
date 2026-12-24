"""Multi-species OpenMX inputs and reading/writing of overlap.h5 / hamiltonian_0.h5 / hamiltonian.h5.

Directory format (DeepH-v1): POSCAR, info.json and one CSR-like h5 per matrix with keys atom_pairs (Rx,Ry,Rz,i,j),
chunk_shapes, chunk_boundaries, entries. Orbitals follow the DeepH-v1 order (m = -l..l). Energies eV, lengths Angstrom.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

# element: (PAO with contraction, pseudopotential, valence electrons). PBE19 set shared with the public UMM model.
SPECIES = {
    "Mg": ("Mg9.0-s3p2d1", "Mg_PBE19", 8), "Al": ("Al7.0-s2p2d1", "Al_PBE19", 3), "Si": ("Si7.0-s2p2d1", "Si_PBE19", 4), "Ti": ("Ti7.0-s3p2d1", "Ti_PBE19", 12),
    "V": ("V6.0-s3p2d1", "V_PBE19", 13), "Ni": ("Ni6.0S-s3p2d1", "Ni_PBE19S", 16), "Cu": ("Cu6.0S-s3p2d1", "Cu_PBE19S", 11), "Zn": ("Zn6.0S-s3p2d1", "Zn_PBE19S", 12),
    "Zr": ("Zr7.0-s3p2d2", "Zr_PBE19", 12), "Nb": ("Nb7.0-s3p2d2", "Nb_PBE19", 13), "Mo": ("Mo7.0-s3p2d2", "Mo_PBE19", 14), "Sb": ("Sb7.0-s3p2d2", "Sb_PBE19", 15), "Cs": ("Cs12.0-s3p2d2", "Cs_PBE19", 9),
}
NUMBER = {"Mg": 12, "Al": 13, "Si": 14, "Ti": 22, "V": 23, "Ni": 28, "Cu": 29, "Zn": 30, "Zr": 40, "Nb": 41, "Mo": 42, "Sb": 51, "Cs": 55}
BOHR = 0.529177210903
FILES = dict(S="overlap.h5", H0="hamiltonian_0.h5", H="hamiltonian.h5")

TEMPLATE = """System.CurrrentDirectory  ./
System.Name               openmx
level.of.stdout           1
level.of.fileout          0
DATA.PATH                 {data}
HS.fileout                on
Species.Number            {ns}
<Definition.of.Atomic.Species
{species}
Definition.of.Atomic.Species>
Atoms.Number              {n}
Atoms.SpeciesAndCoordinates.Unit  FRAC
<Atoms.SpeciesAndCoordinates
{atoms}
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit    Ang
<Atoms.UnitVectors
{cell}
Atoms.UnitVectors>
scf.XcType                GGA-PBE
scf.ElectronicTemperature 300.0
scf.energycutoff          300
scf.maxIter               {maxiter}
scf.EigenvalueSolver      Band
scf.Kgrid                 {k}
scf.criterion             {crit}
scf.partialCoreCorrection ON
scf.SpinPolarization      Off
scf.SpinOrbit.Coupling    Off
scf.Mixing.Type           {mixer}
scf.Init.Mixing.Weight    {mix}
scf.Min.Mixing.Weight     0.001
scf.Max.Mixing.Weight     {maxmix}
{kerker}scf.Mixing.History        30
scf.Mixing.StartPulay     {pulay}
scf.Mixing.EveryPulay     1
1DFFT.NumGridK            900
1DFFT.NumGridR            900
1DFFT.EnergyCutoff        3600.0
scf.restart               {restart}
MD.Type                   Nomd
"""


def orbital_ls(el: str) -> list[int]:
    """Al7.0-s2p2d1 -> [0,0,1,1,2]"""
    t = SPECIES[el][0].split("-")[1]
    return [("spdf").index(t[i]) for i in range(0, len(t), 2) for _ in range(int(t[i + 1]))]


def cutoff(el: str) -> float:
    s = SPECIES[el][0].split("-")[0][len(el):].rstrip("SH")
    return float(s) * BOHR


def kgrid(cell, density: float = 80.0) -> list[int]:
    """n_i >= density * |b_i| / 2 pi, i.e. an equivalent supercell edge of at least `density` Angstrom."""
    return [max(1, int(np.ceil(density * x - 1e-6))) for x in np.linalg.norm(np.linalg.inv(cell).T, axis=1)]


def write_input(path, el, cell, frac, data_path, *, maxiter=200, criterion=1e-7, density=80.0, k=None, mix=0.05, maxmix=0.3, kerker=None, pulay=6, mixer="RMM-DIISK", restart="off"):
    kinds = sorted(set(el)); k = k or kgrid(cell, density)
    f = lambda v: " ".join(f"{x:.16f}" for x in v)
    Path(path).write_text(TEMPLATE.format(
        data=data_path, ns=len(kinds), n=len(el), maxiter=maxiter, crit=criterion, k=" ".join(map(str, k)), mix=mix, maxmix=maxmix, mixer=mixer, kerker="" if kerker is None else f"scf.Kerker.factor         {kerker}\n", pulay=pulay, restart=restart,
        species="\n".join(f" {e} {SPECIES[e][0]} {SPECIES[e][1]}" for e in kinds), cell="\n".join("  " + f(v) for v in np.asarray(cell)),
        atoms="\n".join(f" {i + 1} {e} {f(r)} {SPECIES[e][2] / 2} {SPECIES[e][2] / 2}" for i, (e, r) in enumerate(zip(el, frac)))))


def read_h5(p):
    with h5py.File(p) as h:
        return h["atom_pairs"][:], h["chunk_shapes"][:], h["chunk_boundaries"][:], np.asarray(h["entries"][:], float)


def write_h5(p, pairs, shapes, entries):
    shapes = np.asarray(shapes); b = np.concatenate([[0], np.cumsum(shapes.prod(1))])
    with h5py.File(p, "w") as h:
        h["atom_pairs"], h["chunk_shapes"], h["chunk_boundaries"], h["entries"] = np.asarray(pairs), shapes, b, np.asarray(entries, float)


def read_poscar(p):
    L = Path(p).read_text().splitlines(); cell = np.array([[float(x) for x in l.split()] for l in L[2:5]]) * float(L[1])
    el = [e for e, n in zip(L[5].split(), L[6].split()) for _ in range(int(n))]
    x = np.array([[float(v) for v in l.split()[:3]] for l in L[8:8 + len(el)]])
    return el, cell, (x @ cell if L[7].strip()[0].lower() == "d" else x)


def finish(s: dict) -> dict:
    """Derived edge arrays: vec, rev, ptr, flat transpose index."""
    ap, ptr = s["pairs"], s["ptr"]; ix = {tuple(q): k for k, q in enumerate(ap.tolist())}
    s["rev"] = np.array([ix[(-a, -b, -c, j, i)] for a, b, c, i, j in ap.tolist()])
    s["vec"] = s["pos"][ap[:, 4]] + ap[:, :3] @ s["cell"] - s["pos"][ap[:, 3]]
    return s


def read_dir(d, matrices=("S", "H0", "H")) -> dict:
    """One structure with flat, variable-size blocks: matrix[ptr[e]:ptr[e+1]] is the (no_i, no_j) block of edge e."""
    d = Path(d); el, cell, pos = read_poscar(d / "POSCAR"); info = json.loads((d / "info.json").read_text()) if (d / "info.json").exists() else {}
    ls = {e: list(info.get("elements_orbital_map", {}).get(e, orbital_ls(e))) for e in sorted(set(el))}; no = np.array([sum(2 * l + 1 for l in ls[e]) for e in el])
    ap, cs, cb, x = read_h5(d / FILES["S"]); assert (cs == np.stack([no[ap[:, 3]], no[ap[:, 4]]], 1)).all() and len(np.unique(ap, axis=0)) == len(ap)
    order = np.lexsort(ap.T[::-1]); out = dict(name=d.name, el=el, ls=ls, cell=cell, pos=pos, no=no, pairs=ap[order], ptr=np.concatenate([[0], np.cumsum(cs[order].prod(1))]))
    for m in matrices:
        bp, bs, bb, h = read_h5(d / FILES[m]); o = np.lexsort(bp.T[::-1]); assert np.array_equal(bp[o], out["pairs"]) and np.array_equal(bs[o], cs[order]), f"{m} and S supports differ"
        out[m] = np.concatenate([h[bb[k]:bb[k + 1]] for k in o])
    if "fermi_energy_eV" in info: out["mu_dft"] = float(info["fermi_energy_eV"])
    out["nelect"] = float(sum(SPECIES[e][2] for e in el))
    return finish(out)


def record(root, r) -> dict | None:
    """Compact record of one finished structure (FP32; of each Hermitian pair of blocks one is stored), None if it failed or did not converge.
    status/<sid>: sid, four return codes, H0 and SCF seconds, SCF steps, host, last NormRD. OpenMX stops on the energy criterion (1e-7 Ha)."""
    sid = r["sid"]; f = Path(root) / "status" / sid; st = f.read_text().split() if f.exists() else []
    if not (len(st) > 12 and st[1:5] == ["0"] * 4 and int(st[7]) < 200 and float(st[12]) < 1e-4 and all((Path(root) / "dft" / sid / x).exists() for x in FILES.values())): return None
    s = read_dir(Path(root) / "dft" / sid); half = np.repeat(np.arange(len(s["rev"])) <= s["rev"], np.diff(s["ptr"]))
    s.update({m: s[m][half].astype(np.float32) for m in ("S", "H0", "H")}, pairs=s["pairs"].astype(np.int32), rev=s["rev"].astype(np.int32), group=r["group"]); s.pop("ptr"); s.pop("vec"); return s


def pack(root, split: str, out) -> dict:
    """All records of one split in a single file. Failed structures are listed, not hidden."""
    import torch
    rows = [r for r in json.loads((Path(root) / "structures.json").read_text()) if r["split"] == split]; rec = [record(root, r) for r in rows]
    Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save([x for x in rec if x], out); return dict(split=split, n=sum(x is not None for x in rec), missing=[r["sid"] for r, x in zip(rows, rec) if x is None])


def load_pack(p) -> list[dict]:
    """Inverse of pack: full Hermitian matrices, block pointers and edge vectors."""
    import torch
    out = torch.load(p, weights_only=False)
    for s in out:
        a, rev = s["pairs"], s["rev"].astype(np.int64); ni, nj = s["no"][a[:, 3]], s["no"][a[:, 4]]; n = ni * nj; ptr = np.concatenate([[0], np.cumsum(n)]); e = np.repeat(np.arange(len(a)), n); half = e <= rev[e]
        k = np.arange(ptr[-1]) - ptr[e]; t = ptr[rev[e]] + (k % nj[e]) * ni[e] + k // nj[e]; s["ptr"] = ptr; s["vec"] = s["pos"][a[:, 4]] + a[:, :3] @ s["cell"] - s["pos"][a[:, 3]]
        for m in ("S", "H0", "H"): x = np.zeros(ptr[-1], np.float32); x[half] = s[m]; x[~half] = x[t[~half]]; s[m] = x
    return out
