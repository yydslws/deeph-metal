"""Public structures for the three datasets. Usage: gen_structures.py {A|B|C} OUTDIR [alexandria.json]

Every row: sid, parent (unit of splitting), group (stratum), split, el, cell, frac. Snapshots of a parent differ only by random
displacements, so a split by parent never puts two snapshots of one strained cell on different sides.
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, make_supercell
from ase.geometry import minkowski_reduce

HOST = {"Al": ("fcc", 4.04, ("Mg", "Si")), "Cu": ("fcc", 3.63, ("Ni", "Zn")), "Nb": ("bcc", 3.31, ("Zr", "Mo"))}
C5 = ("Al", "Cu", "Ti", "V", "Nb")


def rng_of(*key): return np.random.default_rng(int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16))


def strain(a, r, vol=0.03, dev=0.012):
    e = r.normal(0, dev, (3, 3)); e = (e + e.T) / 2; e -= np.eye(3) * np.trace(e) / 3
    a.set_cell(a.cell[:] @ (np.eye(3) * (1 + r.uniform(-vol, vol)) ** (1 / 3) + e), scale_atoms=True); return a


def reduce_cell(a):
    """Same crystal in its Minkowski-reduced cell. Skew primitive cells would need up to 30 times more k points."""
    a.set_cell(minkowski_reduce(a.cell)[0]); a.wrap(); return a


def rattle(a, r, amp):
    d = np.clip(r.normal(0, amp, (len(a), 3)), -2 * amp, 2 * amp); a.positions += d - d.mean(0); return a


def defect(a, kind, r, relax=0.0):
    """Defect at atom 0 with a radial, Gaussian-decaying displacement of its neighbourhood."""
    v = a.get_distances(0, range(len(a)), mic=True, vector=True); d = np.linalg.norm(v, axis=1); on = d > 1e-6; a.positions[on] += (relax * v[on] / d[on, None]) * np.exp(-((d[on] - d[on].min()) / 1.5) ** 2)[:, None]
    if kind == "vac": del a[0]
    elif kind != "perfect": a[0].symbol = kind
    return a


def row(sid, parent, group, split, a, **k):
    a.wrap(); return dict(sid=sid, parent=parent, group=group, split=split, el=a.get_chemical_symbols(), cell=a.cell[:].tolist(), frac=a.get_scaled_positions().tolist(), natoms=len(a), **k)


def assign(rows, frac_val, frac_test, seed):
    """Stratified split over parents; deterministic."""
    by = {}
    for x in rows: by.setdefault(x["group"], {}).setdefault(x.get("unit", x["parent"]), []).append(x)
    for g, ps in sorted(by.items()):
        names = sorted(ps); o = rng_of(seed, g).permutation(len(names)); nt, nv = (int(round(f * len(names))) for f in (frac_test, frac_val))
        for k, i in enumerate(o):
            for x in ps[names[i]]: x["split"] = "test" if k < nt else "val" if k < nt + nv else "train"
    return rows


# In-plane cells: Al, Cu 1x1 (2 atoms per layer); Nb c(2x2) (2 atoms per layer, so a half layer exists); Al/Cu 2x2 on sqrt5 x sqrt5
# primitive surface cells (4 and 5 atoms per layer, misfit 0.5 %); Nb/Mo c(2x2) with a common in-plane constant.
PAIR = {"AlCu": ("Al", "Cu"), "NbMo": ("Nb", "Mo"), "AlAlMg": ("Al", "Al")}
A0 = {"Al": 4.04, "Cu": 3.63, "Nb": 3.31, "Mo": 3.147}


def slab(m, nz):
    """nz conventional cells along z, layers sorted along z, layer 0 at z = 0."""
    if m in ("Nb", "Mo"): return make_supercell(bulk(m, "bcc", a=A0[m], cubic=True), [[1, 1, 0], [-1, 1, 0], [0, 0, nz]])
    return bulk(m, "fcc", a=A0[m], cubic=True).repeat((1, 1, nz))


def delta(m, imp, nz, cover, r, relax=0.0):
    """One (cover = 1) or half (0.5) substituted (001) layer per period; the two adjacent gaps change by `relax`."""
    a = slab(m, nz); z = a.positions[:, 2]; h = A0[m] / 2; lay = np.round(z / h).astype(int) % (2 * nz); on = np.nonzero(lay == 0)[0]
    for i in on[: max(1, int(round(cover * len(on))))]: a[i].symbol = imp
    c = a.cell[:].copy(); up = lay > 0; a.positions[up, 2] += relax; c[2, 2] += 2 * relax; a.set_cell(c); return a


def bilayer(kind, na, nb, r, gap=0.0):
    """Coherent (001) superlattice: na and nb conventional cells of the two metals in one common in-plane cell."""
    A, B = PAIR[kind]
    if kind == "AlCu":  # primitive surface cells: Al 2x2, Cu [[2,1],[-1,2]]
        q = lambda m, t, n: make_supercell(bulk(m, "fcc", a=A0[m], cubic=True), [[*t[0], 0], [*t[1], 0], [0, 0, n]]); x, y = q(A, ((1, 1), (-1, 1)), na), None
        prim = Atoms("Cu2", cell=[A0[B] / 2 ** .5, A0[B] / 2 ** .5, A0[B]], scaled_positions=[(0, 0, 0), (.5, .5, .5)], pbc=True); y = make_supercell(prim, [[2, 1, 0], [-1, 2, 0], [0, 0, nb]]); L = (np.linalg.norm(x.cell[0]) + np.linalg.norm(y.cell[0])) / 2; g = 2.30
    else:
        x, y = slab(A, na), slab(B, nb)
        if kind == "AlAlMg":  # one of the four atoms of every conventional cell, drawn at random
            cz = np.floor(y.positions[:, 2] / A0["Al"] + 1e-6).astype(int)
            for n in range(nb): y[int(r.choice(np.nonzero(cz == n)[0]))].symbol = "Mg"
        L = (np.linalg.norm(x.cell[0]) + np.linalg.norm(y.cell[0])) / 2; g = None
    nu = {"Al": 1.06, "Cu": 1.06, "Nb": 1.33, "Mo": .86}; P, el, z0 = [], [], 0.0
    for t, m, n in ((x, A, na), (y, B, nb)):
        e = L / np.linalg.norm(t.cell[0]) - 1; hz = t.cell[2, 2] * (1 - nu[m] * e); f = t.get_scaled_positions() % 1.0; f[f > 1 - 1e-9] = 0; d = hz / (2 * n)  # biaxial strain with a Poisson response along z
        step = (g or (A0[A] + A0[B]) / 4) + gap - d; P.append(np.c_[f[:, :2] * L, f[:, 2] * hz + z0]); el += t.get_chemical_symbols(); z0 += hz + step
    return Atoms(el, cell=[L, L, z0], positions=np.concatenate(P), pbc=True)


def dataset_a():
    """train/val: 2x2x2 bulk cells plus short (001) periods of 10-23 Angstrom. test: the same motifs with periods of 38-56 Angstrom."""
    out = []; add = lambda p, g, k, a, **q: out.append(row(f"A_{p}_{k}", f"A_{p}", g, "train", a, **q))
    for m, (s, a0, imp) in HOST.items():
        for p in range(14):
            kind = ("perfect", "vac", *imp)[p % 4]; r = rng_of("A2", m, p); base = strain(bulk(m, s, a=a0, cubic=True).repeat(2), r); amp, rel = r.uniform(.01, .10), r.uniform(-.12, .12)
            for k in range(4): add(f"{m}2_{kind}_{p:02d}", f"{m}2", k, rattle(defect(base.copy(), kind, r, rel), r, amp), kind=kind)
        for p in range(12):
            r = rng_of("Ad", m, p); I, nz, cov = imp[p % 2], (3, 4, 5)[(p // 2) % 3], (1.0, .5)[p // 6]; base = strain(delta(m, I, nz, cov, r, r.uniform(-.10, .10)), r, .03, .010); amp = r.uniform(.0, .08)
            for k in range(4): add(f"{m}d{nz}_{I}{int(cov * 100)}_{p:02d}", f"{m}delta", k, rattle(base.copy(), r, amp * (k > 0)), kind="delta", imp=I, cover=cov)
    for kind, sizes in (("AlCu", ((1, 1), (1, 2), (2, 1), (2, 2))), ("NbMo", ((1, 2), (2, 1), (2, 2), (2, 3), (3, 2))), ("AlAlMg", ((1, 2), (2, 2), (2, 3), (3, 2)))):
        for p in range(12):
            r = rng_of("Ai", kind, p); na, nb = sizes[p % len(sizes)]; base = strain(bilayer(kind, na, nb, r, r.uniform(-.10, .15)), r, .03, .010); amp = r.uniform(.0, .08)
            for k in range(4): add(f"{kind}{na}{nb}_{p:02d}", kind, k, rattle(base.copy(), r, amp * (k > 0)), kind="bilayer")
    assign(out, 0.15, 0.0, "A-split-2")
    for m, (s, a0, imp) in HOST.items():  # ideal lattices: any variation of the on-site potential comes from the layer
        for nz in ((10, 12, 14) if s == "fcc" else (12, 14, 16)):
            for I in imp:
                for cov in (1.0, .5): sid = f"At_{m}d{nz}_{I}{int(cov * 100)}"; out.append(row(sid, sid, f"{m}delta", "test", delta(m, I, nz, cov, None), kind="delta", imp=I, cover=cov))
    for kind, sizes in (("AlCu", ((5, 5), (6, 6), (7, 7))), ("NbMo", ((6, 6), (7, 7), (8, 8)))):
        for na, nb in sizes:
            for k in range(2): sid = f"At_{kind}{na}{nb}_{k}"; r = rng_of("At", sid); a = bilayer(kind, na, nb, r); out.append(row(sid, sid, kind, "test", rattle(a, r, .02) if k else a, kind="bilayer"))
    return out


def kagome(nx=1, nz=1):
    a, c, z = 5.4949, 9.3085, 0.742; cell = np.array([[a, 0, 0], [-a / 2, a * 3 ** .5 / 2, 0], [0, 0, c]])
    f = [(0, 0, 0), (.5, 0, .5), (0, .5, .5), (.5, .5, .5), (0, 0, .5), (1 / 3, 2 / 3, z), (2 / 3, 1 / 3, z), (1 / 3, 2 / 3, 1 - z), (2 / 3, 1 / 3, 1 - z)]
    return Atoms("CsV3Sb5", cell=cell, scaled_positions=f, pbc=True).repeat((nx, nx, nz))


def cdw(a, amp, nz, stack):
    """amp > 0 Star-of-David (V rings contract towards a centre), amp < 0 tri-hexagonal. Layer centres shift by a for stack='shift', alternate sign for 'alt'."""
    V = [i for i, e in enumerate(a.get_chemical_symbols()) if e == "V"]; a1 = a.cell[0] / 2; p0 = a.positions.copy()
    for i in V:
        lay = int(np.floor(p0[i, 2] / (a.cell[2, 2] / nz))); ctr = (a1 if (stack == "shift" and lay % 2) else 0 * a1); s = -1 if (stack == "alt" and lay % 2) else 1
        d = p0[i] - ctr; best = min((d - n * a.cell[0] - m * a.cell[1] for n in range(-2, 3) for m in range(-2, 3)), key=lambda v: v[0] ** 2 + v[1] ** 2); q = np.hypot(*best[:2])
        a.positions[i, :2] -= s * amp * (0.080 if q < 3.0 else 0.050) * best[:2] / q
    return a


def dataset_b():
    out = []
    for p in range(20):
        r = rng_of("B1", p); base = strain(kagome(), r, 0.03, 0.008); amp = r.uniform(0.01, 0.07)
        for k in range(4): out.append(row(f"B_prim_{p:02d}_{k}", f"B_prim_{p:02d}", "prim", "train", rattle(base.copy(), r, amp), cdw=0.0))
    for nz, name in ((1, "221"), (2, "222")):
        for p in range(30):
            r = rng_of("B2", nz, p); amp = float(np.linspace(-1.3, 1.3, 30)[p]); stack = ("same", "shift", "alt")[p % 3] if nz == 2 else "same"; base = cdw(strain(kagome(2, nz), r, 0.015, 0.003), amp, nz, stack); T = r.uniform(0.005, 0.04)
            for k in range(4): out.append(row(f"B_{name}_{p:02d}_{k}", f"B_{name}_{p:02d}", name, "train", rattle(base.copy(), r, T * (k > 0)), cdw=amp, stack=stack))
    return assign(out, 0.15, 0.20, "B-split-1")


def dataset_c(entries, nmax=24, nparent=120, height=4.5):
    """Alexandria PBE entries (CC-BY 4.0) in Al-Cu-Ti-V-Nb within 0.1 eV/atom of the hull, non-magnetic, unique (formula, space group).
    Chemical systems take turns, lowest hull distance first, so no system dominates. The split unit is the reduced formula, which is stricter than (formula, space group)."""
    seen, by = set(), {}
    for d in sorted(entries, key=lambda d: (d["attributes"]["_alexandria_hull_distance"], d["id"])):
        t = d["attributes"]; key = (t["chemical_formula_reduced"], t["_alexandria_space_group"])
        if key in seen or abs(t.get("_alexandria_magnetization") or 0) / t["nsites"] > 0.05 or t["nsites"] > 16: continue
        a = reduce_cell(Atoms(t["species_at_sites"], positions=t["cartesian_site_positions"], cell=t["lattice_vectors"], pbc=True)); h = 1 / np.linalg.norm(np.linalg.inv(a.cell[:]).T, axis=1); rep = np.ceil(height / h - 1e-6).astype(int)
        while len(a) * rep.prod() > nmax and rep.max() > 1: rep[np.argmax(rep * h * (rep > 1))] -= 1
        seen.add(key); by.setdefault("-".join(sorted(set(t["elements"]))), []).append((key, d["id"], t["_alexandria_hull_distance"], reduce_cell(a.repeat(tuple(int(x) for x in rep)))))
    pick = [q[i] for i in range(max(map(len, by.values()))) for _, q in sorted(by.items()) if i < len(q)][:nparent]; out = []
    for key, jid, eh, a in pick:
        r = rng_of("C", jid)
        for k in range(6): out.append(row(f"C_{jid}_{k}", f"C_{jid}", "alloy", "train", rattle(strain(a.copy(), r, 0.03, 0.012), r, r.uniform(0.01, 0.08)), unit=key[0], source=jid, formula=key[0], spacegroup=key[1], ehull=eh))
    print(sum(map(len, by.values())), "candidates in", len(by), "systems"); return assign(out, 0.12, 0.18, "C-split-1")


if __name__ == "__main__":
    which, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    rows = {"A": dataset_a, "B": dataset_b}[which]() if which != "C" else dataset_c(json.loads(Path(sys.argv[3]).read_text()))
    dmin = min(Atoms(x["el"], cell=x["cell"], scaled_positions=x["frac"], pbc=True).get_all_distances(mic=True)[np.triu_indices(x["natoms"], 1)].min() for x in rows); par = {}
    for x in rows: assert par.setdefault(x["parent"], x["split"]) == x["split"], "parent crosses splits"
    (out / "structures.json").write_text(json.dumps(rows)); n = lambda k: sum(x["split"] == k for x in rows)
    print(which, len(rows), "structures;", {k: n(k) for k in ("train", "val", "test")}, "; parents", len(par), "; atoms", min(x["natoms"] for x in rows), max(x["natoms"] for x in rows), "; shortest distance %.2f" % dmin)
