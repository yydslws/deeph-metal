"""Public structures for the three datasets. Usage: gen_structures.py {pilot|A|B|C} OUTDIR [alexandria.json]

Every row: sid, parent (unit of splitting), group (stratum), split, el, cell, frac. Snapshots of a parent differ only by random
displacements, so a split by parent never puts two snapshots of one strained cell on different sides.
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, make_supercell

HOST = {"Al": ("fcc", 4.04, ("Mg", "Si")), "Cu": ("fcc", 3.63, ("Ni", "Zn")), "Nb": ("bcc", 3.31, ("Zr", "Mo"))}
C5 = ("Al", "Cu", "Ti", "V", "Nb")


def rng_of(*key): return np.random.default_rng(int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16))


def strain(a, r, vol=0.03, dev=0.012):
    e = r.normal(0, dev, (3, 3)); e = (e + e.T) / 2; e -= np.eye(3) * np.trace(e) / 3
    a.set_cell(a.cell[:] @ (np.eye(3) * (1 + r.uniform(-vol, vol)) ** (1 / 3) + e), scale_atoms=True); return a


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
            for x in ps[names[i]]: x["split"] = "locked_test" if k < nt else "val" if k < nt + nv else "train"
    return rows


def dataset_a():
    out = []
    for m, (s, a0, imp) in HOST.items():
        for p in range(45):  # 30 parents at 2x2x2, 15 at 3x3x3; four snapshots each
            n = 2 if p < 30 else 3; kind = ("perfect", "vac", *imp)[p % 4]; r = rng_of("A", m, p); base = strain(bulk(m, s, a=a0, cubic=True).repeat(n), r); amp = r.uniform(0.01, 0.10); rel = r.uniform(-0.12, 0.12)
            for k in range(4): out.append(row(f"A_{m}{n}_{kind}_{p:02d}_{k}", f"A_{m}_{p:02d}", f"{m}{n}", "train", rattle(defect(base.copy(), kind, r, rel), r, amp), kind=kind))
    assign(out, 0.15, 0.0, "A-split-1")
    for m, (s, a0, imp) in HOST.items():  # locked: isolated defects in cells of 13-17 Angstrom, plus Al/Cu interfaces
        for n in ((5, 6) if s == "fcc" else (4, 5)):
            for kind in ("vac", *imp):
                for k in range(2):
                    r = rng_of("Atest", m, n, kind, k); a = bulk(m, s, a=a0).repeat(n) if s == "fcc" else bulk(m, s, a=a0, cubic=True).repeat(n)
                    if k: a.set_cell(a.cell[:] * (1 + r.uniform(-0.02, 0.02)) ** (1 / 3), scale_atoms=True)
                    a = defect(a, kind, r, r.uniform(-0.05, 0.05)); a = rattle(a, r, 0.02) if k else a
                    out.append(row(f"At_{m}{n}_{kind}_{k}", f"At_{m}{n}_{kind}", "isolated", "locked_test", a, kind=kind, defect_frac=[0.0, 0.0, 0.0]))
    for k in range(9): r = rng_of("Aint", k); out.append(row(f"At_AlCu_{k}", f"At_AlCu_{k}", "interface", "locked_test", interface(r, k), kind="interface"))
    return out


def interface(r, k):
    """Al(001) 2x2 on Cu(001) sqrt5 x sqrt5, residual misfit 0.5 %."""
    nl = (6, 8, 8)[k % 3]; al = bulk("Al", "fcc", a=4.04, cubic=True); cu = make_supercell(bulk("Cu", "fcc", a=3.63, cubic=True), [[2, 1, 0], [-1, 2, 0], [0, 0, nl // 2]]); al = al.repeat((2, 2, nl // 2)); L = (8.08 + 3.63 * 5 ** .5) / 2
    fa, fc = al.get_scaled_positions(), cu.get_scaled_positions(); ha, hc = al.cell[2, 2], cu.cell[2, 2]; g = 2.40 + r.uniform(-0.1, 0.2); H = ha - 2.02 + hc - 1.815 + 2 * g; sh = r.uniform(0, 1, 2)
    pa = np.c_[fa[:, :2] * L, fa[:, 2] * ha]; pc = np.c_[((fc[:, :2] + sh) % 1) * L, fc[:, 2] * hc + ha - 2.02 + g]
    return rattle(Atoms(["Al"] * len(pa) + ["Cu"] * len(pc), cell=[L, L, H], positions=np.r_[pa, pc], pbc=True), r, 0.02 + 0.01 * (k % 3))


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
        a = Atoms(t["species_at_sites"], positions=t["cartesian_site_positions"], cell=t["lattice_vectors"], pbc=True); h = 1 / np.linalg.norm(np.linalg.inv(a.cell[:]).T, axis=1); rep = np.ceil(height / h - 1e-6).astype(int)
        while len(a) * rep.prod() > nmax and rep.max() > 1: rep[np.argmax(rep * h * (rep > 1))] -= 1
        seen.add(key); by.setdefault("-".join(sorted(set(t["elements"]))), []).append((key, d["id"], t["_alexandria_hull_distance"], a.repeat(tuple(int(x) for x in rep))))
    pick = [q[i] for i in range(max(map(len, by.values()))) for _, q in sorted(by.items()) if i < len(q)][:nparent]; out = []
    for key, jid, eh, a in pick:
        r = rng_of("C", jid)
        for k in range(6): out.append(row(f"C_{jid}_{k}", f"C_{jid}", "alloy", "train", rattle(strain(a.copy(), r, 0.03, 0.012), r, r.uniform(0.01, 0.08)), unit=key[0], source=jid, formula=key[0], spacegroup=key[1], ehull=eh))
    print(sum(map(len, by.values())), "candidates in", len(by), "systems"); return assign(out, 0.12, 0.18, "C-split-1")


def pilot():
    """Gate and timing set; never part of a dataset (separate random streams)."""
    out = []; r = rng_of("pilot")
    b2 = Atoms("AlCu", cell=np.eye(3) * 2.98, scaled_positions=[(0, 0, 0), (.5, .5, .5)], pbc=True).repeat((2, 2, 1))
    for k in range(8): out.append(row(f"p_AlCu_{k}", f"p_AlCu_{k}", "pilot", "pilot", rattle(strain(b2.copy(), r), r, 0.05)))
    for k in range(8): out.append(row(f"p_CVS_{k}", f"p_CVS_{k}", "pilot", "pilot", rattle(strain(kagome(), r, 0.02, 0.006), r, 0.03)))
    q = np.linalg.qr(rng_of("rot").normal(size=(3, 3)))[0]; q *= np.sign(np.linalg.det(q))
    for s in ("p_AlCu_0", "p_CVS_0"): x = next(y for y in out if y["sid"] == s); out.append(dict(x, sid=s + "_rot", cell=(np.array(x["cell"]) @ q.T).tolist()))
    for m, n, kind in (("Al", 2, "vac"), ("Cu", 2, "Zn"), ("Nb", 3, "Zr"), ("Al", 3, "vac")): out.append(row(f"p_{m}{n}_{kind}", f"p_{m}{n}", "pilot", "pilot", rattle(defect(bulk(m, HOST[m][0], a=HOST[m][1], cubic=True).repeat(n), kind, r, .05), r, .03)))
    x = next(y for y in out if y["sid"] == "p_Al2_vac"); out += [dict(x, sid=f"p_Al2_vac_k{d}", kdensity=float(d)) for d in (45, 100)]
    out.append(row("p_CVS222", "p_CVS222", "pilot", "pilot", rattle(cdw(kagome(2, 2), 1.0, 2, "shift"), r, .02))); return out


if __name__ == "__main__":
    which, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    rows = {"pilot": pilot, "A": dataset_a, "B": dataset_b}[which]() if which != "C" else dataset_c(json.loads(Path(sys.argv[3]).read_text()))
    dmin = min(Atoms(x["el"], cell=x["cell"], scaled_positions=x["frac"], pbc=True).get_all_distances(mic=True)[np.triu_indices(x["natoms"], 1)].min() for x in rows); par = {}
    for x in rows: assert par.setdefault(x["parent"], x["split"]) == x["split"], "parent crosses splits"
    (out / "structures.json").write_text(json.dumps(rows)); sp = {k: sorted(x["sid"] for x in rows if x["split"] == k) for k in sorted({x["split"] for x in rows})}; t = json.dumps(dict(split=sp, parents=par), indent=0, sort_keys=True)
    (out / "split.json").write_text(t); (out / "split.sha256").write_text(hashlib.sha256(t.encode()).hexdigest() + "  split.json\n")
    print(which, len(rows), "structures;", {k: len(v) for k, v in sp.items()}, "; parents", len(par), "; atoms", min(x["natoms"] for x in rows), max(x["natoms"] for x in rows), "; shortest distance %.2f" % dmin)
