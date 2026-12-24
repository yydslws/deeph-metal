#!/usr/bin/env python
"""Line A (T41-T44): truth-free scores, then labels, then statistics. CPU only.

score  reads POSCAR, overlap and the two predictions; the reference Hamiltonian is never copied into its input directory
label  reads the reference and the main prediction
"""
import argparse, csv, hashlib, json, os, shutil, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deeph_metal.physics.io import load_deeph_structure
from deeph_metal.physics.spectral import compute_realspace_h_mae, generate_kmesh
from deeph_metal.propagation.metrics import *

ROOTS = {"gen": "umm-metal-20261224", "rep": "umm-replicate-20261224"}


def structures(base):
    out = []
    for tag, d in ROOTS.items():
        for r in json.loads((base / d / "structures.json").read_text()):
            dom = {"gen": "gen", "main": "real", "fair": "chiral"}[{"eval": "gen"}.get(r["role"], r["role"])] if r["role"] != "pilot" else f"pilot_{tag}"
            out.append(dict(sid=r["sid"], root=str(base / d), domain=dom, formula=r["formula"], natoms=r["natoms"], nelect=r["nelect"]))
    return out


def mesh(n, scale=1.0):
    m = next((m for lim, m in ((40, 8), (120, 6), (350, 4), (750, 3)) if n <= lim), 2)
    return (int(round(m * scale)),) * 3


def half_kmesh(m):
    """Merge k and -k (H(R), S(R) are real, so both give the same spectra and complex-conjugate matrices)."""
    k, w = generate_kmesh(m)
    key = {}
    for i, q in enumerate(np.rint(k * np.array(m)).astype(int)):
        a, b = tuple(q % np.array(m)), tuple((-q) % np.array(m))
        key.setdefault(min(a, b), []).append(i)
    return k[[v[0] for v in key.values()]], np.array([w[v].sum() for v in key.values()])


def orbitals(st):
    return np.repeat(np.arange(len(st.counts)), st.counts), np.concatenate([np.repeat(l, 2 * np.array(l) + 1) for l in st.ls_per_atom])


def load(d, h, ne):
    return load_deeph_structure(d, h_file=str(h), symmetrize=True, hermitian_tol=1e-3, n_electrons_override=None) if ne is None else load_deeph_structure(d, h_file=str(h), symmetrize=True, hermitian_tol=1e-3, n_electrons_override=ne)


def predictions(r, tmp):
    """Write A and B on the overlap's block layout. Uses overlap, POSCAR and predictions only."""
    sys.path.insert(0, r["root"])
    import umm_io as u
    src, sid = Path(r["root"]) / "dft" / r["sid"], r["sid"]
    info = json.loads((src / "info.json").read_text())
    clean = {k: info[k] for k in ("atoms_quantity", "orbits_quantity", "orthogonal_basis", "spinful", "elements_orbital_map") if k in info}
    clean["fermi_energy_eV"] = 0.0
    for f in ("POSCAR", "overlap.h5"):
        shutil.copy(src / f, tmp / f)
    (tmp / "info.json").write_text(json.dumps(clean))
    ap, cs, cb, _ = u.read_blocks(tmp / "overlap.h5")
    sp = u.read_poscar(tmp / "POSCAR")[1]
    # full shards 0..3 first; "p" holds duplicates of pilots
    shard = sorted(p for p in (Path(r["root"]) / "infer").glob(f"*/inputs/dft/{sid}"))[0].parents[2]
    a = u.align(ap, *u.read_blocks(u.find_pred(shard / "outputs", sid)), cs)
    b = u.align(ap, *u.invert_blocks(*u.read_blocks(u.find_pred(shard / "outputs", sid + "i")), sp, info["elements_orbital_map"]), cs)
    for n, e in (("A", a), ("B", b)):
        u.write_blocks(tmp / f"{n}.h5", ap, cs, cb, e)
    return src


def setup(st, r, o):
    n = st.n_ao
    m = mesh(n, o["mesh_scale"])
    k, w = half_kmesh(m)
    atom, shell = orbitals(st)
    return k, m, make_basis(bloch(st.S_R, k, n), w, r["nelect"], atom, shell)


def score_one(a):
    r, o = a
    t0 = time.time(); row = dict(sid=r["sid"], domain=r["domain"], formula=r["formula"], natoms=r["natoms"], status="ok")
    try:
        with tempfile.TemporaryDirectory(dir=o["tmp"]) as t:
            t = Path(t); predictions(r, t)
            assert not list(t.glob("hamiltonian*"))
            sa, sb = (load(t, (t / f"{x}.h5").resolve(), r["nelect"]) for x in "AB")
            k, m, b = setup(sa, r, o); n = sa.n_ao
            A, B = (state(bloch(s.H_R, k, n), b, o["tau"]) for s in (sa, sb))
            row["C1"] = compute_realspace_h_mae(sa.H_R, sb.H_R, sa.S_R)["H_MAE_aligned_meV"]
            D, _ = residual(A, B, b)
            row["D_orth"] = 1e3 * float(np.sqrt(np.einsum("k,kij->", b.w, np.abs(D) ** 2) / n))
            f = five(A, B, b, window=o["window"], sigma=o["sigma"], union_window=True)
            row.update(C2=f["E_W"], C3=f["E_occ"], dE_W=f["E_W"], dE_occ=f["E_occ"], dE_sub=f["E_sub"], dE_pop=f["E_pop"], dE_DOS=f["E_DOS"])
            ra, rb = response(A, D, b), response(B, -D, b)
            na, nb = response(A, D, b, with_dmu=False), response(B, -D, b, with_dmu=False)
            row.update(U_resp=np.sqrt((ra["value"] ** 2 + rb["value"] ** 2) / 2), U_resp_a=ra["value"], U_nodmu=np.sqrt((na["value"] ** 2 + nb["value"] ** 2) / 2),
                       valid_response=ra["valid"] and rb["valid"], n_window_a=f["n_window_ref"], n_window_b=f["n_window_pred"], kmesh=m[0], n_orb=n, cond=b.cond)
    except Exception as x:
        row["status"] = f"{type(x).__name__}: {x}"[:200]
    row["sec"] = round(time.time() - t0, 1)
    return row


def label_one(a):
    r, o = a
    t0 = time.time(); row = dict(sid=r["sid"], domain=r["domain"], formula=r["formula"], natoms=r["natoms"], status="ok")
    try:
        with tempfile.TemporaryDirectory(dir=o["tmp"]) as t:
            t = Path(t); src = predictions(r, t)
            ref, sa = load(src, (src / "hamiltonian.h5").resolve(), r["nelect"]), load(t, (t / "A.h5").resolve(), r["nelect"])
            k, m, b = setup(ref, r, o); n = ref.n_ao
            R, P = (state(bloch(s.H_R, k, n), b, o["tau"]) for s in (ref, sa))
            row.update(five(R, P, b, window=o["window"], sigma=o["sigma"]))
            D, c = residual(R, P, b)
            row.update(components(R, D, b, window=o["window"]))
            row["H_MAE"] = compute_realspace_h_mae(ref.H_R, sa.H_R, ref.S_R)["H_MAE_aligned_meV"]
            q = response(R, D, b); q0 = response(R, D, b, with_dmu=False)
            row.update(resp_true=q["value"], resp_true_nodmu=q0["value"], resp_rel_err=abs(q["value"] / row["E_occ"] - 1) if row["E_occ"] > 0 else float("nan"))
            e = R.e; near = np.diff(np.sort(e, 1), axis=1); mid = (np.abs(e[:, :-1]) <= o["window"])
            row.update(n_orb=n, cond=b.cond, kmesh=m[0], median_gap_meV=1e3 * float(np.median(near[mid])) if mid.any() else float("nan"), S_max_diff=float(max(abs(ref.S_R[x] - sa.S_R[x]).max() for x in ref.S_R)))
            if o["mech"]:
                row["mech"] = mechanism(R, D, b, o)
    except Exception as x:
        row["status"] = f"{type(x).__name__}: {x}"[:200]
    row["sec"] = round(time.time() - t0, 1)
    return row


def mechanism(R, D, b, o):
    """T44: scaled true residual, and random residuals of equal norm confined to one part of the anchor eigenbasis."""
    out = []; n = D.shape[-1]; w = b.w
    norm = lambda X: float(np.sqrt(np.einsum("k,kij->", w, np.abs(X) ** 2)))
    def one(kind, X, amp):
        P = solve(R.A + X, b, o["tau"]); f = five(R, P, b, window=o["window"]); q = response(R, X, b)
        out.append(dict(kind=kind, amp=amp, norm_meV=1e3 * norm(X) / np.sqrt(n), **{k: f[k] for k in ("E_W", "E_occ", "E_sub", "E_pop", "E_DOS")}, resp=q["value"], rel=abs(q["value"] / f["E_occ"] - 1) if f["E_occ"] > 1e-12 else float("nan")))
    for al in (.1, .5, 1.):
        one("true", al * D, al)
    one("true@10meV", D * (.01 * np.sqrt(n) / norm(D)), .01 * np.sqrt(n) / norm(D))
    rng = np.random.default_rng(int(hashlib.sha256(o["sid_seed"].encode()).hexdigest()[:8], 16) if o.get("sid_seed") else 0)
    G = rng.normal(size=D.shape) + 1j * rng.normal(size=D.shape); G = herm(G)
    c = clusters(R.e, .005); same = c[:, :, None] == c[:, None, :]; p = np.abs(R.e) <= o["window"]; near = p[:, :, None] & p[:, None, :]; eye = np.eye(n, dtype=bool)[None]
    masks = dict(rand_all=np.ones_like(same), intra_near=same & near, inter_near=~same & near, near_far=p[:, :, None] ^ p[:, None, :], far_far=~p[:, :, None] & ~p[:, None, :], diagonal=np.broadcast_to(eye, same.shape))
    base = norm(D)
    for kind, mk in masks.items():
        X = G * mk
        if norm(X) == 0:
            continue
        X = R.U @ (X * base / norm(X)) @ R.U.conj().transpose(0, 2, 1)
        for al in (.1, 1.):
            one(kind, al * X, al)
        one(kind + "@10meV", X * (.01 * np.sqrt(n) / base), .01 * np.sqrt(n) / base)
    one("common_shift", np.broadcast_to(base / np.sqrt(n) * np.eye(n), D.shape).astype(complex), 1.)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["plan", "score", "label"]); p.add_argument("--base", default=str(Path.home() / "lws")); p.add_argument("--out"); p.add_argument("--sids"); p.add_argument("--shard", default="0/1")
    p.add_argument("--tau", type=float, default=.05); p.add_argument("--window", type=float, default=.25); p.add_argument("--sigma", type=float, default=.05); p.add_argument("--mesh-scale", type=float, default=1.0); p.add_argument("--mech", action="store_true"); p.add_argument("--nw", type=int, default=12)
    a = p.parse_args(); rows = structures(Path(a.base))
    if a.sids: keep = set(Path(a.sids).read_text().split()); rows = [r for r in rows if r["sid"] in keep]
    i, m = map(int, a.shard.split("/")); rows = sorted(rows, key=lambda r: (-r["natoms"], r["sid"]))[i::m]
    if a.mode == "plan":
        from collections import Counter
        return print(json.dumps(dict(Counter(r["domain"] for r in rows)))), print("dry run: nothing submitted")
    tmp = Path(a.out).parent / "tmp"; tmp.mkdir(parents=True, exist_ok=True)
    o = dict(tau=a.tau, window=a.window, sigma=a.sigma, mesh_scale=a.mesh_scale, mech=a.mech, tmp=str(tmp)); t0 = time.time()
    with ProcessPoolExecutor(a.nw) as ex: res = list(ex.map(score_one if a.mode == "score" else label_one, [(r, dict(o, sid_seed=r["sid"])) for r in rows], chunksize=1))
    Path(a.out).write_text(json.dumps(res)); print(a.mode, len(res), "ok", sum(r["status"] == "ok" for r in res), round(time.time() - t0), "s"); [print(r["sid"], r["status"]) for r in res if r["status"] != "ok"]


if __name__ == "__main__":
    main()
