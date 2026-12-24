#!/usr/bin/env python3
"""T36 backbone diagnostics on MoS2: rotation covariance, orbital convention, 1/8-configuration overfit."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DFT = ROOT / "../dftcourse/MoS2_train/inputs/dft"
SPLIT, MAN = ROOT / "manifests/mos2_p0/split.json", ROOT / "manifests/mos2_p0/manifest.csv"


def real_ylm(l, v):
    """Unnormalised-consistent real harmonics, m = -l..l (DeepH v1 'wiki' order)."""
    x, y, z = v.T
    if l == 0:
        return np.ones((len(v), 1))
    if l == 1:
        return np.stack([y, z, x], 1)
    if l == 2:
        c = np.sqrt(3.0)
        return np.stack([c * x * y, c * y * z, 0.5 * (3 * z * z - 1), c * x * z, 0.5 * c * (x * x - y * y)], 1)
    raise ValueError(l)


def wigner(l, R):
    v = np.random.default_rng(0).standard_normal((50, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    # Y(R v) = Y(v) D^T
    D = np.linalg.lstsq(real_ylm(l, v), real_ylm(l, v @ R.T), rcond=None)[0].T
    assert np.allclose(D @ D.T, np.eye(2 * l + 1), atol=1e-10)
    return D


def atom_D(ls, R):
    import scipy.linalg as la
    return la.block_diag(*[wigner(int(l), R) for l in ls])


def rotated_structure(st, R):
    import copy
    import scipy.linalg as la
    import scipy.sparse as sp
    D = sp.csr_matrix(la.block_diag(*[atom_D(ls, R) for ls in st.ls_per_atom]))
    o = copy.copy(st)
    o.lattice, o.site_positions = R @ st.lattice, R @ st.site_positions
    o.rlat = 2 * np.pi * np.linalg.inv(o.lattice).T
    o.H_R = {k: sp.csc_matrix(D @ h @ D.T) for k, h in st.H_R.items()}
    o.S_R = {k: sp.csc_matrix(D @ h @ D.T) for k, h in st.S_R.items()}
    return o


def axis_rot(axis, deg):
    from scipy.spatial.transform import Rotation
    a = np.asarray(axis, float)
    return Rotation.from_rotvec(np.deg2rad(deg) * a / np.linalg.norm(a)).as_matrix()


def ids(role, n):
    return json.loads(SPLIT.read_text())["splits"][role][:n]


def load(sid):
    from deeph_metal.physics.io import load_deeph_structure
    ne = {r["structure_id"]: float(r["n_electrons"]) for r in csv.DictReader(MAN.open())}
    return load_deeph_structure(DFT / sid, symmetrize=True, n_electrons_override=ne[sid])


def convention_check(st, n=200):
    """Two-centre overlaps must be m-diagonal once the bond is along z; this validates order and D."""
    starts = np.cumsum([0] + list(st.counts))
    rng, worst, scale = np.random.default_rng(1), 0.0, 0.0
    keys = [(r, i, j) for r in st.S_R for i in range(st.n_atoms) for j in range(st.n_atoms)]
    done = 0
    for q in rng.permutation(len(keys)):
        r, i, j = keys[q]
        v = st.site_positions[:, j] + st.lattice @ np.array(r, float) - st.site_positions[:, i]
        d = np.linalg.norm(v)
        if d < 1e-6 or d > 6:
            continue
        b = np.asarray(st.S_R[r][starts[i]:starts[i + 1], starts[j]:starts[j + 1]].todense()).real
        u, z = v / d, np.array([0, 0, 1.0])
        ax = np.cross(u, z)
        R = axis_rot(ax, np.rad2deg(np.arccos(np.clip(u @ z, -1, 1)))) if np.linalg.norm(ax) > 1e-9 else np.eye(3)
        t = atom_D(st.ls_per_atom[i], R) @ b @ atom_D(st.ls_per_atom[j], R).T
        mi = np.concatenate([np.arange(-l, l + 1) for l in st.ls_per_atom[i]])
        mj = np.concatenate([np.arange(-l, l + 1) for l in st.ls_per_atom[j]])
        worst, scale = max(worst, np.abs(t[mi[:, None] != mj[None]]).max()), max(scale, np.abs(t).max())
        done += 1
        if done >= n:
            break
    return dict(bonds=done, max_forbidden_overlap=float(worst), max_overlap=float(scale))


def model_and_params(sample, cfg, ckpt=None):
    import jax
    import optax
    from deeph_metal.models.hamiltonian_net import HamiltonianNet
    from deeph_metal.models.train import _build_model_config, load_training_checkpoint
    mc = _build_model_config(cfg, max_orb=sample.max_orb, n_comp=sample.n_comp, geom_dim=int(sample.edge_geom_feats.shape[-1]))
    m = HamiltonianNet(mc)
    p = m.init(jax.random.PRNGKey(0), sample.to_jax_dict())
    if ckpt:
        opt = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adamw(cfg.lr, weight_decay=cfg.weight_decay))
        p = load_training_checkpoint(ckpt, params_template=p, opt_state_template=opt.init(p))["params"]
    return m, p


def rotation_test(st, cfg, ckpt=None):
    from deeph_metal.models.graph_data import build_graph_sample
    orb = 24 if ckpt else None   # trained weights use the padded orbital bucket
    s0 = build_graph_sample(st, max_orb_override=orb)
    m, p = model_and_params(s0, cfg, ckpt)
    f0 = np.asarray(m.apply(p, s0.to_jax_dict()))[..., 0]
    out = []
    for name, R in (("identity", np.eye(3)), ("z90", axis_rot([0, 0, 1], 90)), ("z37", axis_rot([0, 0, 1], 37)), ("tilt111_50", axis_rot([1, 1, 1], 50))):
        s1 = build_graph_sample(rotated_structure(st, R), max_orb_override=orb)
        assert np.array_equal(s0.src_idx, s1.src_idx) and np.array_equal(s0.R_vec, s1.R_vec)
        f1 = np.asarray(m.apply(p, s1.to_jax_dict()))[..., 0]
        D = {ls: atom_D(ls, R) for ls in {tuple(x) for x in st.ls_per_atom}}
        num = den = dt = 0.0
        for e in range(s0.n_edges):
            i, j = int(s0.src_idx[e]), int(s0.dst_idx[e])
            ci, cj = s0.counts[i], s0.counts[j]
            Di, Dj = D[tuple(st.ls_per_atom[i])], D[tuple(st.ls_per_atom[j])]
            want = Di @ f0[e, :ci, :cj] @ Dj.T
            num += ((f1[e, :ci, :cj] - want) ** 2).sum()
            den += (want ** 2).sum()
            dt += ((s1.H_target[e, :ci, :cj, 0] - Di @ s0.H_target[e, :ci, :cj, 0] @ Dj.T) ** 2).sum()
        n = s0.block_mask.sum()
        out.append(dict(rotation=name, violation_rms_eV=float(np.sqrt(num / n)), output_rms_eV=float(np.sqrt(den / n)),
                        relative=float(np.sqrt(num / den)), label_control_rms_eV=float(np.sqrt(dt / n))))
    return out


def overfit(n_train, wall, out, lr):
    """Train on n structures; score train and held-out structures with the same FP64 evaluator and mesh."""
    from deeph_metal.models.graph_data import load_dataset_from_split
    from deeph_metal.models.train import TrainConfig, run_training
    from deeph_metal.physics.evaluator import EvaluationConfig, evaluate_structures
    from deeph_metal.physics.io import load_deeph_structure
    cfg = TrainConfig(task="T36", output_dir=str(out), max_steps=10**6, val_every=10**7, log_every=100, wall_limit_sec=wall, lr=lr, export_preds=True)
    tr, _ = load_dataset_from_split(DFT, SPLIT, "backbone_train", manifest_csv=MAN, max_structures=n_train)
    va, _ = load_dataset_from_split(DFT, SPLIT, "router_dev", manifest_csv=MAN, max_structures=3)
    code, res = run_training(cfg, train_samples=tr, val_samples=tr[:3] + va)
    rows = []
    for grp, ss in (("train", tr[:3]), ("heldout", va)):
        for s in ss:
            f = next((out / "exported_preds" / s.structure_id).glob("hamiltonians_pred.h5"))
            ref = load(s.structure_id)
            pr = load_deeph_structure(f.parent, h_file=str(f), symmetrize=True, n_electrons_override=ref.n_electrons)
            r = evaluate_structures(ref, pr, config=EvaluationConfig(kmesh=(2, 2, 1)))
            nf = r.details.get("near_fermi", {})
            rows.append(dict(group=grp, structure_id=s.structure_id, H_MAE_meV=r.row.get("H_MAE_aligned_meV"), E_W_meV=r.row.get("E_W_meV"),
                             vbm_error_meV=nf.get("vbm_error_meV"), cbm_error_meV=nf.get("cbm_error_meV"), failure=r.row.get("failure_reason")))
    return dict(n_train=n_train, lr=lr, exit_code=code, steps=res.get("global_step"), params=res.get("param_count"), timing=res.get("timing"),
                train_loss_final=res["metrics"].get("train_loss"), rows=rows), cfg


ROTS = {"r0": ([0, 0, 1], 0), "rz37": ([0, 0, 1], 37), "rt50": ([1, 1, 1], 50)}


def pack_prepare(model="model_E"):
    """Same structure in three orientations for the DeepH-pack (e3nn) checkpoint; reads old inputs, writes only bc_v1."""
    import re
    import shutil
    import h5py
    sid = ids("backbone_train", 1)[0]
    src = DFT / sid
    base = ROOT / f"runs/bc_v1/t36/pack_{model}"
    st = load(sid)
    starts_ls = st.ls_per_atom
    for tag, (ax, deg) in ROTS.items():
        R, d = axis_rot(ax, deg), base / "inputs/dft" / tag
        d.mkdir(parents=True, exist_ok=True)
        L = (src / "POSCAR").read_text().splitlines()
        assert float(L[1]) == 1.0 and L[7].strip().lower()[0] in "dc"
        lat = np.array([[float(x) for x in l.split()[:3]] for l in L[2:5]]) @ R.T
        L[2:5] = ["  " + " ".join(f"{x:.15f}" for x in v) for v in lat]
        if L[7].strip().lower()[0] == "c":
            n = st.n_atoms
            L[8:8 + n] = ["  " + " ".join(f"{x:.15f}" for x in R @ np.array([float(x) for x in l.split()[:3]])) for l in L[8:8 + n]]
        (d / "POSCAR").write_text("\n".join(L) + "\n")
        shutil.copyfile(src / "info.json", d / "info.json")
        shutil.copyfile(src / "overlap.h5", d / "overlap.h5")
        with h5py.File(d / "overlap.h5", "r+") as h:
            e, b, sh = h["entries"][:], h["chunk_boundaries"][:], h["chunk_shapes"][:]
            for k, (_, _, _, i, j) in enumerate(h["atom_pairs"][:]):
                blk = e[b[k]:b[k + 1]].reshape(sh[k])
                e[b[k]:b[k + 1]] = (atom_D(starts_ls[i], R) @ blk @ atom_D(starts_ls[j], R).T).ravel()
            h["entries"][...] = e
    t = (ROOT / f"runs/t05_t07_mos2/infer/{model}_K1_s0_shard00of01/infer.toml").read_text()
    t = re.sub(r'inputs_dir = .*', f'inputs_dir = "{base}/inputs"', t)
    t = re.sub(r'outputs_dir = .*', f'outputs_dir = "{base}/outputs"', t)
    t = re.sub(r'dataset_name = .*', 'dataset_name = "bc_v1_rot"', t)
    t = re.sub(r'note = .*', 'note = "bc_v1_t36_rotation"', t)
    t = re.sub(r'batch_size = \d+', 'batch_size = 1', t)
    (base / "infer.toml").write_text(t)
    return dict(structure_id=sid, toml=str(base / "infer.toml"))


def pack_compare(model="model_E"):
    import h5py
    base = ROOT / f"runs/bc_v1/t36/pack_{model}"
    st = load(ids("backbone_train", 1)[0])

    def rd(tag):
        f = sorted(base.glob(f"outputs/*/dft/{tag}/hamiltonian*.h5"))[-1]
        with h5py.File(f) as h:
            e, b, sh = h["entries"][:], h["chunk_boundaries"][:], h["chunk_shapes"][:]
            return {tuple(int(x) for x in p): e[b[k]:b[k + 1]].reshape(sh[k]) for k, p in enumerate(h["atom_pairs"][:])}
    h0, out = rd("r0"), []
    for tag, (ax, deg) in ROTS.items():
        R, h1, num, den, n = axis_rot(ax, deg), rd(tag), 0.0, 0.0, 0
        assert set(h1) == set(h0)
        for q, b0 in h0.items():
            w = atom_D(st.ls_per_atom[q[3]], R) @ b0 @ atom_D(st.ls_per_atom[q[4]], R).T
            num, den, n = num + ((h1[q] - w) ** 2).sum(), den + (w ** 2).sum(), n + w.size
        out.append(dict(rotation=tag, violation_rms_meV=1e3 * float(np.sqrt(num / n)), output_rms_eV=float(np.sqrt(den / n)), relative=float(np.sqrt(num / den))))
    return dict(model=model, rows=out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["rotation", "rotation-trained", "overfit", "pack-prepare", "pack-compare"])
    p.add_argument("--n-train", type=int, default=1)
    p.add_argument("--wall", type=float, default=600)
    p.add_argument("--lr", type=float, default=3e-4)
    a = p.parse_args()
    base = ROOT / "runs/bc_v1/t36"
    t0 = time.time()
    if a.stage == "rotation":
        from deeph_metal.models.train import TrainConfig
        st = load(ids("backbone_train", 1)[0])
        d = dict(convention=convention_check(st), random_init=rotation_test(st, TrainConfig()))
        tag = "rotation"
    elif a.stage == "rotation-trained":
        from deeph_metal.models.train import TrainConfig
        tag = f"rotation_trained_n{a.n_train}"
        d = dict(rows=rotation_test(load(ids("backbone_train", 1)[0]), TrainConfig(), base / f"overfit_n{a.n_train}" / "last.ckpt"))
    elif a.stage.startswith("pack"):
        tag = a.stage.replace("-", "_")
        d = pack_prepare() if a.stage == "pack-prepare" else pack_compare()
    else:
        tag = f"overfit_n{a.n_train}"
        d, cfg = overfit(a.n_train, a.wall, base / tag, a.lr)
        try:
            d["rotation_after_training"] = rotation_test(load(ids("backbone_train", 1)[0]), cfg, base / tag / "last.ckpt")
        except Exception as exc:  # recorded, never silently dropped
            d["rotation_after_training_error"] = repr(exc)
    d["elapsed_sec"] = time.time() - t0
    base.mkdir(parents=True, exist_ok=True)
    (base / f"{tag}.json").write_text(json.dumps(d, indent=1, default=float))
    print(json.dumps(d, indent=1, default=float))


if __name__ == "__main__":
    main()
