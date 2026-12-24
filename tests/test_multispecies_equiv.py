"""Symmetry gates of the multi-species model with every screening mode. Synthetic matrices; DFT checks need V2_PILOT."""
import functools
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch"); pytest.importorskip("e3nn")
from scipy.spatial.transform import Rotation  # noqa: E402

from deeph_metal.equiv.blocks import Blocks, collate, graph, orbital_rotation  # noqa: E402
from deeph_metal.equiv.lindhard import E2, MODES, ScreeningHead, kernel, lindhard_pi, project, self_energy, solve_charges  # noqa: E402
from deeph_metal.io.openmx import NUMBER, cutoff, finish, orbital_ls, read_dir, read_h5, write_h5  # noqa: E402

needs_net = pytest.mark.skipif("DEEPHE3_PATH" not in os.environ, reason="DEEPHE3_PATH not set")
PILOT = Path(os.environ.get("V2_PILOT", "/nonexistent"))
MID = "8x0e+6x1o+4x2e+2x3o+2x4e"


def make(el, cell, frac, seed=0, scale=1.0):
    """Random Hermitian S, H0, H on the overlap graph of a real geometry."""
    cell, pos = np.array(cell, float), np.array(frac) @ np.array(cell, float); rc = np.array([cutoff(e) for e in el]) * scale; n = [int(np.ceil(2 * rc.max() * x)) for x in np.linalg.norm(np.linalg.inv(cell).T, axis=1)]
    R = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in n], indexing="ij"), -1).reshape(-1, 3); pairs = []
    for i in range(len(el)):
        for j in range(len(el)): d = np.linalg.norm(pos[j] + R @ cell - pos[i], axis=1); pairs += [(*r, i, j) for r in R[d < rc[i] + rc[j]].tolist()]
    ap = np.array(pairs); ap = ap[np.lexsort(ap.T[::-1])]; ls = {e: orbital_ls(e) for e in set(el)}; no = np.array([sum(2 * l + 1 for l in ls[e]) for e in el]); sh = np.stack([no[ap[:, 3]], no[ap[:, 4]]], 1)
    s = finish(dict(name="x", el=list(el), ls=ls, cell=cell, pos=pos, no=no, pairs=ap, ptr=np.concatenate([[0], np.cumsum(sh.prod(1))]))); r = np.random.default_rng(seed); dist = np.linalg.norm(s["vec"], axis=1)
    for m, amp in (("S", .3), ("H0", 5.0), ("H", 5.0)):
        x = [amp * np.exp(-dist[e]) * r.normal(size=sh[e]) for e in range(len(ap))]; s[m] = np.concatenate([((x[e] + x[s["rev"][e]].T) / 2).ravel() for e in range(len(ap))])
    return s


def rotate(s, R):
    D = {e: orbital_rotation(l, R).numpy() for e, l in s["ls"].items()}; t = dict(s, cell=s["cell"] @ R.T, pos=s["pos"] @ R.T); t["vec"] = s["vec"] @ R.T
    for m in ("S", "H0", "H"): t[m] = rot_flat(s, s[m], D)
    return t


def rot_flat(s, x, D):
    out = []
    for e, (i, j) in enumerate(s["pairs"][:, 3:]): B = np.asarray(x[s["ptr"][e]:s["ptr"][e + 1]], float).reshape(s["no"][i], s["no"][j]); out.append((D[s["el"][i]] @ B @ D[s["el"][j]].T).ravel())
    return np.concatenate(out)


ALCU = make(["Al", "Cu", "Al", "Cu"], np.array([[4.1, .1, 0], [.1, 4.0, .2], [0, .2, 5.6]]), [[0, 0, 0], [.52, .49, .26], [.02, .03, .51], [.47, .53, .74]], scale=.75)
CVS = make(["Cs", "V", "V", "Sb"], np.array([[5.5, 0, 0], [-2.7, 4.8, .1], [0, .1, 7.3]]), [[0, 0, .02], [.5, 0, .5], [.03, .5, .48], [.33, .67, .75]], scale=.55)
CASES = dict(AlCu=ALCU, CsVSb=CVS); ROT = [Rotation.random(random_state=i).as_matrix() for i in range(3)]; OPS = {"rot0": ROT[0], "rot1": ROT[1], "inversion": -np.eye(3), "improper": -ROT[2], "mirror": np.diag([1., 1, -1])}
rel = lambda a, b: float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)) / np.linalg.norm(np.asarray(b, float)))


@functools.lru_cache(maxsize=None)
def cached(name, mode, dtype): return build(CASES[name], mode)


def build(s, mode="lindhard", prior="h0", seed=0, **k):
    from deeph_metal.equiv.model import MetalDeepHE3
    torch.manual_seed(seed); om = {NUMBER[e]: l for e, l in s["ls"].items()}; net = MetalDeepHE3(om, 7.5, mid=MID, blocks=k.pop("blocks", 2), num_basis=16, n_scalar=8, prior=prior, lr_mode=mode, **k)
    g = graph(s, net.map, NUMBER); net.fit_normaliser([collate([g])])
    if net.head is not None:  # move the head away from its zero start so that charges, u, k_TF, k_F and alpha all matter
        with torch.no_grad():
            for m in (net.head.node[-1], net.head.glob[-1]): m.weight.normal_(0, .5)
            net.head.alpha.normal_(0, .5)
    return net.eval()


@pytest.fixture(params=["f64", "f32"])
def dtype(request):
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.float64 if request.param == "f64" else torch.float32); yield request.param; torch.set_default_dtype(old)


@pytest.mark.parametrize("name", CASES)
def test_blocks_orthogonal_roundtrip(name):
    s = CASES[name]; m = Blocks({NUMBER[e]: l for e, l in s["ls"].items()}); b = collate([graph(s, m, NUMBER)])
    for C in m.C: assert (C.T @ C - torch.eye(C.shape[1], dtype=C.dtype)).abs().max() < 1e-12
    assert rel(m.to_flat(m.to_irreps(b["H"], b), b), s["H"]) < 1e-13; assert (b["H"][b["tperm"]] - b["H"]).abs().max() < 1e-13


@needs_net
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("name", CASES)
def test_o3_covariance(name, op, dtype):
    """The full model under proper rotations, inversion, mirror and improper rotations, for all four screening modes."""
    s = CASES[name]; t = rotate(s, OPS[op]); D = {e: orbital_rotation(l, OPS[op]).numpy() for e, l in s["ls"].items()}
    for mode in MODES:
        net = cached(name, mode, dtype); f = lambda q: net(collate([graph(q, net.map, NUMBER)]), True); (P, u), (Q, v) = f(s), f(t); P, Q = P.detach().numpy(), Q.detach().numpy(); assert rel(P, s["H0"]) > 1e-3
        e = rel(Q - t["H0"], rot_flat(s, P - s["H0"], D)); full = rel(Q, rot_flat(s, P, D)); print(name, op, mode, dtype, f"correction {e:.1e} full {full:.1e}"); assert full < (1e-10 if dtype == "f64" else 1e-5); assert e < (1e-10 if dtype == "f64" else 2e-5)
        if mode != "none":  # charges and the non-local potential are invariant, and large enough to be tested
            q, phi = (x[k].detach().numpy() for k in ("q", "phi") for x in (u,)); assert np.abs(q).max() > 1e-2 and np.abs(phi).max() > 1e-4; tol = 1e-9 if dtype == "f64" else 2e-3; assert rel(v["q"].detach(), q) < tol and rel(v["phi"].detach(), phi) < tol, (rel(v["q"].detach(), q), rel(v["phi"].detach(), phi))


@needs_net
@pytest.mark.parametrize("prior", ["spline2c", "none"])
def test_o3_covariance_priors(prior, dtype):
    s = ALCU; t = rotate(s, OPS["improper"]); D = {e: orbital_rotation(l, OPS["improper"]).numpy() for e, l in s["ls"].items()}; net = build(s, "lindhard", prior); f = lambda q: net(collate([graph(q, net.map, NUMBER)])).detach().numpy()
    assert rel(f(t), rot_flat(s, f(s), D)) < (1e-10 if dtype == "f64" else 1e-5)


@pytest.mark.parametrize("name", CASES)
def test_gauge_covariance_of_projection(name):
    """Phi -> Phi + c must give exactly H -> H + c S for arbitrary shell factors."""
    s = CASES[name]; m = Blocks({NUMBER[e]: l for e, l in s["ls"].items()}); b = collate([graph(s, m, NUMBER)] * 2); r = torch.Generator().manual_seed(1); phi = torch.randn(b["natoms"], dtype=torch.float64, generator=r)
    al = 1 + torch.tanh(torch.randn(m.nz, m.lmax_orb + 1, dtype=torch.float64, generator=r)); i, j = b["edge_index"][:, b["eflat"]]; ar, ac = al[b["x"][i], b["lrow"]], al[b["x"][j], b["lcol"]]
    d = project(phi + 0.731, ar, ac, b["S"], b) - project(phi, ar, ac, b["S"], b); assert (d - 0.731 * b["S"]).norm() / b["S"].norm() < 1e-13
    naive = lambda p: 0.5 * (ar * p[i] + ac * p[j]) * b["S"]; assert ((naive(phi + 0.731) - naive(phi)) - 0.731 * b["S"]).norm() / b["S"].norm() > 1e-2  # the unsplit formula fails


@needs_net
def test_hermitian_translation_permutation_batch(dtype):
    s = ALCU; net = build(s); tol = 1e-11 if dtype == "f64" else 2e-5; f = lambda *q: net(collate([graph(x, net.map, NUMBER) for x in q])).detach().numpy(); P = f(s); b = collate([graph(s, net.map, NUMBER)]); assert np.abs(P - P[b["tperm"]]).max() < 1e-5 * (dtype == "f32") + 1e-12
    assert rel(f(CVS_like(s), s)[-len(P):], P) < tol; t = dict(s, pos=s["pos"] + np.array([.3, -.7, 1.1])); assert rel(f(t), P) < tol
    p = np.array([2, 0, 3, 1]); inv = np.argsort(p); q = s["pairs"].copy(); q[:, 3:] = inv[q[:, 3:]]; u = finish(dict(s, el=[s["el"][k] for k in p], pos=s["pos"][p], no=s["no"][p], pairs=q)); assert rel(f(u), P) < tol


def CVS_like(s): return make(["Cu", "Al"], np.eye(3) * 3.4, [[0, 0, 0], [.5, .5, .5]], 3, .75)


@needs_net
def test_short_range_branch_is_local_and_size_consistent():
    """Doubling a crystal must not change the blocks; the upstream cell-wide norm fails only when the copies differ."""
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.float64)
    try:
        el, c, x = ["Al", "Cu"], np.diag([2.9, 2.9, 9.0]), np.array([[0, 0, 0], [.5, .5, .16]]); N = 6; big = lambda dz: make(el * N, np.diag([2.9, 2.9, 9.0 * N]), np.concatenate([(x + [0, 0, k]) / [1, 1, N] for k in range(N)]) + np.eye(2 * N, 3, 2) * 0 + np.array([[0, 0, dz * (k == N)] for k in range(2 * N)]), 0, .6)
        a, b = big(0.0), big(0.004); assert np.array_equal(a["pairs"], b["pairs"]); far = [e for e, (rx, ry, rz, i, j) in enumerate(a["pairs"]) if i < 2 and j < 2 and rz == 0]
        for scope, local in (("atom", True), ("cell", False)):
            net = build(a, "none", "none", blocks=1, norm_scope=scope); f = lambda q: net(collate([graph(q, net.map, NUMBER)])).detach().numpy(); d = f(a) - f(b); m = max(np.abs(d[a["ptr"][e]:a["ptr"][e + 1]]).max() for e in far); print(scope, m); assert (m < 1e-12) == local
    finally: torch.set_default_dtype(old)


def test_lindhard_limits_and_kernel():
    x = torch.logspace(-3, 2, 400, dtype=torch.float64); p = lindhard_pi(x); assert abs(float(p[0]) - 1) < 1e-3 and (p > 0).all() and abs(float(p[-1] * 3 * x[-1] ** 2) - 1) < 1e-2; assert abs(float(lindhard_pi(torch.tensor(1.0, dtype=torch.float64))) - .5) < 1e-3
    q = torch.tensor(1.0, dtype=torch.float64, requires_grad=True); assert torch.isfinite(torch.autograd.grad(lindhard_pi(q), q)[0])
    g = torch.Generator().manual_seed(0); cell = torch.eye(3, dtype=torch.float64) * 12 + torch.randn(3, 3, dtype=torch.float64, generator=g) * .4; pos = torch.rand(20, 3, dtype=torch.float64, generator=g) @ cell; sig = torch.full((20,), .9, dtype=torch.float64); kt, kf = torch.tensor(1.9, dtype=torch.float64), torch.tensor(1.5, dtype=torch.float64)
    J = {m: kernel(pos, cell, sig, m, kt, kf) for m in MODES[1:]}; chi = torch.randn(20, dtype=torch.float64, generator=g)
    for m, K in J.items():
        assert torch.linalg.eigvalsh(K).min() > -1e-9; js = self_energy(sig, m, kt, kf); qv, phi = solve_charges(K, chi, torch.full((20,), 6., dtype=torch.float64), js); assert abs(float(qv.sum())) < 1e-12; r = chi + (6 + js) * qv + phi; assert float((r - r.mean()).abs().max()) < 1e-10  # equalised electronegativity
    big = kernel(pos, cell, sig, "coulomb_qeq", kt, kf, 11.0); assert (big - J["coulomb_qeq"]).abs().max() < 1e-4 * big.abs().max()  # G cut-off converged


def test_friedel_oscillation():
    """Beyond 6 Angstrom only the Lindhard kernel oscillates, with wavenumber 2 k_F; a 0.9 Angstrom smearing would erase it."""
    L, kf = 36.0, 1.36; cell = torch.eye(3, dtype=torch.float64) * L; d = torch.tensor([1, .37, .21], dtype=torch.float64); r = torch.arange(4., 17., .1, dtype=torch.float64); pos = torch.cat([torch.zeros(1, 3, dtype=torch.float64), r[:, None] * d / d.norm()])
    f = lambda m, sig: kernel(pos, cell, torch.full((len(pos),), sig, dtype=torch.float64), m, torch.tensor(2.0, dtype=torch.float64), torch.tensor(kf, dtype=torch.float64), gmax=7.0)[0, 1:]; w = r > 6
    v = f("lindhard", .4); amp = float(v[w].std()); assert amp > 10 * float(f("yukawa_tf", .4)[w].std()); assert float(f("lindhard", .9)[w].std()) < amp / 3
    k = torch.linspace(1.5, 4.5, 301, dtype=torch.float64); x = (v * r ** 3)[w]; x = (x - x.mean()) * torch.hann_window(len(x), dtype=x.dtype); p = ((torch.cos(k[:, None] * r[w]) @ x) ** 2 + (torch.sin(k[:, None] * r[w]) @ x) ** 2); print("k/2k_F", float(k[p.argmax()]) / (2 * kf)); assert abs(float(k[p.argmax()]) / (2 * kf) - 1) < .08


@pytest.mark.skipif(not (PILOT / "p_AlCu_0" / "hamiltonian_0.h5").exists(), reason="V2_PILOT not set")
@pytest.mark.parametrize("a", ["p_AlCu_0", "p_CVS_0"])
def test_openmx_rotated_pair(a, tmp_path):
    """Physical check of orbital order and signs for every species: OpenMX on a rigidly rotated crystal."""
    s, t = read_dir(PILOT / a), read_dir(PILOT / (a + "_rot")); R = np.linalg.lstsq(s["cell"], t["cell"], rcond=None)[0].T; assert np.allclose(R @ R.T, np.eye(3), atol=1e-7); D = {e: orbital_rotation(l, R).numpy() for e, l in s["ls"].items()}; ix = {tuple(q): k for k, q in enumerate(t["pairs"].tolist())}
    keep = [(e, ix[tuple(q)]) for e, q in enumerate(s["pairs"].tolist()) if tuple(q) in ix]; assert len(keep) > .97 * len(s["pairs"])
    for m, tol in (("S", 1e-4), ("H0", 5e-3), ("H", 5e-3)):
        x = rot_flat(s, s[m], D); err = np.concatenate([x[s["ptr"][e]:s["ptr"][e + 1]] - t[m][t["ptr"][k]:t["ptr"][k + 1]] for e, k in keep]); print(a, m, "mean %.2e max %.2e" % (np.abs(err).mean(), np.abs(err).max())); assert np.abs(err).mean() < tol
    sh = np.stack([s["no"][s["pairs"][:, 3]], s["no"][s["pairs"][:, 4]]], 1); write_h5(tmp_path / "h.h5", s["pairs"], sh, s["H"]); assert np.array_equal(read_h5(tmp_path / "h.h5")[3], s["H"])


def test_lindhard_small_x_branch_is_continuous():
    for g in (0.0, 0.015, 0.1):
        x = torch.tensor([.999e-3, 1.001e-3], dtype=torch.float64); a, b = lindhard_pi(x, g); assert abs(float(a - b)) < 1e-8
        lim = float(lindhard_pi(torch.tensor(0.0, dtype=torch.float64), g)); assert abs(lim - (.5 + .5 / (1 + g ** 2))) < 1e-14
    y = torch.logspace(-9, -3.1, 50, dtype=torch.float64, requires_grad=True); assert torch.isfinite(torch.autograd.grad(lindhard_pi(y).sum(), y)[0]).all()


def test_self_energy_subtraction():
    """One Gaussian charge per cubic cell: what remains of J_ii is the interaction with its images and the neutralising background."""
    D = torch.float64; L, sig = 9.0, torch.tensor([.5], dtype=D); cell, pos = torch.eye(3, dtype=D) * L, torch.zeros(1, 3, dtype=D); kt, kf = torch.tensor(1.9, dtype=D), torch.tensor(1.5, dtype=D)
    f = lambda m, k=kt: float(kernel(pos, cell, sig, m, k, kf, 14.0)[0, 0] - self_energy(sig, m, k, kf, 14.0)[0]); assert abs(float(self_energy(sig, "coulomb_qeq", gmax=14.0)[0]) - E2 / (.5 * np.pi ** .5)) < 1e-9
    assert abs(f("coulomb_qeq") - E2 * (-2.8372974795 / L + 4 * np.pi * .25 / L ** 3)) < 1e-6  # Madelung constant of the simple cubic lattice plus the finite-width term
    k = .5; R = np.stack(np.meshgrid(*[np.arange(-9, 10)] * 3, indexing="ij"), -1).reshape(-1, 3); r = L * np.linalg.norm(R[(R != 0).any(1)], axis=1); ref = E2 * (np.exp(-k * r) / r).sum() * np.exp(k ** 2 * .25) - 4 * np.pi * E2 / (k ** 2 * L ** 3)
    assert abs(f("yukawa_tf", torch.tensor(k, dtype=D)) - ref) < 1e-5; assert all(abs(f(m)) < .1 * float(self_energy(sig, m, kt, kf, 14.0)[0]) for m in MODES[2:])


@pytest.mark.parametrize("mode", MODES[1:])
def test_every_head_parameter_has_a_gradient_at_the_start(mode):
    s = ALCU; m = Blocks({NUMBER[e]: l for e, l in s["ls"].items()}); b = collate([graph(s, m, NUMBER)]); torch.manual_seed(0); h = ScreeningHead(8, m.nz, m.lmax_orb, mode); H, info = h(torch.randn(b["natoms"], 8), b)
    assert float(info["q"].abs().max()) < .05 and float(H.abs().max()) < .2; (H * torch.randn(len(H), dtype=H.dtype)).sum().backward(); used = dict(h.named_parameters())
    for n, q in used.items():
        if n.startswith("glob") and (mode == "coulomb_qeq" or not n.startswith("glob.2")): continue  # k_TF and k_F do not enter the bare kernel; the first global layer follows the zero start of the last
        assert float(q.grad.abs().max()) > 0, n


def test_pack_roundtrip(tmp_path):
    import json
    from deeph_metal.io import openmx as M
    s = CVS; d = tmp_path / "dft" / "a_0"; d.mkdir(parents=True); sh = np.stack([s["no"][s["pairs"][:, 3]], s["no"][s["pairs"][:, 4]]], 1); n = [s["el"].count(e) for e in dict.fromkeys(s["el"])]
    for m, f in M.FILES.items(): write_h5(d / f, s["pairs"], sh, s[m])
    (d / "POSCAR").write_text("\n".join(["x", "1.0", *[" ".join(map(repr, map(float, v))) for v in s["cell"]], " ".join(dict.fromkeys(s["el"])), " ".join(map(str, n)), "Cartesian", *[" ".join(map(repr, map(float, v))) for v in s["pos"]]]))
    (tmp_path / "status").mkdir(); (tmp_path / "status" / "a_0").write_text("a_0 0 0 0 0 1 1 20 n <DFT> NormRD = 0.000001 Criterion = 0.0000001\n"); (tmp_path / "structures.json").write_text(json.dumps([dict(sid="a_0", split="test", group="g"), dict(sid="a_1", split="test", group="g")]))
    info = M.pack(tmp_path, "test", tmp_path / "p.pt"); assert info == dict(split="test", n=1, missing=["a_1"]); t = M.load_pack(tmp_path / "p.pt")[0]; assert np.array_equal(t["ptr"], s["ptr"]) and np.allclose(t["vec"], s["vec"])
    for m in ("S", "H0", "H"): assert np.array_equal(t[m], s[m].astype(np.float32))
