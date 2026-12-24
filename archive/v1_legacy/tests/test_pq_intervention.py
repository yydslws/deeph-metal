import numpy as np, pytest
from deeph_metal.propagation.intervene import *
from deeph_metal.propagation.metrics import make_basis, state, five, State
TAU, W = .05, .6
def rh(n, r, s=1.): a = r.normal(size=(n, n)) + 1j * r.normal(size=(n, n)); return s * (a + a.conj().T) / 2
def system(nk=5, n=8, ne=7., seed=1, err=.03, shift=0.):
    r = np.random.default_rng(seed); w = r.uniform(.5, 1.5, nk); S = np.stack([np.eye(n) + .08 * rh(n, r) for _ in range(nk)]); H = np.stack([rh(n, r, .4) for _ in range(nk)]); D = np.stack([rh(n, r, err) for _ in range(nk)])
    b = make_basis(S, w, ne, np.repeat([0, 1], n // 2), np.tile([0, 1, 1, 1], n // 4)); return b, state(H, b, TAU), state(H + D + shift * S, b, TAU)
KEY = ("E_W", "E_occ", "E_sub", "E_pop", "E_DOS")
def ortho(levels, ne, nk=1, w=None):
    n = len(levels[0]); return make_basis(np.eye(n)[None].repeat(nk, 0), np.ones(nk) if w is None else w, ne, np.zeros(n, int), np.zeros(n, int)), np.stack([np.diag(np.array(l, float)) for l in levels]).astype(complex)
def test_blocks_partition_and_keep_all_matches_original():
    b, R, P = system(); f = frame(R, P, b, W); s = sum(f.keep([x]) for x in BLOCKS); assert np.linalg.norm(s - f.A) <= 1e-10 * np.linalg.norm(f.A) and f.herm_err <= 1e-10
    q, o = full(f, f.A, window=W), five(R, P, b, window=W); assert q["ne_err"] <= 1e-8
    for k in KEY: assert abs(q[k] - o[k]) < 1e-8 * max(1, abs(o[k])), k
    assert abs(sum(f.norm2(f.keep([x])) for x in BLOCKS) - f.norm2(f.A)) < 1e-12
def test_full_repair_floor():
    b, R, P = system(); f = frame(R, P, b, W); q = full(f, 0 * f.A, window=W); assert q["E_occ"] < 1e-9 and q["E_W"] < 1e-7 and q["E_pop"] < 1e-9 and q["E_DOS"] < 1e-8 and q["E_sub"] < 1e-12
def test_fast_equals_full():
    b, R, P = system(); f = frame(R, P, b, W)
    for k in COMBOS: a, c = fast(f, f.keep(k), window=W), full(f, f.keep(k), window=W); assert abs(a["E_occ"] - c["E_occ"]) < 1e-10 and abs(a["E_W"] - c["E_W"]) < 1e-8
def test_global_shift_gives_same_interventions():
    a, c = (system(shift=s) for s in (0., .37)); fa, fc = frame(a[1], a[2], a[0], W), frame(c[1], c[2], c[0], W); assert abs(fc.c - fa.c - .37) < 1e-10
    for k in COMBOS: assert abs(fast(fa, fa.keep(k))["E_occ"] - fast(fc, fc.keep(k))["E_occ"]) < 1e-10
def test_shapley_sums_to_total():
    b, R, P = system(); f = frame(R, P, b, W); E = {k: fast(f, f.keep(k))["E_occ"] for k in COMBOS}; assert abs(sum(shapley(E).values()) - (E[BLOCKS] - E[()])) < 1e-14
def test_two_level_mixing():   # levels -0.1 (P) and 1.0 (Q): only PQ is non-zero, analytic mixing angle
    b, H = ortho([[-.1, 1.]], 1.); R = state(H, b, 1e-3); D = np.zeros((1, 2, 2), complex); D[0, 0, 1] = D[0, 1, 0] = .2; g = R.mu; f = frame(R, state(H + D, b, 1e-3), b, .25)
    assert f.p.tolist() == [[True, False]] and f.norm2(f.keep(["PP"])) < 1e-25 and f.norm2(f.keep(["QQ"])) < 1e-25; b2, H2 = ortho([[-.1, 1.]], 1.)
    th = .5 * np.arctan2(2 * .2, 1.1); e, U = np.linalg.eigh(H[0] + D[0]); assert abs(abs(U[1, 0]) - np.sin(th)) < 1e-12
    q = fast(f, f.A); fp = 1 / (1 + np.exp((e - (q["mu_shift_meV"] / 1e3 + g)) / 1e-3)); F = (U * fp) @ U.conj().T; F0 = np.diag(1 / (1 + np.exp((np.array([-.1, 1.]) - g) / 1e-3))); assert abs(q["E_occ"] - np.linalg.norm(F - F0) / np.sqrt(2)) < 1e-9; assert fast(f, f.keep(["PP", "QQ"]))["E_occ"] < 1e-12
def test_empty_P_and_empty_Q():
    b, R, P = system(); f0, f1 = frame(R, P, b, 0.), frame(R, P, b, 99.); assert not f0.p.any() and f1.p.all()
    assert f0.norm2(f0.keep(["PQ"])) == 0 == f0.norm2(f0.keep(["PP"])) and f1.norm2(f1.keep(["PQ"])) == 0; assert np.isnan(full(f0, f0.A, window=0.)["E_W"]) and np.isfinite(full(f0, f0.A, window=0.)["E_occ"]); assert random_injection(f0, "PQ", .1, np.random.default_rng(0)) is None
def test_degenerate_multiplet_rotation_and_whole_cluster():
    b, H = ortho([[-1, .25 - 1e-9, .25 + 1e-9, 1]], 4.); r = np.random.default_rng(3); D = rh(4, r, .05)[None]; R = state(H - 0 * H, b, TAU); mu = R.mu; w = .25 - mu if mu < .25 else .25; f = frame(R, state(H + D, b, TAU), b, w); assert f.p[0, 1] == f.p[0, 2]
    Q = np.linalg.qr(r.normal(size=(2, 2)) + 1j * r.normal(size=(2, 2)))[0]; U = R.U.copy(); U[0][:, 1:3] = U[0][:, 1:3] @ Q; g = frame(State(R.A, R.e, U, R.mu, TAU), state(H + D, b, TAU), b, w)
    for k in COMBOS: assert abs(fast(f, f.keep(k))["E_occ"] - fast(g, g.keep(k))["E_occ"]) < 1e-8   # splitting inside the pair is 2e-9 eV
def test_cross_k_transfer_uses_one_mu():
    b, H = ortho([[-.05, 1], [.05, 1]], 1., 2); D = np.zeros((2, 2, 2), complex); D[0, 0, 0], D[1, 0, 0] = .1, -.1; f = frame(state(H, b, .01), state(H + D, b, .01), b, .25); q = full(f, f.A); e, U, mu = __import__("deeph_metal.propagation.intervene", fromlist=["x"])._spectrum(f, f.A)
    n = 1 / (1 + np.exp(e / .01)); assert q["ne_err"] < 1e-8 and n[0].sum() < .01 and n[1].sum() > .99 and q["E_occ"] > .5
def test_random_repair_budget_and_hermiticity():
    b, R, P = system(); f = frame(R, P, b, W); B = f.norm2(f.keep(["PQ"])); r = np.random.default_rng(0)
    for _ in range(5):
        K = random_repair(f, B, r); assert abs(f.norm2(f.A - K) / B - 1) < 1e-10 and np.abs(K - np.swapaxes(K.conj(), 1, 2)).max() < 1e-15
    assert f.norm2(random_repair(f, f.norm2(f.A) * 1.0001, r)) == 0
def test_pq_parts_partition():
    b, R, P = system(); f = frame(R, P, b, W); m = [x for _, x in pq_parts(f)]; assert (np.sum(m, 0) == f.mask("PQ")).all()
def test_mu_gauge_same_PQ_repair():
    b, R, P = system(shift=.2); f, g = frame(R, P, b, W), frame(R, P, b, W, "mu"); assert abs(fast(g, g.A)["mu_shift_meV"]) < 1e-6
    for k in (BLOCKS, ("PP", "QQ")): assert abs(fast(f, f.keep(k))["E_occ"] - fast(g, g.keep(k))["E_occ"]) < 1e-10
    assert abs(fast(f, f.keep(["PQ", "QQ"]))["E_occ"] - fast(g, g.keep(["PQ", "QQ"]))["E_occ"]) > 1e-9
