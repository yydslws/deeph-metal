import numpy as np, pytest
from deeph_metal.physics.observables import *

TAU = 0.05
rng = np.random.default_rng(0)
def rh(n, s=1.0, r=rng):
    a = r.normal(size=(n, n)) + 1j * r.normal(size=(n, n)); return s * (a + a.conj().T) / 2
def system(nk=5, n=8, ne=7.0, seed=1, scale=.4):
    r = np.random.default_rng(seed); w = r.uniform(.5, 1.5, nk); S = np.stack([np.eye(n) + .08 * rh(n, r=r) for _ in range(nk)])
    b = make_basis(S, w, ne, np.repeat([0, 1], n // 2), np.tile([0, 1, 1, 1], n // 4)); return b, S, np.stack([rh(n, scale, r) for _ in range(nk)])
KEYS = ("E_W", "E_occ", "E_sub", "E_pop", "E_pop_shell", "E_DOS")
def close0(r, tol=1e-9): return all(abs(r[k]) < tol * (1e3 if k == "E_W" else 1) for k in KEYS if np.isfinite(r[k]))

def test_identity_zero():
    b, S, H = system(); s = state(H, b, TAU); assert close0(five(s, s, b, window=.6)); assert five(s, s, b)["pop_sum_err"] < 1e-9
def test_global_shift_invariant():
    b, S, H = system(); r = five(state(H, b, TAU), state(H + .37 * S, b, TAU), b, window=.6); assert close0(r); assert abs(r["mu_shift_meV"] - 370) < 1e-6
def test_basis_rotation_invariant():
    b, S, H = system(); H2 = H + .02 * np.stack([rh(8) for _ in range(5)]); r = five(state(H, b, TAU), state(H2, b, TAU), b, window=.6)
    V = np.linalg.qr(rng.normal(size=(8, 8)))[0]; V = np.where(np.repeat([0, 1], 4)[:, None] == np.repeat([0, 1], 4)[None], V, 0); V = np.linalg.svd(V)[0] @ np.linalg.svd(V)[2]
    f = lambda M: V.T @ M @ V; b2 = make_basis(f(S), b.w, b.ne, b.atom, b.shell); q = five(state(f(H), b2, TAU), state(f(H2), b2, TAU), b2, window=.6)
    for k in ("E_W", "E_occ", "E_sub", "E_DOS"): assert abs(r[k] - q[k]) < 1e-8 * max(1, abs(r[k])), k
def test_atom_population_invariant_under_onsite_rotation():
    b, S, H = system(); s = state(H, b, TAU); Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]; V = np.eye(8); V[1:4, 1:4] = Q; V[5:8, 5:8] = Q
    b2 = make_basis(V.T @ S @ V, b.w, b.ne, b.atom, b.shell); s2 = state(V.T @ H @ V, b2, TAU); i = b.atom * 8 + b.shell
    assert np.allclose(np.bincount(i, populations(s, b)), np.bincount(i, populations(s2, b2)), atol=1e-9)
def ortho(levels, ne, nk=1):
    n = len(levels); b = make_basis(np.eye(n)[None].repeat(nk, 0), np.ones(nk), ne, np.zeros(n, int), np.zeros(n, int)); return b, np.diag(np.array(levels, float))[None].repeat(nk, 0).astype(complex)
def test_deep_splitting_moves_energy_not_occupation():
    b, H = ortho([-3, -3, -.0, 3], 5.0); P = H.copy(); P[0, 0, 0] -= .2; P[0, 1, 1] += .2; r = five(state(H, b, TAU), state(P, b, TAU), b, window=4.0)
    assert r["E_W"] > 90 and r["E_occ"] < 1e-9
def test_cross_fermi_mixing_moves_occupation():
    b, H = ortho([-.1, .1], 2.0); P = H.copy(); P[0, 0, 1] = P[0, 1, 0] = .1; r = five(state(H, b, TAU), state(P, b, TAU), b); assert r["E_occ"] > .2
def test_exact_degenerate_rotation():
    b, H = ortho([-1, 0, 0, 1], 4.0); s = state(H, b, TAU); U = s.U.copy(); c, d = np.cos(.7), np.sin(.7); U[0][:, 1:3] = U[0][:, 1:3] @ np.array([[c, -d], [d, c]]); t = State(s.A, s.e, U, s.mu, TAU)
    r = five(s, t, b); assert close0(r); D = rh(4)[None]; assert abs(components(s, D, b)["R_PP_intra"] - components(t, D, b)["R_PP_intra"]) < 1e-9
def test_one_sided_empty_window():
    b, H = ortho([-1, -.1, .1, 1], 4.0); P = H.copy(); P[0, 1, 1] = -.8; P[0, 2, 2] = .8; r = five(state(H, b, TAU), state(P, b, TAU), b)
    assert r["valid_energy"] and r["E_W"] > 500 and abs(r["E_sub"] - 1) < 1e-12; q = five(state(P, b, TAU), state(H, b, TAU), b); assert not q["valid_energy"] and np.isnan(q["E_W"]) and q["valid_occ"] and abs(q["E_sub"] - 1) < 1e-12
    z = five(state(P, b, TAU), state(P, b, TAU), b); assert not z["valid_sub"]
def test_occ_equals_dense_norm_and_components_add():
    b, S, H = system(); s, t = state(H, b, TAU), state(H + .05 * np.stack([rh(8) for _ in range(5)]), b, TAU); d = t.F - s.F
    assert abs(five(s, t, b)["E_occ"] - np.sqrt((b.w * (np.abs(d) ** 2).sum((1, 2))).sum() / 8)) < 1e-10
    D, _ = residual(s, t, b); c = components(s, D, b, window=.6); assert abs(c["R_all"] ** 2 - c["R_PP"] ** 2 - c["R_PQ"] ** 2 - c["R_QQ"] ** 2) < 1e-6 * c["R_all"] ** 2
def test_response_is_first_order_limit():
    b, S, H = system(); s = state(H, b, TAU); D = b.X @ np.stack([rh(8) for _ in range(5)]) @ b.X; err = []
    for a in (1e-3, 5e-4):
        t = solve(s.A + a * D, b, TAU); ex = five(s, t, b)["E_occ"]; rs = response(s, a * D, b)["value"]; err.append(abs(rs / ex - 1))
    assert err[1] < 5e-3 and err[1] < .7 * err[0]
    assert response(s, .3 * np.eye(8)[None].repeat(5, 0), b)["value"] < 1e-10
def test_dos_window_and_grid():
    b, S, H = system(); s = state(H, b, TAU); g = np.arange(-3, 3, .002); assert abs(np.trapezoid(dos(s.e, b.w, g, .05), g) - 16) < 1e-6
