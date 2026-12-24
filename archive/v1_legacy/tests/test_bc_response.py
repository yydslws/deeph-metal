"""T30 numerical acceptance for the truth-free pair response scores."""
import numpy as np
import pytest
import scipy.linalg as la

from deeph_metal.physics.pair_response import SCORE_NAMES, score_orthogonal_pair, score_realspace_pair
from deeph_metal.physics.spectral import compute_route_b_response, generate_kmesh, solve_fermi_level

TAU = 0.05


def herm(rng, n, scale=1.0):
    x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return scale * 0.5 * (x + x.conj().T)


def metal(seed=0, nk=4, n=12, eps=2e-3):
    rng = np.random.default_rng(seed)
    a = [herm(rng, n, 0.15) for _ in range(nk)]
    b = [x + herm(rng, n, eps) for x in a]
    w = rng.uniform(0.5, 1.5, nk)
    return a, b, w / w.sum()


def close(r, s, rtol=1e-7, atol=1e-11, names=SCORE_NAMES):
    for k in names:
        assert r[k] == pytest.approx(s[k], rel=rtol, abs=atol), k


def test_identical_predictions_give_zero():
    a, _, w = metal()
    r = score_orthogonal_pair(a, a, w, 12.0)
    for k in SCORE_NAMES:
        assert abs(r[k]) <= 1e-9 if k != "U_exact" else abs(r[k]) <= 1e-7


def test_independent_gauge_shifts_do_not_change_scores():
    a, b, w = metal(1)
    I = np.eye(12)
    r = score_orthogonal_pair(a, b, w, 11.0)
    s = score_orthogonal_pair([x + 3.7 * I for x in a], [x - 5.1 * I for x in b], w, 11.0)
    close(r, s, atol=1e-9)


def test_model_swap_symmetry():
    a, b, w = metal(2)
    r, s = score_orthogonal_pair(a, b, w, 10.0), score_orthogonal_pair(b, a, w, 10.0)
    close(r, s, names=("U_resp", "U_nodmu", "U_kmu", "U_exact", "D_orth_meV", "D_band_meV"))
    assert r["U_resp_a"] == pytest.approx(s["U_resp_b"], rel=1e-9)


def test_matches_existing_route_b_kernel_and_conserves_electrons():
    a, b, w = metal(3)
    r = score_orthogonal_pair(a, b, w, 12.0, tau_eV=TAU)
    sol = [la.eigh(x) for x in a]
    eps = np.stack([x[0] for x in sol])
    mu = solve_fermi_level(eps, w, 12.0, smearing_eV=TAU)
    ref = compute_route_b_response([x - mu for x in eps], [x[1] for x in sol], [y - x for x, y in zip(a, b)], w, tau_eV=TAU)
    assert r["U_resp_a"] == pytest.approx(np.sqrt(ref["loss_resp"] / 12), rel=1e-9)
    assert abs(r["particle_residual_a"]) <= 1e-9 and abs(r["particle_residual_b"]) <= 1e-9


def test_first_order_converges_to_exact():
    a, b, w = metal(4)
    errs = []
    for s in (1.0, 0.1, 0.01):
        r = score_orthogonal_pair(a, [x + s * (y - x) for x, y in zip(a, b)], w, 12.0)
        errs.append(abs(r["U_resp"] - r["U_exact"]) / r["U_exact"])
        assert r["dmu_a_meV"] == pytest.approx(r["dmu_exact_meV"], abs=0.2 * s + 1e-6)
    assert errs[2] < 1e-3 and errs[2] < errs[0] + 1e-12


def test_unitary_rotation_and_exact_degeneracy():
    rng = np.random.default_rng(5)
    q = la.qr(herm(rng, 6))[0]
    d = np.diag([-0.4, 0.0, 0.0, 0.0, 0.3, 0.8]).astype(complex)
    v = herm(rng, 6, 1e-3)
    r = score_orthogonal_pair([d], [d + v], [1.0], 5.0)
    s = score_orthogonal_pair([q @ d @ q.conj().T], [q @ (d + v) @ q.conj().T], [1.0], 5.0)
    assert np.isfinite(r["U_resp"])
    close(r, s, rtol=1e-6, atol=1e-10)


def test_k_permutation_and_duplicate_weights():
    a, b, w = metal(6)
    r = score_orthogonal_pair(a, b, w, 12.0)
    p = [2, 0, 3, 1]
    close(r, score_orthogonal_pair([a[i] for i in p], [b[i] for i in p], w[p], 12.0), rtol=1e-9)
    close(r, score_orthogonal_pair(a + a, b + b, np.r_[w, w] / 2, 12.0), rtol=1e-9)


def test_splitting_inside_filled_bands_is_invisible_to_occupation_but_not_to_bands():
    a = np.diag([-0.20, -0.20, 5.0]).astype(complex)
    b = np.diag([-0.22, -0.18, 5.0]).astype(complex)
    r = score_orthogonal_pair([a], [b], [1.0], 4.0, tau_eV=0.002)
    assert r["U_exact"] < 1e-6 and r["D_band_meV"] > 0 or not r["score_valid"]


def test_empty_window_is_an_explicit_fallback():
    a = np.diag([-2.0, 2.0]).astype(complex)
    r = score_orthogonal_pair([a], [a + 1e-3 * np.array([[0, 1], [1, 0]])], [1.0], 2.0)
    assert not r["score_valid"] and "empty_predicted_window" in r["reason"] and np.isnan(r["D_band_meV"])


def test_tiny_denominator_is_an_explicit_fallback():
    a = np.diag([-40.0, 40.0]).astype(complex)
    r = score_orthogonal_pair([a], [a + 1e-3 * np.eye(2)], [1.0], 2.0)
    assert not r["score_valid"] and "denominator" in r["reason"] and np.isnan(r["U_resp"])


def test_incompatible_input_is_refused():
    a, b, w = metal(7)
    with pytest.raises(ValueError):
        score_orthogonal_pair(a, [x[:-1, :-1] for x in b], w, 12.0)
    H = {(0, 0, 0): a[0]}
    k, kw = generate_kmesh((1, 1, 1))
    out = score_realspace_pair(H, {**H, (1, 0, 0): a[1]}, {(0, 0, 0): np.eye(12)}, k, kw, 12.0)[0]
    assert not out["score_valid"] and out["reason"] == "incompatible_support"
    bad = score_realspace_pair(H, H, {(0, 0, 0): np.diag([-1.0] + [1.0] * 11)}, k, kw, 12.0)[0]
    assert not bad["score_valid"] and "positive_definite" in bad["reason"]


def test_nonorthogonal_basis_shift_by_cS():
    rng = np.random.default_rng(8)
    n = 8
    S0 = np.eye(n) + 0.05 * herm(rng, n)
    S1 = 0.03 * (rng.normal(size=(n, n)) + 0j)
    H0, H1 = herm(rng, n, 0.15), 0.05 * (rng.normal(size=(n, n)) + 0j)
    V0 = herm(rng, n, 1e-3)
    mk = lambda x0, x1: {(0, 0, 0): x0, (1, 0, 0): x1, (-1, 0, 0): x1.conj().T}
    S, Ha, Hb = mk(S0, S1), mk(H0, H1), mk(H0 + V0, H1)
    Hc = {r: Hb[r] + 2.3 * S[r] for r in S}
    k, kw = generate_kmesh((3, 1, 1))
    close(score_realspace_pair(Ha, Hb, S, k, kw, 7.0)[0], score_realspace_pair(Ha, Hc, S, k, kw, 7.0)[0], atol=1e-9)
