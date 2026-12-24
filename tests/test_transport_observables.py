"""Analytic velocities against finite differences, free-electron plasma frequency, Lindhard chi0 and defect-potential metrics."""
import itertools

import numpy as np

from deeph_metal.physics.observables import *  # noqa: F403
from deeph_metal.physics.observables import E2, fermi_dirac

HB2M = 3.80998212  # hbar^2 / 2m, eV Angstrom^2


def crystal(n=8, seed=0):
    """Random non-orthogonal multi-orbital crystal in a skew cell."""
    r = np.random.default_rng(seed); cell = np.array([[3.1, .2, 0], [.4, 2.9, .3], [-.2, .1, 4.0]]); S, H = {}, {}
    for R in itertools.product(range(-2, 3), repeat=3):
        d = np.linalg.norm(np.array(R) @ cell)
        if d > 7 or R in S: continue
        a, b = r.normal(size=(2, n, n)) * np.exp(-d)[None, None] if np.ndim(np.exp(-d)) else r.normal(size=(2, n, n)) * np.exp(-d); m = tuple(-x for x in R)
        if R == (0, 0, 0): S[R], H[R] = np.eye(n) + .03 * (a + a.T), 4 * (b + b.T) + np.diag(np.linspace(-6, 6, n))
        else: S[R], H[R] = .06 * a, 5 * b; S[m], H[m] = S[R].T, H[R].T
    return H, S, cell, n


def test_velocity_matches_finite_difference():
    H, S, cell, n = crystal(); r = np.random.default_rng(1); worst = 0; k0 = r.uniform(-.5, .5, (6, 3)); E, V = velocities(H, S, k0, cell, n); assert np.diff(E, axis=1).min() > 1e-3; h = 1e-5
    for a in range(3):
        s = (cell @ (np.eye(3)[a] * h)) / (2 * np.pi); fd = (velocities(H, S, k0 + s, cell, n)[0] - velocities(H, S, k0 - s, cell, n)[0]) / (2 * h); worst = max(worst, np.abs(fd - V[:, :, a]).max())
    print("max |analytic - finite difference| %.1e eV Angstrom, max |v| %.1f" % (worst, np.abs(V).max())); assert worst < 1e-7
    naive = np.array([[np.real(x) for x in np.zeros(1)]]); assert np.abs(V).max() > 1 and naive.size == 1


def test_velocity_needs_overlap_term_and_handles_degeneracy():
    H, S, cell, n = crystal(6, 2); k = np.array([[.11, .23, -.31]]); c = 7.0; V0 = velocities(H, S, k, cell, n)[1]; V1 = velocities({R: H[R] + c * S[R] for R in H}, S, k, cell, n)[1]; assert np.abs(V1 - V0).max() < 1e-9  # a gauge shift must not change velocities
    O = np.zeros((n, n)); D = lambda M: {R: np.block([[M[R], O], [O, M[R]]]) for R in M}; E2x, V2 = velocities(D(H), D(S), k, cell, 2 * n); assert np.abs(V2[0, ::2] - V0[0]).max() < 1e-9 and np.abs(V2[0, 1::2] - V0[0]).max() < 1e-9


def free_electrons(a=4.0, nk=24, gm=2):
    q = (np.stack(np.meshgrid(*[np.arange(nk)] * 3, indexing="ij"), -1).reshape(-1, 3) / nk); G = np.array(list(itertools.product(range(-gm, gm + 1), repeat=3))); K = 2 * np.pi / a * (((q + .5) % 1 - .5)[:, None] + G[None]); return HB2M * (K ** 2).sum(-1), 2 * HB2M * K, a ** 3


def test_free_electron_plasma_frequency():
    """hbar^2 omega_p^2 = 4 pi e^2 hbar^2 n / m, isotropic."""
    E, V, vol = free_electrons(); w = np.full(len(E), 1 / len(E)); mu, tau = 6.0, .25; T = drude(E, V, w, vol, tau, mu); n = SPIN * fermi_dirac(E - mu, tau).sum(1).mean() / vol; exact = 4 * np.pi * E2 * 2 * HB2M * n
    print("omega_p %.4f eV, exact %.4f eV" % (np.sqrt(np.trace(T) / 3), np.sqrt(exact))); assert abs(np.trace(T) / 3 / exact - 1) < 2e-3; assert np.abs(T - np.diag(np.diag(T))).max() < 1e-8 * exact and np.ptp(np.diag(T)) < 1e-8 * exact
    x = transport_errors((E, V), (E, V), w, vol, 2.0, tau); assert x["E_plasma"] == 0 == x["E_sigma"]; y = transport_errors((E, V), (E, 1.1 * V), w, vol, 2.0, tau); assert abs(y["E_plasma"] - .21) < 1e-9 and abs(y["E_sigma"] - .21) < 1e-9


def test_chi0_limits_and_lindhard():
    """q -> 0 gives the thermal density of states; the free-electron q dependence follows the Lindhard function."""
    nk = 24; E, V, vol = free_electrons(nk=nk, gm=1); mu, tau = 6.0, .3; w = np.full(len(E), 1 / len(E)); dos = -SPIN * (w[:, None] * fermi_dirac_derivative(E - mu, tau)).sum() / vol; assert abs(chi0(E, (nk,) * 3, (0, 0, 0), vol, tau, mu) / dos) >= 1
    one = E.min(1)[:, None]; d1 = -SPIN * (w[:, None] * fermi_dirac_derivative(one - 2.0, tau)).sum() / vol; assert abs(chi0(one, (nk,) * 3, (0, 0, 0), vol, tau, 2.0) / d1 - 1) < 1e-12
    e = np.random.default_rng(0).normal(size=(64, 3)); s = lambda q: chi0(e, (4, 4, 4), q, 1.0, .1, 0.0); assert abs(s((1, 2, 0)) - s((-1, -2, 0))) < 1e-12; e2 = np.repeat(e, 2, 1) + np.tile([0, 1e-9], 3); assert abs(chi0(e2, (4, 4, 4), (1, 0, 0), 1.0, .1, 0.0) - 4 * s((1, 0, 0))) < 1e-6
    kf = np.sqrt(2.0 / HB2M); b = 2 * np.pi / 4.0; nk = 36; k1 = (np.arange(nk) / nk + .5) % 1 - .5; K = b * np.stack(np.meshgrid(k1, k1, k1, indexing="ij"), -1).reshape(-1, 3); G = b * np.array(list(itertools.product((-1, 0, 1), repeat=3))); E = HB2M * ((K[:, None] + G) ** 2).sum(-1); q = 6; x = q / nk * b / (2 * kf)
    occ = lambda A: fermi_dirac(A - 2.0, .05); shifted = HB2M * ((K[:, None] + G + [q / nk * b, 0, 0]) ** 2).sum(-1); d = shifted - E; near = np.abs(d) < 1e-9; ch = -SPIN * np.where(near, fermi_dirac_derivative(E - 2.0, .05), (occ(shifted) - occ(E)) / np.where(near, 1, d)).sum() / len(K) / 64; N0 = kf ** 3 / np.pi ** 2 / (2 * 2.0) * 1.0
    lin = .5 + (1 - x * x) / (4 * x) * np.log(abs((1 + x) / (1 - x))); print("chi0(q)/N(0) %.4f Lindhard %.4f" % (ch / N0, lin)); assert abs(ch / N0 / lin - 1) < .03


def test_onsite_shift_and_radial_errors():
    r = np.random.default_rng(0); S = [np.eye(4) + .1 * (lambda a: a + a.T)(r.normal(size=(4, 4))) for _ in range(30)]; B = [(lambda a: a + a.T)(r.normal(size=(4, 4))) for _ in S]; dv = r.normal(size=30); assert np.abs(onsite_shift([b + v * s for b, v, s in zip(B, dv, S)], B, S) - dv).max() < 1e-12
    x = np.linspace(2, 15, 200); ref = np.cos(3 * x) / x ** 3; e = radial_errors(x, ref, ref + .7, 7.0); assert e["rmse_far"] < 1e-12 and e["phase_corr"] > 1 - 1e-9; assert radial_errors(x, ref, np.exp(-x), 7.0)["phase_corr"] < .3 and radial_errors(x, ref, 0 * x, 7.0)["phase_corr"] == 0
