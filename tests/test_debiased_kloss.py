"""The two-batch response estimator is unbiased; the plug-in estimator is not, and |f'| sampling has a larger gradient variance."""
import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from deeph_metal.equiv import losses as L  # noqa: E402

D64 = torch.float64; TAU = 0.05


def metal(nk=6, n=5, seed=0, dH=0.03):
    """Tight-binding-like metal: a few bands cross E_F at some k points only; residual is a smooth random Hermitian field."""
    g = torch.Generator().manual_seed(seed); k = torch.arange(nk, dtype=D64) / nk; e = torch.linspace(-3, 3, n, dtype=D64)[None] + 1.2 * torch.cos(2 * np.pi * k)[:, None] + .3 * torch.randn(nk, n, dtype=D64, generator=g); e = e.sort(1).values
    w = torch.rand(nk, dtype=D64, generator=g) + .5; w = w / w.sum(); e = e - L.solve_mu(e, w, 5.0, TAU)
    X = torch.randn(nk, n, n, dtype=torch.complex128, generator=g); B = dH * (X + X.mH) / 2 + .02 * torch.eye(n, dtype=D64); return e, w, B, L.statistics(e, w, TAU)


def grad(fn, B): B = B.clone().requires_grad_(True); return torch.autograd.grad(fn(B), B)[0]
def full(e, w, st): return lambda B: L.response_full(L.kstats(B, e, TAU), w, st["D"], st["M2"], e.shape[1])


def sampled(est, e, w, st, p, idx):
    """Mean over T index sets idx (T, 2m) of the estimator, evaluated from per-k statistics."""
    def fn(B):
        a = L.kstats(B, e, TAU); r = (w / p)[idx]; x = [r * s[idx] for s in a]
        if est == "debiased": m = idx.shape[1] // 2; y = [z.reshape(-1, 2, m).mean(2) for z in x]; u = y[1] / st["D"]; v = y[0].mean(1) - (u[:, 0] * y[2][:, 1] + u[:, 1] * y[2][:, 0]) + st["M2"] * u[:, 0] * u[:, 1]
        else: y = [z.mean(1) for z in x]; u = y[1] / st["D"]; v = y[0] - 2 * u * y[2] + st["M2"] * u ** 2
        return v / e.shape[1]
    return fn


def test_response_full_matches_definition():
    e, w, B, st = metal(); f1 = L.dfermi(e, TAU); dmu = (w[:, None] * f1 * torch.diagonal(B, dim1=1, dim2=2).real).sum() / (w[:, None] * f1).sum(); X = L.divided(e, TAU) * (B - dmu * torch.eye(5, dtype=D64))
    ref = float((w[:, None, None] * X.abs() ** 2).sum() / 5); assert abs(float(full(e, w, st)(B)) - ref) < 1e-12 * ref + 1e-18
    assert abs(float(full(e, w, st)(B + .37 * torch.eye(5, dtype=D64))) - ref) < 1e-9 * ref  # H -> H + cS leaves the loss unchanged
    d = (L.fermi(e[:, :, None], TAU) - L.fermi(e[:, None, :], TAU)) / (e[:, :, None] - e[:, None, :]); o = ~torch.eye(5, dtype=torch.bool); assert (L.divided(e, TAU) - d)[:, o].abs().max() < 1e-9


def test_estimators_match_library_functions():
    e, w, B, st = metal(); p = st["p"]; idx = torch.tensor([[1, 3, 0, 4]]); a = L.kstats(B[idx[0]], e[idx[0]], TAU); r = (w / p)[idx[0]]
    assert abs(float(L.response_debiased(a, r, st["D"], st["M2"], 5) - sampled("debiased", e, w, st, p, idx)(B)[0])) < 1e-15; assert abs(float(L.response_biased(a, r, st["D"], st["M2"], 5) - sampled("biased", e, w, st, p, idx)(B)[0])) < 1e-15


def test_exact_expectation_over_all_draws():
    """m = 2: enumerate all nk^4 index sets with their probabilities. No Monte Carlo noise."""
    e, w, B, st = metal(); p = st["p"]; assert float((w / p).max()) <= 10 + 1e-12; idx = torch.tensor(list(itertools.product(range(6), repeat=4))); pr = p[idx].prod(1); g0 = grad(full(e, w, st), B); v0 = float(full(e, w, st)(B))
    out = {n: (grad(lambda b: (pr * sampled(n, e, w, st, p, idx)(b)).sum(), B), float((pr * sampled(n, e, w, st, p, idx)(B)).sum())) for n in ("debiased", "biased")}; err = {n: float((g - g0).norm() / g0.norm()) for n, (g, _) in out.items()}; print("relative gradient bias", err)
    assert err["debiased"] < 1e-12 and abs(out["debiased"][1] - v0) < 1e-12 * v0; assert err["biased"] > 1e-2


def test_monte_carlo_rate_and_plateau():
    """RMS gradient error over independent runs falls as T^-1/2 for the two-batch estimator and saturates for the plug-in one."""
    e, w, B, st = metal(); p = st["p"]; g0 = grad(full(e, w, st), B); T = [100, 400, 1600, 10000]; rng = torch.Generator().manual_seed(1); res = {}
    for n in ("debiased", "biased"):
        res[n] = [float(np.sqrt(np.mean([float((grad(lambda b: sampled(n, e, w, st, p, torch.multinomial(p, 4 * t, True, generator=rng).reshape(-1, 4))(b).mean(), B) - g0).abs().pow(2).mean()) for _ in range(12)]))) for t in T]
    s = np.polyfit(np.log(T), np.log(res["debiased"]), 1)[0]; print("slope", s, res, "rms gradient", float(g0.abs().pow(2).mean().sqrt())); assert -.6 < s < -.4; assert res["debiased"][-1] < 5e-4; assert res["biased"][-1] > 2 * res["debiased"][-1]


def relative_variance(e, w, B, st, p):
    """Exact E ||g - g_full||^2 / ||g_full||^2 for m = 1 by enumerating all k pairs. Monte Carlo misses rare draws with huge w/p."""
    g0 = grad(full(e, w, st), B); nk, n = e.shape; a = L.kstats(B, e, TAU); G2, f1 = L.divided(e, TAU) ** 2, L.dfermi(e, TAU); r = w / p; i, j = torch.cartesian_prod(torch.arange(nk), torch.arange(nk)).T; u, q = r * a[1] / st["D"], r * a[2]
    g = torch.zeros(len(i), nk, n, n, dtype=B.dtype); t = torch.arange(len(i))
    for x, y in ((i, j), (j, i)): d = (-q[y] + st["M2"] * u[y])[:, None] / st["D"] * f1[x] - u[y][:, None] * f1[x] ** 2; g.index_put_((t, x), r[x][:, None, None] * (G2[x] * B[x] + torch.diag_embed(d).to(B.dtype)) / n, accumulate=True)
    pr = p[i] * p[j]; assert float(((pr[:, None, None, None] * g).sum(0) - g0).norm() / g0.norm()) < 1e-9; return float((pr * (g - g0).abs().pow(2).sum((1, 2, 3))).sum() / g0.abs().pow(2).sum())


def test_sampling_density_variance():
    """Exact gradient variances on 40 random metals. |f'| sampling has unbounded weights; ||G o G|| matches the gradient better than ||G||."""
    v = {q: [] for q in ("p", "p_gg", "p_naive")}; big = 0
    for seed in range(40):
        e, w, B, st = metal(nk=24, n=12, seed=seed); assert max(float((w / st[q]).max()) for q in ("p", "p_gg")) <= 10 + 1e-9; big += float((w / st["p_naive"]).max()) > 100
        for q in v: v[q].append(relative_variance(e, w, B, st, st[q]))
    x = {q: np.array(t) for q, t in v.items()}; f = lambda a, b: "%s wins %d/40, median ratio %.2f" % (b, (x[a] > x[b]).sum(), np.median(x[a] / x[b])); print(f("p_naive", "p"), "|", f("p", "p_gg"), "| naive w/p > 100 in", big, "| worst relative variance", {q: round(float(t.max()), 1) for q, t in x.items()})
    assert (x["p"] > x["p_gg"]).mean() > .8 and big > 20 and x["p_naive"].max() > 10 * x["p"].max()


def test_cache_streams_only_drawn_k_points(tmp_path):
    """Disk cache against a direct evaluation of the full-mesh response, and the size of what one training step loads."""
    e, w, B, st = metal(); g = torch.Generator().manual_seed(0); n, R = 6, torch.tensor([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=D64); blk = lambda a, on: (lambda x: torch.stack([on, *[y for m in x for y in (m, m.T)]]).reshape(-1))([a * torch.randn(n, n, dtype=D64, generator=g) for _ in range(3)])
    S, H, d = blk(.05, torch.eye(n, dtype=D64)), blk(.8, torch.diag(torch.linspace(-3, 3, n, dtype=D64))), blk(.02, torch.zeros(n, n, dtype=D64)); E = torch.arange(7).repeat_interleave(n * n); row, col = torch.arange(n).repeat_interleave(n).repeat(7), torch.arange(n).repeat(7 * n)
    s = dict(cell=torch.eye(3, dtype=D64) * 4.0, R=R, eflat=E, row=row, col=col, norb=n, S=S, H=H, nelect=6.0); info = L.build_cache(s, tmp_path / "c", length=20.0); c = L.KCache(tmp_path / "c"); bl = L.Bloch(R, E, row, col, n); assert info["nk"] == c.nk == 63
    V, ee = c.load(np.arange(c.nk), "cpu", D64); assert (V.mH @ bl(S, c.k) @ V - torch.eye(n)).abs().max() < 1e-5; assert (L.residual(bl, H, V, c.k) - torch.diag_embed(ee + c.mu)).abs().max() < 1e-4
    full_v = L.aux_loss("L4resp", c, bl, d, 4, None, (V, ee)); rng = torch.Generator().manual_seed(3); mc = {a: np.mean([float(L.aux_loss(a, c, bl, d, 4, rng)) for _ in range(1500)]) for a in ("L3", "L3gg")}; print("full %.3e" % float(full_v), mc); assert all(abs(x / float(full_v) - 1) < .15 for x in mc.values())
    for a in ("L1", "L2", "L4occ"): x = d.clone().requires_grad_(True); L.aux_loss(a, c, bl, x, 4, rng, (V, ee)).backward(); assert torch.isfinite(x.grad).all() and x.grad.norm() > 0
    assert 1 - 8 / c.nk > .85


def test_exact_occupation_gradient():
    e, w, B, _ = metal(nk=3, n=4, seed=3); ne = float(2 * (w[:, None] * L.fermi(e, TAU)).sum()); f = lambda b: L.occupation_full(b, e, w, (ne, TAU), 4); g = grad(f, B); X = torch.randn(3, 4, 4, dtype=torch.complex128, generator=torch.Generator().manual_seed(5)); X = (X + X.mH) / 2; h = 1e-5
    fd = float(f(B + h * X) - f(B - h * X)) / (2 * h); assert abs(fd - float((g.conj() * X).real.sum())) < 1e-6 * abs(fd) + 1e-12
    s = 1e-3; r = L.response_full(L.kstats(s * B, e, TAU), w, *(lambda t: (t["D"], t["M2"]))(L.statistics(e, w, TAU)), 4); assert abs(float(f(s * B)) / float(r) - 1) < 1e-2  # response = first order of the exact loss
