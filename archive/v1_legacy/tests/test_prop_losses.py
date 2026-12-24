import numpy as np, pytest
torch = pytest.importorskip("torch"); pytest.importorskip("e3nn")
from deeph_metal.equiv.losses import *
from deeph_metal.propagation import metrics as pm
from deeph_metal.physics.spectral import build_response_kernel_G
D = torch.float64

def toy(seed=0, nat=2, no=3, ne=5.0, degenerate=False, mesh=3):
    """1D-stacked cell with R = -1,0,1; returns graph, ref, random Hermitian direction generator."""
    r = np.random.default_rng(seed); P = [(R, i, j) for R in (-1, 0, 1) for i in range(nat) for j in range(nat)]; ix = {p: k for k, p in enumerate(P)}; rev = [ix[(-R, j, i)] for R, i, j in P]
    def rnd(s): x = r.normal(size=(len(P), no, no)) * s; return torch.tensor((x + x[rev].transpose(0, 2, 1)) / 2)
    H, S = rnd(.3), rnd(.03)
    if degenerate: H = H * 0
    for i in range(nat):
        k = ix[(0, i, i)]; S[k] += torch.eye(no, dtype=D)
        if degenerate: H[k] += torch.eye(no, dtype=D) * (.0 if i else -.2)
    if degenerate: H, S = H, torch.where(S.abs() > .5, 1., 0.).to(D)
    g = dict(S=S, H=H, natoms=nat, edge_index=torch.tensor([[p[1] for p in P], [p[2] for p in P]]), R=torch.tensor([[p[0], 0, 0] for p in P], dtype=D)); k = np.c_[np.arange(mesh) / mesh, np.zeros((mesh, 2))]
    return g, Ref(g, k, np.ones(mesh), ne, dtype=D), rnd

@pytest.mark.parametrize("arm", ["M1", "M2", "M3", "M4", "M5"])
@pytest.mark.parametrize("deg", [False, True])
def test_gradient_finite_difference(arm, deg):
    g, r, rnd = toy(1, degenerate=deg); H0 = g["H"] + (0 if deg else 1) * rnd(.05) + (0.0 if not deg else 1) * torch.zeros(1, dtype=D); H0 = H0 + 0.0
    if deg: H0 = H0 + rnd(.02)
    f = lambda H: AUX[arm](r, r.residual(H)); H = H0.clone().requires_grad_(); gr, = torch.autograd.grad(f(H), H); best = 1
    d = rnd(1.0)
    for h in (1e-3, 1e-4, 1e-5, 1e-6): fd = (f(H0 + h * d) - f(H0 - h * d)).item() / 2 / h; an = float((gr * d).sum()); best = min(best, abs(fd - an) / max(abs(fd), 1e-12))
    assert torch.isfinite(gr).all() and best < 1e-5, best

def test_exact_degenerate_prediction_has_finite_gradient():
    g, r, _ = toy(2, degenerate=True)
    for arm in ("M1", "M3", "M4", "M5"):
        H = g["H"].clone().requires_grad_(); L = AUX[arm](r, r.residual(H)); gr, = torch.autograd.grad(L, H); assert float(L) < 1e-16 and torch.isfinite(gr).all()

@pytest.mark.parametrize("arm", ["M1", "M2", "M3", "M4", "M5"])
def test_global_shift_invariance(arm):
    g, r, rnd = toy(3); H = g["H"] + rnd(.05); a, b = (float(AUX[arm](r, r.residual(x))) for x in (H, H + .4 * g["S"])); assert abs(a - b) < 1e-9 * max(1, a)

def test_mu_is_per_structure_and_blocks_of_k():
    g1, r1, n1 = toy(4); g2, r2, n2 = toy(5, ne=4.0); a, b = g1["H"] + n1(.05), g2["H"] + n2(.05); P = torch.cat([a, b]); n = len(a)
    assert abs(float(aux_loss("M4", [r1, r2], P, [0, n, 2 * n])) - .5 * float(loss_response(r1, r1.residual(a)) + loss_response(r2, r2.residual(b)))) < 1e-14
    B = r1.residual(a); d = torch.diagonal(B, dim1=1, dim2=2).real; num = sum((r1.w[k] * r1.fp[k] * d[k]).sum() for k in range(len(r1.w))); c = num / r1.den
    tot = sum(r1.w[k] * (r1.G2[k] * (B[k] - c * torch.eye(r1.N, dtype=D)).abs() ** 2).sum() for k in range(len(r1.w))) / r1.N; assert abs(float(tot - loss_response(r1, B))) < 1e-14

def test_matches_numpy_metrics():
    g, r, rnd = toy(6); H = g["H"] + rnd(.01); S = r.bloch(g["S"]).numpy(); w = r.w.numpy(); b = pm.make_basis(S, w, r.ne, np.repeat([0, 1], 3), np.zeros(6)); a, p = (pm.state(r.bloch(x).numpy(), b, .05) for x in (g["H"], H)); B = r.residual(H)
    assert abs(float(loss_occ(r, B)) ** .5 - pm.five(a, p, b)["E_occ"]) < 1e-10
    Dm, _ = pm.residual(a, p, b); assert abs(float(loss_response(r, B)) ** .5 - pm.response(a, Dm, b)["value"]) < 1e-10; assert abs(float(loss_response(r, B, False)) ** .5 - pm.response(a, Dm, b, with_dmu=False)["value"]) < 1e-10

def test_divided_difference_against_reference():
    e = torch.tensor(np.r_[np.random.default_rng(0).uniform(-2, 2, 12), .1, .1, .1 + 1e-9, -30., 30.]); assert np.allclose(divided(e, .05).numpy(), build_response_kernel_G(e.numpy(), .05), atol=1e-7, rtol=1e-6)
