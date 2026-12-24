"""Adapter round trip, orbital convention, and covariance of the untrained network. Needs PROP_DATA (rotated DFT pair) and DEEPHE3_PATH."""
import json, os
from pathlib import Path
import numpy as np, pytest
torch = pytest.importorskip("torch"); pytest.importorskip("e3nn")
from scipy.spatial.transform import Rotation
from deeph_metal.equiv.data import *
D = Path(os.environ.get("PROP_DATA", "/nonexistent")); CASES = [("pAl000_0", "pAl000_rot"), ("pNb000_0", "pNb000_rot")]
have = [c for c in CASES if (D / c[0] / "hamiltonian.h5").exists()]
pytestmark = pytest.mark.skipif(not have or "DEEPHE3_PATH" not in os.environ, reason="no data")

def lat_rotation(a, b): return np.linalg.lstsq(a["cell"], b["cell"], rcond=None)[0].T

@pytest.mark.parametrize("a,b", have)
def test_roundtrip(a, b, tmp_path):
    s = read_dir(D / a); m = Blocks(s["ls"]); H = torch.tensor(s["H"]); R = m.to_blocks(m.to_irreps(H)); assert (R - H).norm() / H.norm() < 1e-8
    write_h5(tmp_path / "h.h5", s["pairs"], R.numpy()); ap, cs, cb, e = read_h5(tmp_path / "h.h5"); ap0, cs0, cb0, e0 = read_h5(D / a / "hamiltonian.h5")
    ix = {tuple(q): e0[cb0[k]:cb0[k + 1]] for k, q in enumerate(ap0.tolist())}; assert max(np.abs(ix[tuple(q)] - e[cb[k]:cb[k + 1]]).max() for k, q in enumerate(ap.tolist())) < 1e-10

@pytest.mark.parametrize("a,b", have)
def test_rotated_dft_overlap_and_h(a, b):
    """The physical check of orbital order, signs and axes: OpenMX on a rigidly rotated crystal."""
    if not (D / b / "hamiltonian.h5").exists(): pytest.skip("rotated DFT missing")
    s, t = read_dir(D / a), read_dir(D / b); R = lat_rotation(s, t); assert abs(np.linalg.det(R) - 1) < 1e-8 and np.allclose(R @ R.T, np.eye(3), atol=1e-8)
    Dm = orbital_rotation(s["ls"], R).numpy(); ix = {tuple(q): k for k, q in enumerate(t["pairs"].tolist())}; ks = [(i, ix[tuple(q)]) for i, q in enumerate(s["pairs"].tolist()) if tuple(q) in ix]; assert len(ks) > .98 * len(s["pairs"])
    i, j = np.array(ks).T; eS = np.abs(Dm @ s["S"][i] @ Dm.T - t["S"][j]); eH = np.abs(Dm @ s["H"][i] @ Dm.T - t["H"][j])
    print(a, "S max", eS.max(), "H mean/max meV", 1e3 * eH.mean(), 1e3 * eH.max()); assert eS.max() < 1e-4 and eH.mean() < 2e-3

@pytest.fixture(scope="module")
def nets():
    from deeph_metal.equiv.model import HNet
    out = {}
    for a, _ in have[:1]:
        torch.manual_seed(0); s = read_dir(D / a); g = graph(s); n = HNet(s["ls"], 7.8, mid="16x0e+8x1o+8x2e+4x3o+4x4e", blocks=2); n.fit_baseline([g]); out[a] = (s, g, n)
    return out

def rel(x, y): return float((x - y).norm() / y.norm())
ROT = [np.diag([1., -1, -1]), np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]])] + [Rotation.random(random_state=i).as_matrix() for i in range(10)] + [-np.eye(3)]
@pytest.mark.parametrize("k", range(len(ROT)))
def test_covariance(nets, k):
    for s, g, n in nets.values():
        R = torch.tensor(ROT[k]); Dm = orbital_rotation(s["ls"], ROT[k]).float()
        with torch.no_grad(): P = n(collate([g])); Q = n(collate([dict(g, vec=(g["vec"].double() @ R.T).float())]))
        assert rel(Q, Dm @ P @ Dm.T) < 1e-4; assert (P - P[g["rev"]].transpose(1, 2)).abs().max() < 1e-5

def test_translation_permutation_batch(nets):
    for s, g, n in nets.values():
        with torch.no_grad(): P = n(collate([g])); B = n(collate([g, g]))
        assert rel(B[len(P):], P) < 1e-5
        s2 = dict(s, pos=s["pos"] + np.array([.3, -.7, 1.1])); s2["vec"] = s2["pos"][s["pairs"][:, 4]] + s["pairs"][:, :3] @ s["cell"] - s2["pos"][s["pairs"][:, 3]]
        with torch.no_grad(): assert rel(n(collate([graph(s2)])), P) < 1e-4
        p = np.random.default_rng(0).permutation(len(s["pos"])); inv = np.argsort(p); q = s["pairs"].copy(); q[:, 3:] = inv[q[:, 3:]]; g3 = dict(g, edge_index=torch.tensor(q[:, 3:].T))
        with torch.no_grad(): assert rel(n(collate([g3])), P) < 1e-5
