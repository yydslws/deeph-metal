"""GPU backend must reproduce the FP64 NumPy definitions (runs on the JAX CPU device in unit tests)."""
import numpy as np
import pytest

from deeph_metal.models.train import make_synthetic_metal_structure
from deeph_metal.physics.pair_response import SCORE_NAMES, score_realspace_pair
from deeph_metal.physics.pair_response_gpu import score_models_gpu
from deeph_metal.physics.spectral import generate_kmesh


@pytest.mark.parametrize("seed,spinful", [(0, False), (5, False), (2, True)])
def test_matches_numpy(seed, spinful):
    st = make_synthetic_metal_structure(seed=seed, n_atoms=3, spinful=spinful)
    rng = np.random.default_rng(seed)
    p = {r: rng.standard_normal((st.n_ao, st.n_ao)) for r in st.H_R}
    H = {}
    for m, a in (("a", 0.004), ("b", 0.009)):
        d = {r: a * p[r] for r in p}
        H[m] = {r: np.asarray(st.H_R[r].todense()) + 0.5 * (d[r] + d[tuple(-x for x in r)].T) for r in p}
    kp, w = generate_kmesh((4, 2, 2))
    ne = st.n_electrons if not spinful else st.n_ao / 2
    kw = dict(taus_eV=(0.05, 0.1), window_eV=0.25, spinful=spinful)
    ref = score_realspace_pair(H["a"], H["b"], st.S_R, kp, w, ne, **kw)
    got = score_models_gpu(H, st.S_R, kp, w, ne, [("a", "b")], repeat=1, **kw)
    assert len(ref) == len(got) == 2
    for r, g in zip(ref, got):
        assert r["score_valid"] == g["score_valid"] and r["reason"] == g["reason"]
        for c in (*SCORE_NAMES, "dmu_a_meV", "dmu_b_meV", "gauge_shift_eV", "cond_S_max", "dos_ef_pred", "n_window_a"):
            np.testing.assert_allclose(g[c], r[c], rtol=1e-8, atol=1e-11, err_msg=c)


def test_identical_predictions_give_zero():
    st = make_synthetic_metal_structure(seed=1)
    kp, w = generate_kmesh((3, 1, 1))
    g = score_models_gpu({"a": st.H_R, "b": st.H_R}, st.S_R, kp, w, st.n_electrons, [("a", "b")], repeat=1)[0]
    assert max(g["U_resp"], g["U_exact"]) < 1e-7 and g["D_orth_meV"] < 1e-9
