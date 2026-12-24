"""T30: scores must be bit-identical when every truth file is removed or corrupted."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_bc  # noqa: E402
from deeph_metal.models.train import make_synthetic_metal_structure  # noqa: E402
from deeph_metal.physics.io import write_deeph_v1_csr  # noqa: E402


@pytest.fixture
def real_or_synthetic_pair(tmp_path):
    st = make_synthetic_metal_structure(seed=3, n_atoms=2)
    d = tmp_path / "s"
    emap = {sp_: ls for sp_, ls in zip(st.species_per_atom, st.ls_per_atom)}
    kw = dict(lattice=st.lattice, site_positions=st.site_positions, species_per_atom=st.species_per_atom,
              elements_orbital_map=emap, n_electrons=st.n_electrons, fermi_energy_eV=0.1)
    write_deeph_v1_csr(d, H_R=st.H_R, S_R=st.S_R, **kw)
    preds = {}
    for i, m in enumerate(("ma", "mb")):
        H = {r: x * (1 + 0.002 * (i + 1)) for r, x in st.H_R.items()}
        write_deeph_v1_csr(tmp_path / m, H_R=H, S_R=st.S_R, **kw)
        preds[m] = str(tmp_path / m / "hamiltonian.h5")
    task = dict(domain="syn", structure_id="s", parent_id="s", role="router_dev", kmesh=(3, 1, 1), n_electrons=st.n_electrons,
                s_dir=str(d), pairs=[["ma", "mb"]], taus=[0.05, 0.1], window=0.25, preds=preds)
    return task, d


def test_config_refuses_unlocked_test(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("test_locked: false\nallowed_roles: [router_dev]\n")
    with pytest.raises(SystemExit):
        run_bc.cfg_load(p)
    p.write_text("test_locked: true\nallowed_roles: [router_dev, locked_test]\n")
    with pytest.raises(SystemExit):
        run_bc.cfg_load(p)


def test_role_filter_uses_metadata_only(tmp_path):
    (tmp_path / "s.json").write_text(json.dumps({"splits": {"router_dev": ["a"], "calibration": ["b"], "locked_test": ["c"]}}))
    (tmp_path / "m.csv").write_text("structure_id\na\nb\nc\nd\n")
    cfg = {"allowed_roles": ["router_dev", "calibration"]}
    d = {"split": tmp_path / "s.json", "manifest": tmp_path / "m.csv"}
    assert [r[0]["structure_id"] for r in run_bc.select_rows(cfg, d)] == ["a", "b"]


def test_aurc_and_bootstrap():
    bad = np.array([0, 0, 1, 1], bool)
    assert run_bc.aurc(np.array([1, 2, 3, 4.0]), bad) == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4)
    assert run_bc.aurc(np.array([4, 3, 2, 1.0]), bad) == pytest.approx((1 + 1 + 2 / 3 + 1 / 2) / 4)
    r = run_bc.paired_bootstrap(np.arange(4.0), np.arange(4.0), bad, np.array(list("abcd")), 50, 0)
    assert r["delta"] == r["ci_low"] == r["ci_high"] == 0.0


def _strip(rows):
    return [{k: v for k, v in r.items() if not k.startswith("t_")} for r in rows]


def test_scores_identical_without_truth(real_or_synthetic_pair):
    task, d = real_or_synthetic_pair
    ref = run_bc.score_one(task)
    assert ref[0].get("U_resp") is not None
    (d / "hamiltonian.h5").unlink()
    info = json.loads((d / "info.json").read_text())
    info.pop("fermi_energy_eV", None)
    (d / "info.json").write_text(json.dumps(info))
    np.testing.assert_equal(_strip(run_bc.score_one(task)), _strip(ref))
    info["fermi_energy_eV"] = 123.0
    (d / "info.json").write_text(json.dumps(info))
    (d / "hamiltonian.h5").write_bytes(b"garbage")
    np.testing.assert_equal(_strip(run_bc.score_one(task)), _strip(ref))


def test_join_pairs_invalid_ranks_last(tmp_path):
    cfg = {"tau_eV": [0.05, 0.1], "domains": {"d": {"pairs": [["prefix", "lbase"]]}}}
    cols = ["structure_id", "model_b", "tau_eV", "score_valid", *run_bc.PAIR_SCORES.values()]
    body = [["a", "lbase", 0.05, True] + [0.2] * 8, ["a", "lbase", 0.1, True] + [9.0] * 8, ["b", "lbase", 0.05, False] + [0.0] * 8]
    (tmp_path / "p.csv").write_text("\n".join(",".join(map(str, r)) for r in [cols, *body]))
    rows = [{"sid": x} for x in "abc"]
    f = run_bc.join_pairs(cfg, "d", rows, tmp_path / "p.csv")["BC1_U_resp__lbase"]
    assert [f(r) for r in rows] == [0.2, np.inf, np.inf]


def test_oof_logistic_uses_training_folds_only():
    rng = np.random.default_rng(0)
    x = rng.lognormal(size=60)
    bad = x > np.quantile(x, 0.75)
    p = run_bc.oof_logistic([x], bad, np.arange(60).astype(str), 0)
    assert run_bc.aurc(p, bad) < 0.5 * bad.mean()
    assert run_bc.oof_logistic([x], np.zeros(60, bool), np.arange(60).astype(str), 0) is None
