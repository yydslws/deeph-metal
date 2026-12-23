"""T02 Data Manifest & Split Leakage Guard Tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from deeph_metal.data.infer_templates import (
    render_deeph_126_infer_toml,
    render_deeph_143_infer_toml,
    write_infer_toml,
)
from deeph_metal.data.manifest import (
    MANIFEST_COLUMNS,
    OPENMX_PBE19_VALENCE_ELECTRONS,
    build_grouped_splits,
    build_manifest_and_splits,
    classify_metal,
    compute_split_hash,
    compute_structure_hash,
    infer_n_electrons,
    load_split_ids,
    parse_poscar_composition,
    verify_no_cross_contamination,
)


def _write_mock_structure(
    root: Path,
    relpath: str,
    elements: dict[str, int],
    orbital_map: dict[str, list[int]],
    *,
    parent_id: str | None = None,
    trajectory_id: str | None = None,
    occupation: int | None = None,
    fermi_eV: float = -5.0,
    seed_bytes: bytes = b"0",
) -> Path:
    sdir = root / relpath
    sdir.mkdir(parents=True, exist_ok=True)
    species = " ".join(elements.keys())
    counts = " ".join(str(v) for v in elements.values())
    total_atoms = sum(elements.values())
    coords = "\n".join(f"  {i * 0.5:.4f} 0.0 0.0" for i in range(total_atoms))
    poscar = (
        f"Mock {relpath}\n"
        "1.0\n"
        "  4.0 0.0 0.0\n"
        "  0.0 4.0 0.0\n"
        "  0.0 0.0 4.0\n"
        f"{species}\n"
        f"{counts}\n"
        "Cartesian\n"
        f"{coords}\n"
    )
    (sdir / "POSCAR").write_text(poscar, encoding="utf-8")

    orbits = sum(
        cnt * sum(2 * l_val + 1 for l_val in orbital_map[el])
        for el, cnt in elements.items()
    )
    info: dict[str, object] = {
        "atoms_quantity": total_atoms,
        "orbits_quantity": orbits,
        "orthogonal_basis": False,
        "spinful": False,
        "fermi_energy_eV": fermi_eV,
        "elements_orbital_map": orbital_map,
    }
    if parent_id is not None:
        info["parent_id"] = parent_id
    if trajectory_id is not None:
        info["trajectory_id"] = trajectory_id
    if occupation is not None:
        info["occupation"] = occupation
    (sdir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    (sdir / "overlap.h5").write_bytes(b"MOCK_S_" + seed_bytes)
    (sdir / "hamiltonian.h5").write_bytes(b"MOCK_H_" + seed_bytes)
    return sdir


def test_openmx_pbe19_electron_counts_and_disambiguation() -> None:
    # All 63 MP-60k elements are covered
    assert len(OPENMX_PBE19_VALENCE_ELECTRONS) >= 63

    # Simple metal Al (s2p2d1 -> 3 valence electrons)
    n_al, src_al, cands_al = infer_n_electrons({"Al": 4}, {"Al": [0, 0, 1, 1, 2]})
    assert n_al == pytest.approx(12.0)
    assert src_al == "openmx_pbe19_vps"
    assert cands_al == [12.0]

    # d-band metal Cu in MP-60k uses Cu_PBE19S (11e primary, 19e H-variant alternate)
    # even with s3p2d1 PAO basis (empirically verified via T03 Fermi-level check)
    n_cu_s, _, cands_cu_s = infer_n_electrons({"Cu": 2}, {"Cu": [0, 0, 0, 1, 1, 2]})
    assert n_cu_s == pytest.approx(22.0)
    assert cands_cu_s == [22.0, 38.0]

    # AlCu (mp-1022721): 3 + 11 = 14e primary, 3 + 19 = 22e alt
    n_alcu, _, cands_alcu = infer_n_electrons(
        {"Al": 1, "Cu": 1}, {"Al": [0, 0, 1, 1, 2], "Cu": [0, 0, 0, 1, 1, 2]}
    )
    assert n_alcu == pytest.approx(14.0)
    assert cands_alcu == [14.0, 22.0]

    # Explicit info.json occupation (MoS2-500: 25 Mo * 14 + 50 S * 6 = 650)
    n_mos2, src_mos2, cands_mos2 = infer_n_electrons(
        {"Mo": 25, "S": 50},
        {"Mo": [0, 0, 0, 1, 1, 2, 2], "S": [0, 0, 1, 1, 2]},
        {"occupation": 650},
    )
    assert n_mos2 == pytest.approx(650.0)
    assert src_mos2 == "info.json:occupation"
    assert cands_mos2 == [650.0]

    # Same MoS2 via OpenMX VPS lookup alone also yields 650 exactly!
    n_mos2_vps, _, _ = infer_n_electrons(
        {"Mo": 25, "S": 50},
        {"Mo": [0, 0, 0, 1, 1, 2, 2], "S": [0, 0, 1, 1, 2]},
    )
    assert n_mos2_vps == pytest.approx(650.0)


def test_metal_classification_and_poscar_parsing(tmp_path: Path) -> None:
    assert classify_metal({"Al"}) == "simple_metal"
    assert classify_metal({"Al", "Mg", "Li"}) == "simple_metal"
    assert classify_metal({"Cu"}) == "d_band_metal"
    assert classify_metal({"Al", "Cu"}) == "d_band_metal"
    assert classify_metal({"Mo", "S"}) == "non_metal"

    sdir = _write_mock_structure(
        tmp_path,
        "al_cu",
        {"Al": 1, "Cu": 3},
        {"Al": [0, 0, 1, 1, 2], "Cu": [0, 0, 0, 1, 1, 2]},
    )
    assert parse_poscar_composition(sdir / "POSCAR") == {"Al": 1, "Cu": 3}


def test_deterministic_hashes_and_locked_test_target_isolation(tmp_path: Path) -> None:
    sdir = _write_mock_structure(
        tmp_path,
        "cu_001",
        {"Cu": 2},
        {"Cu": [0, 0, 0, 1, 1, 2]},
        fermi_eV=-5.73,
        seed_bytes=b"alpha",
    )
    h1 = compute_structure_hash(sdir, include_targets=True)
    h2 = compute_structure_hash(sdir, include_targets=True)
    assert h1 == h2

    # Locked-test hash must NOT depend on hamiltonian.h5 or any target energy key
    h_locked_before = compute_structure_hash(sdir, include_targets=False)
    (sdir / "hamiltonian.h5").write_bytes(b"COMPLETELY_DIFFERENT_TARGET")
    info = json.loads((sdir / "info.json").read_text(encoding="utf-8"))
    info["fermi_energy_eV"] = -99.9
    info["fermi_level"] = -88.8
    info["efermi"] = -77.7
    info["total_energy"] = -1234.5
    (sdir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    h_locked_after = compute_structure_hash(sdir, include_targets=False)
    assert h_locked_before == h_locked_after
    assert compute_structure_hash(sdir, include_targets=True) != h1


def test_grouped_split_zero_cross_contamination_and_locked_test_guard(tmp_path: Path) -> None:
    dft_root = tmp_path / "dft"
    # Create 10 parent families x 2 frames each = 20 structures
    for p_idx in range(10):
        el_map = {"Al": [0, 0, 1, 1, 2]} if p_idx % 2 == 0 else {"Cu": [0, 0, 0, 1, 1, 2]}
        comp = {"Al": p_idx + 1} if p_idx % 2 == 0 else {"Cu": p_idx + 1}
        for f_idx in range(2):
            _write_mock_structure(
                dft_root,
                f"fam{p_idx}_frame{f_idx}",
                comp,
                el_map,
                parent_id=f"parent_{p_idx}",
                trajectory_id=f"traj_{p_idx}",
                seed_bytes=f"{p_idx}_{f_idx}".encode(),
            )

    out_dir = tmp_path / "out"
    res = build_manifest_and_splits(dft_root, out_dir, metals_only=True, seed=42)
    assert res["audit"]["cross_contamination_count"] == 0
    assert res["audit"]["total_structures"] == 20

    # Verify manifest.csv has exact T02 schema and all 20 rows
    with Path(res["manifest_path"]).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0].keys()) == MANIFEST_COLUMNS
    assert len(rows) == 20

    split_doc = json.loads(Path(res["split_path"]).read_text(encoding="utf-8"))
    assert split_doc["locked_test"] is True
    assert split_doc["split_hash"] == compute_split_hash(split_doc["splits"])

    # Deterministic repeatability check
    out_dir2 = tmp_path / "out2"
    res2 = build_manifest_and_splits(dft_root, out_dir2, metals_only=True, seed=42)
    split_doc2 = json.loads(Path(res2["split_path"]).read_text(encoding="utf-8"))
    assert split_doc["split_hash"] == split_doc2["split_hash"]

    # Strict locked_test guard
    with pytest.raises(PermissionError):
        load_split_ids(split_doc, "locked_test")
    locked_ids = load_split_ids(split_doc, "locked_test", allow_locked_test=True)
    assert len(locked_ids) > 0
    assert len(load_split_ids(split_doc, "router_dev")) > 0

    # Regression check (review #12): when existing_split_json is None, locked_test rows
    # must NEVER expose fermi_energy_eV and their data_hash must be invariant to hamiltonian.h5 mutation.
    rows_by_id = {r["structure_id"]: r for r in rows}
    for sid in locked_ids:
        assert rows_by_id[sid]["fermi_energy_eV"] == ""
        old_hash = rows_by_id[sid]["data_hash"]
        (dft_root / sid / "hamiltonian.h5").write_bytes(b"MUTATED_TARGET_LOCKED")
        assert compute_structure_hash(dft_root / sid, include_targets=False) == old_hash
    for sid in load_split_ids(split_doc, "router_dev"):
        assert rows_by_id[sid]["fermi_energy_eV"] != ""


def test_shared_parent_across_multiple_trajectories_stays_grouped(tmp_path: Path) -> None:
    """Regression check (review #12): shared parent_id with distinct trajectory_ids must not split."""
    dft_root = tmp_path / "dft"
    # Parent Cu_bulk has two distinct trajectories (300K and 600K); plus 5 independent parents
    _write_mock_structure(
        dft_root,
        "cu_300K_0",
        {"Cu": 2},
        {"Cu": [0, 0, 0, 1, 1, 2]},
        parent_id="Cu_bulk",
        trajectory_id="traj_300K",
        seed_bytes=b"cu300",
    )
    _write_mock_structure(
        dft_root,
        "cu_600K_0",
        {"Cu": 2},
        {"Cu": [0, 0, 0, 1, 1, 2]},
        parent_id="Cu_bulk",
        trajectory_id="traj_600K",
        seed_bytes=b"cu600",
    )
    # Transitive link: different parent_id sharing traj_600K
    _write_mock_structure(
        dft_root,
        "cu_600K_1",
        {"Cu": 2},
        {"Cu": [0, 0, 0, 1, 1, 2]},
        parent_id="Cu_bulk_ext",
        trajectory_id="traj_600K",
        seed_bytes=b"cu600_1",
    )
    for i in range(6):
        _write_mock_structure(
            dft_root,
            f"al_{i}",
            {"Al": i + 1},
            {"Al": [0, 0, 1, 1, 2]},
            parent_id=f"Al_p{i}",
            trajectory_id=f"traj_al_{i}",
            seed_bytes=f"al{i}".encode(),
        )

    res = build_manifest_and_splits(dft_root, tmp_path / "out", metals_only=True, seed=7)
    assert res["audit"]["cross_contamination_count"] == 0
    sp = json.loads(Path(res["split_path"]).read_text(encoding="utf-8"))
    role_of = {sid: role for role, sids in sp["splits"].items() for sid in sids}
    assert role_of["cu_300K_0"] == role_of["cu_600K_0"] == role_of["cu_600K_1"]


def test_infer_toml_templates(tmp_path: Path) -> None:
    t143 = render_deeph_143_infer_toml(
        inputs_dir="/in", outputs_dir="/out", model_dir="/m", dataset_name="mp12k_cu"
    )
    assert "[infer]" in t143
    assert "[process.infer]" not in t143
    assert "jax_memory_preallocate_percent = 70" in t143

    t126 = render_deeph_126_infer_toml(
        inputs_dir="/in", outputs_dir="/out", model_dir="/m", dataset_name="mos2"
    )
    assert "[process.infer]" in t126
    assert "[process.infer.dataloader]" in t126
    assert "jax_memory_preallocate = false" in t126

    p = write_infer_toml(
        tmp_path / "infer.toml",
        deeph_version="1.4.3",
        inputs_dir="/in",
        outputs_dir="/out",
        model_dir="/m",
        dataset_name="mp12k_cu",
    )
    assert p.is_file()
    assert "[infer]" in p.read_text(encoding="utf-8")


def test_cross_contamination_detector_catches_parent_and_hash_leaks() -> None:
    records = [
        {"structure_id": "s1", "parent_id": "pA", "trajectory_id": "t1", "data_hash": "h1"},
        {"structure_id": "s2", "parent_id": "pA", "trajectory_id": "t2", "data_hash": "h2"},
        {"structure_id": "s3", "parent_id": "pB", "trajectory_id": "t3", "data_hash": "h1"},
    ]
    bad_parent_split = {
        "splits": {
            "backbone_train": ["s1"],
            "router_dev": ["s2"],
            "calibration": [],
            "locked_test": [],
        }
    }
    with pytest.raises(ValueError, match="parent_id"):
        verify_no_cross_contamination(records[:2], bad_parent_split)

    bad_hash_split = {
        "splits": {
            "backbone_train": ["s1"],
            "router_dev": ["s3"],
            "calibration": [],
            "locked_test": [],
        }
    }
    with pytest.raises(ValueError, match="data_hash"):
        verify_no_cross_contamination([records[0], records[2]], bad_hash_split)


def test_fixed_split_import_preserves_train_and_locked_test(tmp_path: Path) -> None:
    dft_root = tmp_path / "mp_dft"
    raw_split = {"train": [], "validate": [], "test": []}
    for i in range(6):
        rel = f"mod_{i}/mp-{1000 + i}"
        _write_mock_structure(
            dft_root,
            rel,
            {"Cu": i + 1},
            {"Cu": [0, 0, 0, 1, 1, 2]},
            seed_bytes=f"mp{i}".encode(),
        )
        if i < 2:
            raw_split["train"].append(rel)
        elif i < 5:
            raw_split["validate"].append(rel)
        else:
            raw_split["test"].append(rel)

    sp_file = tmp_path / "dataset_split.json"
    sp_file.write_text(json.dumps(raw_split), encoding="utf-8")

    res = build_manifest_and_splits(dft_root, tmp_path / "out", existing_split_json=sp_file)
    sp_out = json.loads(Path(res["split_path"]).read_text(encoding="utf-8"))
    assert sp_out["splits"]["backbone_train"] == sorted(raw_split["train"])
    assert sp_out["splits"]["locked_test"] == sorted(raw_split["test"])
    assert sorted(sp_out["splits"]["router_dev"] + sp_out["splits"]["calibration"]) == sorted(raw_split["validate"])

    # Locked test row in manifest.csv must NOT leak fermi_energy_eV
    with Path(res["manifest_path"]).open(encoding="utf-8") as f:
        rows = {r["structure_id"]: r for r in csv.DictReader(f)}
    test_sid = raw_split["test"][0]
    assert rows[test_sid]["fermi_energy_eV"] == ""
    assert rows[raw_split["validate"][0]]["fermi_energy_eV"] != ""
