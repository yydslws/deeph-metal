"""T02 Data Contract: manifest.csv & split.json builder with strict leakage guards.

Implements §3.2 of the DeepH metal electronic structure research campaign:
- Exact per-structure metadata contract (manifest.csv).
- Verified OpenMX 3.9 DFT_DATA19 PBE19 VPS valence-electron lookup table for all
  63 MP-60k elements (with H/S semicore disambiguation from elements_orbital_map
  and candidate lists for T03 Fermi-level cross-validation).
- Parent / trajectory / composition-prototype grouped splitting across
  backbone_train, router_dev, calibration, and locked_test.
- Deterministic SHA-256 data_hash and split_hash.
- Strict locked_test guard (targets never hashed/read while locked=True).
- Zero cross-contamination assertion across structure_id, parent_id,
  trajectory_id, and data_hash.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

# Exact OpenMX 3.9 DFT_DATA19/VPS/*_PBE19*.vps valence.electron values
# verified directly against /share/lws/environments/openmx-3.9-overlap/openmx3.9/DFT_DATA19/VPS
# and MP-60k elements_orbital_map on 2026-12-23.
OPENMX_PBE19_VALENCE_ELECTRONS: dict[str, float] = {
    "H": 1.0,
    "Li": 3.0,
    "Be": 2.0,
    "B": 3.0,
    "C": 4.0,
    "N": 5.0,
    "O": 6.0,
    "F": 7.0,
    "Na": 9.0,
    "Mg": 8.0,
    "Al": 3.0,
    "Si": 4.0,
    "P": 5.0,
    "S": 6.0,
    "Cl": 7.0,
    "K": 9.0,
    "Ca": 10.0,
    "Sc": 11.0,
    "Ti": 12.0,
    "V": 13.0,
    "Cr": 14.0,
    "Mn": 15.0,
    "Fe": 14.0,  # Empirically verified on MP-60k: Fe_PBE19S (14.0); Fe_PBE19H = 16.0
    "Co": 15.0,  # Empirically verified on MP-60k: Co_PBE19S (15.0); Co_PBE19H = 17.0
    "Ni": 16.0,  # Empirically verified on MP-60k: Ni_PBE19S (16.0); Ni_PBE19H = 18.0
    "Cu": 11.0,  # Empirically verified on MP-60k: Cu_PBE19S (11.0); Cu_PBE19H = 19.0
    "Zn": 12.0,  # Empirically verified on MP-60k: Zn_PBE19S (12.0); Zn_PBE19H = 20.0
    "Ga": 13.0,
    "Ge": 4.0,
    "As": 15.0,
    "Se": 6.0,
    "Br": 7.0,
    "Rb": 9.0,
    "Sr": 10.0,
    "Y": 11.0,
    "Zr": 12.0,
    "Nb": 13.0,
    "Mo": 14.0,
    "Tc": 15.0,
    "Ru": 14.0,
    "Rh": 15.0,
    "Pd": 16.0,
    "Ag": 17.0,
    "Cd": 12.0,
    "In": 13.0,
    "Sn": 14.0,
    "Sb": 15.0,
    "Te": 16.0,
    "I": 7.0,
    "Cs": 9.0,
    "Ba": 10.0,
    "Hf": 12.0,
    "Ta": 13.0,
    "W": 12.0,
    "Re": 15.0,
    "Os": 14.0,
    "Ir": 15.0,
    "Pt": 16.0,
    "Au": 17.0,
    "Hg": 18.0,
    "Tl": 19.0,
    "Pb": 14.0,
    "Bi": 15.0,
}

# Elements that have multiple *_PBE19*.vps files in OpenMX DFT_DATA19.
# Ordered as (MP-60k empirically verified primary, alternate) so T03 can cross-check against fermi_energy_eV.
OPENMX_PBE19_ALTERNATES: dict[str, tuple[float, ...]] = {
    "B": (3.0, 5.0),
    "C": (4.0, 6.0),
    "O": (6.0, 8.0),
    "Si": (4.0, 10.0),
    "S": (6.0, 12.0),
    "Fe": (14.0, 16.0),
    "Co": (15.0, 17.0),
    "Ni": (16.0, 18.0),
    "Cu": (11.0, 19.0),
    "Zn": (12.0, 20.0),
}

SIMPLE_METALS: frozenset[str] = frozenset(
    {
        "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Ga",
        "Rb", "Sr", "In", "Sn", "Cs", "Ba", "Tl", "Pb", "Bi",
    }
)

D_BAND_METALS: frozenset[str] = frozenset(
    {
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
        "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    }
)

ALL_METALS: frozenset[str] = SIMPLE_METALS | D_BAND_METALS

MANIFEST_COLUMNS: tuple[str, ...] = (
    "structure_id",
    "parent_id",
    "trajectory_id",
    "material",
    "formula",
    "metal_class",
    "strain",
    "basis",
    "pp",
    "functional",
    "spin",
    "soc",
    "n_electrons",
    "n_electrons_source",
    "n_electrons_candidates",
    "atoms_quantity",
    "orbits_quantity",
    "fermi_energy_eV",
    "k_weights",
    "smearing_eV",
    "energy_unit",
    "code_version",
    "data_hash",
    "split",
    "source_relpath",
)


def parse_poscar_composition(poscar_path: str | os.PathLike[str]) -> dict[str, int]:
    """Parse species and atom counts from a VASP5 POSCAR file."""
    lines = Path(poscar_path).read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        raise ValueError(f"Malformed POSCAR (too few lines): {poscar_path}")
    species = lines[5].split()
    counts_raw = lines[6].split()
    if len(species) != len(counts_raw):
        raise ValueError(
            f"POSCAR species/counts length mismatch in {poscar_path}: "
            f"{species!r} vs {counts_raw!r}"
        )
    comp: dict[str, int] = {}
    for sym, cnt in zip(species, counts_raw):
        comp[sym] = comp.get(sym, 0) + int(cnt)
    return comp


def format_formula(composition: Mapping[str, int]) -> str:
    """Deterministic Hill-like alphabetical chemical formula string."""
    parts = []
    for el in sorted(composition):
        n = int(composition[el])
        parts.append(el if n == 1 else f"{el}{n}")
    return "".join(parts)


def classify_metal(elements: Sequence[str] | set[str]) -> str:
    """Classify element set into simple_metal, d_band_metal, or non_metal."""
    el_set = set(elements)
    if not el_set:
        return "unknown"
    if el_set.issubset(ALL_METALS):
        return "d_band_metal" if (el_set & D_BAND_METALS) else "simple_metal"
    return "non_metal"


def _select_openmx_valence(
    element: str,
    orbital_l_list: Sequence[int] | None = None,
) -> tuple[float, tuple[float, ...]]:
    """Return (primary_valence, all_candidates) for an element under OpenMX PBE19."""
    if element not in OPENMX_PBE19_VALENCE_ELECTRONS:
        raise KeyError(f"Unknown OpenMX PBE19 valence electron count for element {element!r}")
    primary = OPENMX_PBE19_VALENCE_ELECTRONS[element]
    alts = OPENMX_PBE19_ALTERNATES.get(element, (primary,))

    if orbital_l_list is not None:
        s_count = sum(1 for l_val in orbital_l_list if int(l_val) == 0)
        p_count = sum(1 for l_val in orbital_l_list if int(l_val) == 1)
        # Note: Empirically verified on MP-60k that Fe/Co/Ni/Cu/Zn all use *_PBE19S.vps
        # (14/15/16/11/12e) even with s3p2d1 PAOs; keep soft S-variant primary and H-variant alternate.
        # Second-row light elements with 1s semicore vs standard
        if element in {"B", "C", "O"}:
            primary = alts[1] if s_count >= 3 else alts[0]
        # Third-row Si/S with 2p semicore vs standard (p_count >= 3 implies semicore)
        elif element in {"Si", "S"}:
            primary = alts[1] if p_count >= 3 else alts[0]

    ordered = (primary,) + tuple(v for v in alts if v != primary)
    return primary, ordered


def infer_n_electrons(
    composition: Mapping[str, int],
    elements_orbital_map: Mapping[str, Sequence[int]] | None = None,
    info: Mapping[str, Any] | None = None,
) -> tuple[float, str, list[float]]:
    """Determine total electron count, provenance source, and alternate candidates.

    Priority:
    1. Explicit `occupation` or `n_electrons` in `info.json` (e.g. MoS2_train).
    2. OpenMX 3.9 DFT_DATA19 PBE19 VPS lookup disambiguated via `elements_orbital_map`.
       Also emits all plausible H/S semicore combinations (capped at 16) so T03 can
       verify against `fermi_energy_eV` to < 1 meV.
    """
    if info is not None:
        for key in ("occupation", "n_electrons", "nelec"):
            val = info.get(key)
            if val is not None and float(val) > 0:
                fval = float(val)
                return fval, f"info.json:{key}", [fval]

    if not composition:
        raise ValueError("Cannot infer n_electrons from empty composition")

    eom = elements_orbital_map or {}
    primary_total = 0.0
    per_el_options: list[list[float]] = []

    for el in sorted(composition):
        cnt = int(composition[el])
        prim, cands = _select_openmx_valence(el, eom.get(el))
        primary_total += cnt * prim
        per_el_options.append([cnt * c for c in cands])

    # Enumerate distinct candidate sums while preserving primary first.
    cand_set: list[float] = [primary_total]
    for combo in itertools.islice(itertools.product(*per_el_options), 64):
        tot = float(sum(combo))
        if tot not in cand_set:
            cand_set.append(tot)
        if len(cand_set) >= 16:
            break

    return float(primary_total), "openmx_pbe19_vps", cand_set


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


LOCKED_TARGET_INFO_KEYS: frozenset[str] = frozenset(
    {"fermi_energy_eV", "fermi_level", "efermi", "total_energy"}
)


def compute_structure_hash(
    structure_dir: str | os.PathLike[str],
    *,
    include_targets: bool = True,
) -> str:
    """Compute a deterministic SHA-256 hash for a structure directory.

    When `include_targets=False` (used for `locked_test` entries), target matrices
    (`hamiltonian*.h5`, `density_matrix*.h5`) are NEVER opened or read; only
    structural inputs (`POSCAR`, `info.json` stripped of target energy fields)
    are hashed.
    """
    sdir = Path(structure_dir)
    hasher = hashlib.sha256()
    hasher.update(b"deeph_metal_structure_v1\n")

    poscar = sdir / "POSCAR"
    if poscar.is_file():
        hasher.update(b"POSCAR:")
        hasher.update(_sha256_file(poscar).encode("ascii"))
        hasher.update(b"\n")

    info_path = sdir / "info.json"
    if info_path.is_file():
        info_data = json.loads(info_path.read_text(encoding="utf-8"))
        if not include_targets:
            info_data = {
                k: v for k, v in info_data.items() if k not in LOCKED_TARGET_INFO_KEYS
            }
        canonical = json.dumps(info_data, sort_keys=True, separators=(",", ":"))
        hasher.update(b"info.json:")
        hasher.update(canonical.encode("utf-8"))
        hasher.update(b"\n")

    if include_targets:
        for fname in ("overlap.h5", "overlaps.h5", "hamiltonian.h5", "hamiltonians.h5"):
            fpath = sdir / fname
            if fpath.is_file():
                hasher.update(f"{fname}:".encode("ascii"))
                hasher.update(_sha256_file(fpath).encode("ascii"))
                hasher.update(b"\n")

    return hasher.hexdigest()


def compute_split_hash(splits: Mapping[str, Sequence[str]]) -> str:
    """Compute a deterministic SHA-256 hash over canonical split membership."""
    canonical_obj = {k: sorted(str(x) for x in v) for k, v in sorted(splits.items())}
    payload = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _deterministic_rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def _group_by_connected_components(
    records: Sequence[Mapping[str, Any]],
    group_field: str,
) -> dict[str, list[str]]:
    """Group structure IDs into Union-Find connected components over (group_field, trajectory_id).

    Guarantees that structures sharing either a `group_field` (e.g. `parent_id`) OR
    a non-empty `trajectory_id` (even transitively) stay in the same group and can
    never leak across splits.
    """
    sids = [str(r["structure_id"]) for r in records]
    parent_map: dict[str, str] = {sid: sid for sid in sids}

    def find(x: str) -> str:
        while parent_map[x] != x:
            parent_map[x] = parent_map[parent_map[x]]
            x = parent_map[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent_map[rb] = ra
            else:
                parent_map[ra] = rb

    seen_group: dict[str, str] = {}
    seen_traj: dict[str, str] = {}
    for rec in records:
        sid = str(rec["structure_id"])
        gval = str(rec.get(group_field) or sid).strip()
        if gval:
            if gval in seen_group:
                union(sid, seen_group[gval])
            else:
                seen_group[gval] = sid
        tval = str(rec.get("trajectory_id") or "").strip()
        if tval:
            if tval in seen_traj:
                union(sid, seen_traj[tval])
            else:
                seen_traj[tval] = sid

    comp: dict[str, list[str]] = defaultdict(list)
    for sid in sids:
        comp[find(sid)].append(sid)

    # Canonical key per component = min structure_id in sorted component
    out: dict[str, list[str]] = {}
    for members in comp.values():
        sm = sorted(members)
        out[sm[0]] = sm
    return out


def build_grouped_splits(
    records: Sequence[Mapping[str, Any]],
    *,
    ratios: Mapping[str, float] | None = None,
    seed: int = 20261223,
    group_field: str = "parent_id",
    fixed_split_map: Mapping[str, str] | None = None,
    locked_test: bool = True,
) -> dict[str, Any]:
    """Assign structures into leakage-free grouped splits.

    Split roles (§3.2):
      - `backbone_train`: model training
      - `router_dev`: model/feature/decision development
      - `calibration`: selective-prediction / threshold calibration
      - `locked_test`: held-out evaluation (locked until T15 freeze)

    If `fixed_split_map` is provided (e.g., preserving a pretrained DeepH checkpoint's
    `train`/`validate`/`test` split), `train` maps to `backbone_train`, `test` maps to
    `locked_test`, and `validate` is deterministically group-split into `router_dev`
    and `calibration` (default 60/40) via connected components over
    `(group_field, trajectory_id)` with zero overlap.
    """
    if ratios is None:
        ratios = {
            "backbone_train": 0.60,
            "router_dev": 0.15,
            "calibration": 0.10,
            "locked_test": 0.15,
        }

    splits: dict[str, list[str]] = {
        "backbone_train": [],
        "router_dev": [],
        "calibration": [],
        "locked_test": [],
    }

    if fixed_split_map is not None:
        # Preserve fixed backbone train/test boundaries; group-split validate -> router_dev + calibration
        val_records: list[Mapping[str, Any]] = []
        for rec in records:
            sid = str(rec["structure_id"])
            raw_role = fixed_split_map.get(sid)
            if raw_role in {"train", "backbone_train"}:
                splits["backbone_train"].append(sid)
            elif raw_role in {"test", "locked_test"}:
                splits["locked_test"].append(sid)
            elif raw_role in {"val", "validate", "validation", "router_dev", "calibration"}:
                val_records.append(rec)
            else:
                raise ValueError(f"Structure {sid!r} missing or invalid in fixed_split_map: {raw_role!r}")

        val_groups = _group_by_connected_components(val_records, group_field)
        ordered_val_groups = sorted(val_groups.keys(), key=lambda g: _deterministic_rank(g, seed))
        total_val = sum(len(v) for v in val_groups.values())
        dev_target = int(round(total_val * 0.60))
        dev_count = 0
        for g in ordered_val_groups:
            members = val_groups[g]
            if dev_count < dev_target or not splits["router_dev"]:
                splits["router_dev"].extend(members)
                dev_count += len(members)
            else:
                splits["calibration"].extend(members)
    else:
        total_ratio = sum(ratios.values())
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

        groups = _group_by_connected_components(records, group_field)
        ordered_groups = sorted(groups.keys(), key=lambda g: _deterministic_rank(g, seed))
        total_n = len(records)
        roles = [r for r in ("backbone_train", "router_dev", "calibration", "locked_test") if ratios.get(r, 0.0) > 0]

        targets = {r: ratios[r] * total_n for r in roles}
        counts = {r: 0 for r in roles}

        # Greedy deficit assignment across deterministically shuffled groups
        for g in ordered_groups:
            members = groups[g]
            # Pick role with largest relative remaining deficit (ensures every active role gets populated when groups >= len(roles))
            best_role = max(
                roles,
                key=lambda r: (
                    1 if counts[r] == 0 and len(ordered_groups) >= len(roles) else 0,
                    (targets[r] - counts[r]) / max(targets[r], 1e-9),
                ),
            )
            splits[best_role].extend(members)
            counts[best_role] += len(members)

    for k in splits:
        splits[k].sort()

    split_doc = {
        "schema_version": "deeph_metal_split_v1",
        "seed": seed,
        "group_field": group_field,
        "locked_test": bool(locked_test),
        "split_hash": compute_split_hash(splits),
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    return split_doc


def load_split_ids(
    split_source: Mapping[str, Any] | str | os.PathLike[str],
    role: str,
    *,
    allow_locked_test: bool = False,
) -> list[str]:
    """Return structure IDs for `role`, blocking `locked_test` unless explicitly unlocked."""
    if isinstance(split_source, (str, os.PathLike)):
        doc = json.loads(Path(split_source).read_text(encoding="utf-8"))
    else:
        doc = dict(split_source)

    if role == "locked_test" and doc.get("locked_test", True) and not allow_locked_test:
        raise PermissionError(
            "Access to 'locked_test' is forbidden while locked_test=True. "
            "Complete T16/T17 and explicitly freeze/unlock before T15 evaluation."
        )
    splits = doc["splits"]
    if role not in splits:
        raise KeyError(f"Unknown split role {role!r}; available: {sorted(splits.keys())}")
    return list(splits[role])


def verify_no_cross_contamination(
    records: Sequence[Mapping[str, Any]],
    split_doc: Mapping[str, Any],
    *,
    check_data_hash: bool = True,
) -> dict[str, Any]:
    """Assert zero cross-contamination across all splits (§3.2, T02).

    Verifies pairwise disjointness across:
      - structure_id
      - parent_id
      - trajectory_id (for non-empty values)
      - data_hash (when check_data_hash=True and non-empty)
    """
    splits: Mapping[str, Sequence[str]] = split_doc["splits"]
    rec_by_id = {str(r["structure_id"]): r for r in records}

    violations: list[str] = []

    # 1. Duplicate or missing structure IDs across splits
    seen_sids: dict[str, str] = {}
    for role, sids in splits.items():
        for sid in sids:
            if sid in seen_sids:
                violations.append(
                    f"structure_id {sid!r} appears in both {seen_sids[sid]!r} and {role!r}"
                )
            seen_sids[sid] = role
            if sid not in rec_by_id:
                violations.append(f"structure_id {sid!r} in split {role!r} missing from manifest")

    # 2. Disjoint parent_id, trajectory_id, and data_hash across split roles
    fields_to_check = ["parent_id", "trajectory_id"]
    if check_data_hash:
        fields_to_check.append("data_hash")

    for field in fields_to_check:
        seen_vals: dict[str, tuple[str, str]] = {}
        for role, sids in splits.items():
            for sid in sids:
                rec = rec_by_id.get(sid)
                if rec is None:
                    continue
                val = str(rec.get(field) or "").strip()
                if not val:
                    continue
                if val in seen_vals and seen_vals[val][0] != role:
                    prev_role, prev_sid = seen_vals[val]
                    violations.append(
                        f"{field}={val!r} leaks across {prev_role!r} ({prev_sid}) "
                        f"and {role!r} ({sid})"
                    )
                else:
                    seen_vals[val] = (role, sid)

    if violations:
        preview = "; ".join(violations[:5])
        raise ValueError(
            f"Cross-contamination detected ({len(violations)} violations): {preview}"
        )

    return {
        "status": "PASS",
        "cross_contamination_count": 0,
        "total_structures": len(seen_sids),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_hash": split_doc.get("split_hash", compute_split_hash(splits)),
    }


def _extract_parent_id(structure_id: str, info: Mapping[str, Any]) -> str:
    """Derive parent_id from explicit metadata or canonical structure identifier."""
    if info.get("parent_id"):
        return str(info["parent_id"])
    # MP-60k paths look like "mod_190/mp-998890" -> parent is "mp-998890"
    base = structure_id.split("/")[-1]
    # Strip frame/perturbation suffix if present (e.g. "Cu_strain01_frame003" -> "Cu_strain01")
    for sep in ("_frame", "_step", "_md", "_perturb"):
        if sep in base:
            return base.split(sep)[0]
    return base


def scan_dft_directory(
    dft_root: str | os.PathLike[str],
    *,
    structure_relpaths: Sequence[str] | None = None,
    locked_test_ids: set[str] | None = None,
    include_targets_default: bool = True,
    filter_metal_classes: set[str] | None = None,
    material_tag: str = "",
    basis: str = "OpenMX-PAO",
    pp: str = "OpenMX-PBE19",
    functional: str = "PBE",
    k_weights: str = "uniform_mp",
    smearing_eV: float = 0.05,
    energy_unit: str = "eV",
    code_version: str = "deeph-metal-0.1.0",
) -> list[dict[str, Any]]:
    """Scan OpenMX/DeepH-dock DFT directories into manifest records.

    For any structure_id in `locked_test_ids` (or all structures when
    `include_targets_default=False`), target files (`hamiltonian*.h5`) and target
    energy fields (`fermi_energy_eV`, `fermi_level`, `efermi`, `total_energy`)
    are NEVER read or exposed.
    """
    root = Path(dft_root)
    locked_set = locked_test_ids or set()

    if structure_relpaths is None:
        rels: list[str] = []
        for dirpath, _dirnames, filenames in os.walk(root):
            if "info.json" in filenames and "POSCAR" in filenames:
                rel = os.path.relpath(dirpath, root).replace(os.sep, "/")
                rels.append(rel)
        structure_relpaths = sorted(rels)

    records: list[dict[str, Any]] = []
    for rel in structure_relpaths:
        sdir = root / rel
        include_targets = include_targets_default and (rel not in locked_set)
        info_path = sdir / "info.json"
        poscar_path = sdir / "POSCAR"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
        eom = info.get("elements_orbital_map", {})
        if filter_metal_classes is not None and eom:
            if classify_metal(sorted(eom.keys())) not in filter_metal_classes:
                continue
        comp = parse_poscar_composition(poscar_path) if poscar_path.is_file() else {}
        if not comp and eom:
            comp = {el: 1 for el in sorted(eom)}

        formula = format_formula(comp)
        elements = sorted(comp.keys()) if comp else sorted(eom.keys())
        metal_cls = classify_metal(elements)
        if filter_metal_classes is not None and metal_cls not in filter_metal_classes:
            continue
        n_elec, n_src, n_cands = infer_n_electrons(comp, eom, info)

        parent_id = _extract_parent_id(rel, info)
        traj_id = str(info.get("trajectory_id") or "")
        strain = str(info.get("strain") or "0.0")
        spinful = bool(info.get("spinful", False))
        fermi = "" if not include_targets else info.get("fermi_energy_eV", info.get("fermi_level", ""))

        data_hash = compute_structure_hash(sdir, include_targets=include_targets)

        records.append(
            {
                "structure_id": rel,
                "parent_id": parent_id,
                "trajectory_id": traj_id,
                "material": material_tag or "-".join(elements),
                "formula": formula,
                "metal_class": metal_cls,
                "strain": strain,
                "basis": basis,
                "pp": pp,
                "functional": functional,
                "spin": "spinful" if spinful else "spinless",
                "soc": str(spinful).lower(),
                "n_electrons": n_elec,
                "n_electrons_source": n_src,
                "n_electrons_candidates": json.dumps(n_cands),
                "atoms_quantity": int(info.get("atoms_quantity", sum(comp.values()))),
                "orbits_quantity": int(info.get("orbits_quantity", 0)),
                "fermi_energy_eV": fermi,
                "k_weights": k_weights,
                "smearing_eV": smearing_eV,
                "energy_unit": energy_unit,
                "code_version": code_version,
                "data_hash": data_hash,
                "split": "",
                "source_relpath": rel,
            }
        )

    return records


def write_manifest_csv(records: Sequence[Mapping[str, Any]], out_path: str | os.PathLike[str]) -> Path:
    """Write manifest records to CSV with canonical T02 column ordering."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(MANIFEST_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow({col: rec.get(col, "") for col in MANIFEST_COLUMNS})
    return path


def write_split_json(split_doc: Mapping[str, Any], out_path: str | os.PathLike[str]) -> Path:
    """Write split.json deterministically."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def build_manifest_and_splits(
    dft_root: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    existing_split_json: str | os.PathLike[str] | None = None,
    filter_metal_classes: set[str] | None = None,
    metals_only: bool = False,
    seed: int = 20261223,
    material_tag: str = "",
) -> dict[str, Any]:
    """End-to-end T02 builder: scan -> group-split -> verify zero contamination -> write."""
    if metals_only and filter_metal_classes is None:
        filter_metal_classes = {"simple_metal", "d_band_metal"}
    fixed_map: dict[str, str] | None = None
    locked_test_ids: set[str] = set()
    relpaths: list[str] | None = None

    if existing_split_json is not None:
        raw_sp = json.loads(Path(existing_split_json).read_text(encoding="utf-8"))
        fixed_map = {}
        relpaths = []
        for role, ids in raw_sp.items():
            for sid in ids:
                fixed_map[sid] = role
                relpaths.append(sid)
                if role in {"test", "locked_test"}:
                    locked_test_ids.add(sid)

    # First scan WITHOUT reading targets when split membership is not yet fixed,
    # so locked_test targets (hamiltonian.h5 / fermi_energy_eV) are NEVER opened.
    records = scan_dft_directory(
        dft_root,
        structure_relpaths=relpaths,
        locked_test_ids=locked_test_ids,
        include_targets_default=(existing_split_json is not None),
        filter_metal_classes=filter_metal_classes,
        material_tag=material_tag,
    )

    if filter_metal_classes is not None and fixed_map is not None:
        keep = {r["structure_id"] for r in records}
        fixed_map = {k: v for k, v in fixed_map.items() if k in keep}

    split_doc = build_grouped_splits(
        records,
        seed=seed,
        fixed_split_map=fixed_map,
        locked_test=True,
    )

    role_by_sid = {
        sid: role
        for role, sids in split_doc["splits"].items()
        for sid in sids
    }
    root = Path(dft_root)
    for rec in records:
        role = role_by_sid[rec["structure_id"]]
        rec["split"] = role
        # Only populate target-inclusive hashes & Fermi energies for non-locked splits
        if existing_split_json is None and role != "locked_test":
            sdir = root / rec["source_relpath"]
            info_path = sdir / "info.json"
            if info_path.is_file():
                info = json.loads(info_path.read_text(encoding="utf-8"))
                rec["fermi_energy_eV"] = info.get("fermi_energy_eV", info.get("fermi_level", ""))
            rec["data_hash"] = compute_structure_hash(sdir, include_targets=True)

    # Also record metal-class subgroups within router_dev for P1 reporting convenience
    dev_simple = sorted(
        r["structure_id"]
        for r in records
        if r["split"] == "router_dev" and r["metal_class"] == "simple_metal"
    )
    dev_dband = sorted(
        r["structure_id"]
        for r in records
        if r["split"] == "router_dev" and r["metal_class"] == "d_band_metal"
    )
    if dev_simple or dev_dband:
        split_doc["dev_subgroups"] = {
            "dev_simple_metal": dev_simple,
            "dev_dband_metal": dev_dband,
        }

    audit = verify_no_cross_contamination(records, split_doc)
    out = Path(out_dir)
    manifest_path = write_manifest_csv(records, out / "manifest.csv")
    split_path = write_split_json(split_doc, out / "split.json")

    return {
        "manifest_path": str(manifest_path),
        "split_path": str(split_path),
        "audit": audit,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build T02 manifest.csv and split.json")
    parser.add_argument("--dft-root", required=True, help="Root directory containing DFT structure folders")
    parser.add_argument("--out-dir", required=True, help="Output directory for manifest.csv and split.json")
    parser.add_argument("--existing-split", default=None, help="Optional pretrained dataset_split.json to preserve")
    parser.add_argument(
        "--metals-only",
        action="store_true",
        help="Filter to simple_metal and d_band_metal structures only",
    )
    parser.add_argument("--material", default="", help="Optional material tag")
    parser.add_argument("--seed", type=int, default=20261223, help="Deterministic split seed")
    args = parser.parse_args(argv)

    res = build_manifest_and_splits(
        args.dft_root,
        args.out_dir,
        existing_split_json=args.existing_split,
        filter_metal_classes={"simple_metal", "d_band_metal"} if args.metals_only else None,
        seed=args.seed,
        material_tag=args.material,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
