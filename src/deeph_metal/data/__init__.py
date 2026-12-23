"""Data curation, OpenMX valence-electron mapping, and grouped split contracts (T01/T02)."""

from .infer_templates import (
    render_deeph_126_infer_toml,
    render_deeph_143_infer_toml,
    write_infer_toml,
)
from .manifest import (
    D_BAND_METALS,
    MANIFEST_COLUMNS,
    OPENMX_PBE19_ALTERNATES,
    OPENMX_PBE19_VALENCE_ELECTRONS,
    SIMPLE_METALS,
    build_grouped_splits,
    build_manifest_and_splits,
    classify_metal,
    compute_split_hash,
    compute_structure_hash,
    infer_n_electrons,
    load_split_ids,
    parse_poscar_composition,
    verify_no_cross_contamination,
    write_manifest_csv,
    write_split_json,
)

__all__ = [
    "D_BAND_METALS",
    "MANIFEST_COLUMNS",
    "OPENMX_PBE19_ALTERNATES",
    "OPENMX_PBE19_VALENCE_ELECTRONS",
    "SIMPLE_METALS",
    "build_grouped_splits",
    "build_manifest_and_splits",
    "classify_metal",
    "compute_split_hash",
    "compute_structure_hash",
    "infer_n_electrons",
    "load_split_ids",
    "parse_poscar_composition",
    "verify_no_cross_contamination",
    "write_manifest_csv",
    "write_split_json",
]
