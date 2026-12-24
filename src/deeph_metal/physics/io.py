"""DeepH-v0 and DeepH-v1/OpenMX HDF5/NPZ loader with strict physical integrity checks.

Supports:
- DeepH-v0 (`orbital_types.dat`, `lat.dat`, `rlat.dat`, `site_positions.dat`,
  `element.dat`, `info.json`, `hamiltonians.h5` / `hamiltonians_pred.h5`, `overlaps.h5`)
- DeepH-v1 / DeepH-pack (`POSCAR`, `info.json`, `hamiltonian.h5` / `hamiltonian_pred.h5` /
  `hamiltonians_pred.h5`, `overlap.h5` in CSR chunked format)
- Optional `.npz` equivalents for h5py-free synthetic testing

Key safety invariants (§3.2):
- NEVER silently symmetrize H(R) or S(R): raw Hermiticity residuals are always computed
  and recorded *before* any optional explicit symmetrization.
- Auto-detect spinful overlap layout (spatial-only vs pre-doubled) and orbital-ordering
  convention (`openmx` vs `wiki` / DeepH-dock).
- Flag split `split_hkb` shards (`*_part*.h5`) and `fermi_energy_eV == 0.0` sentinels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

try:
    import h5py  # type: ignore

    HAS_H5PY = True
except ImportError:  # pragma: no cover
    h5py = None
    HAS_H5PY = False


class DeepHIOError(RuntimeError):
    """Base error for DeepH I/O and format validation."""


class DeepHFormatError(DeepHIOError):
    """Raised when input files or array shapes violate DeepH-v0/v1 format."""


class HermiticityError(DeepHIOError):
    """Raised when H(R) or S(R) exceeds the allowed raw Hermiticity residual."""


def openmx_to_wiki_permutation(l: int) -> np.ndarray:
    """Return DeepH-dock BASIS_TRANS_OPENMX2WIKI permutation for angular momentum l.

    v1 (`wiki`) orbital k of shell l corresponds to OpenMX orbital `perm[k]`.
    """
    if l < 0:
        raise ValueError(f"Angular momentum l must be >= 0, got {l}")
    if l == 0:
        return np.array([0], dtype=np.int64)
    if l == 1:
        return np.array([1, 2, 0], dtype=np.int64)
    if l == 2:
        return np.array([2, 4, 0, 3, 1], dtype=np.int64)
    return np.concatenate([np.arange(2 * l, -1, -2, dtype=np.int64), np.arange(1, 2 * l, 2, dtype=np.int64)])


def build_orbital_order_permutation(
    ls_per_atom: Sequence[Sequence[int]],
    *,
    spinful: bool = False,
    src_order: str = "openmx",
    dst_order: str = "wiki",
) -> np.ndarray:
    """Build full AO index permutation mapping `src_order` -> `dst_order`.

    If `perm = build_orbital_order_permutation(...)`, then transforming a matrix `M`
    from `src_order` to `dst_order` is `M[np.ix_(perm, perm)]`.
    """
    src = src_order.strip().lower()
    dst = dst_order.strip().lower()
    n_spatial_total = sum(sum(2 * int(l_val) + 1 for l_val in atom_ls) for atom_ls in ls_per_atom)
    n_ao = n_spatial_total * (2 if spinful else 1)
    if src == dst:
        return np.arange(n_ao, dtype=np.int64)
    if {src, dst} != {"openmx", "wiki"}:
        raise ValueError(f"Unsupported orbital order conversion: {src_order!r} -> {dst_order!r}")

    perm_parts: list[np.ndarray] = []
    offset = 0
    for atom_ls in ls_per_atom:
        atom_spatial = sum(2 * int(l_val) + 1 for l_val in atom_ls)
        n_spin_blocks = 2 if spinful else 1
        for s_idx in range(n_spin_blocks):
            blk_off = offset + s_idx * atom_spatial
            loc = 0
            for l_val in atom_ls:
                l_int = int(l_val)
                dim = 2 * l_int + 1
                p_o2w = openmx_to_wiki_permutation(l_int)
                if src == "openmx" and dst == "wiki":
                    p = p_o2w
                else:
                    p = np.argsort(p_o2w).astype(np.int64)
                perm_parts.append(blk_off + loc + p)
                loc += dim
        offset += atom_spatial * n_spin_blocks
    return np.concatenate(perm_parts) if perm_parts else np.zeros(0, dtype=np.int64)


def read_complex_array(arr: Any) -> np.ndarray:
    """Read real/complex HDF5 dataset, including DeepH compound `{'r', 'i'}` dtypes."""
    data = np.asarray(arr[...])
    if data.dtype.names:
        names = set(data.dtype.names)
        if {"r", "i"}.issubset(names):
            return np.asarray(data["r"], dtype=np.float64) + 1j * np.asarray(data["i"], dtype=np.float64)
        if {"real", "imag"}.issubset(names):
            return np.asarray(data["real"], dtype=np.float64) + 1j * np.asarray(data["imag"], dtype=np.float64)
        raise DeepHFormatError(f"Unsupported compound HDF5 dtype fields: {data.dtype.names}")
    return np.asarray(data, dtype=np.complex128)


@dataclass
class HermiticityReport:
    """Raw Hermiticity check report for real-space operator blocks M(R)."""

    max_residual: float
    rms_residual: float
    missing_conjugate_pairs: int
    n_cells: int
    worst_cell: tuple[int, int, int] | None = None


def check_hermiticity(blocks: Mapping[tuple[int, int, int], sp.csc_matrix | np.ndarray]) -> HermiticityReport:
    """Compute raw Hermiticity residual max_R ||M(R) - M(-R)^H||_max without modifying blocks."""
    max_diff = 0.0
    sq_sum = 0.0
    total_entries = 0
    missing_pairs = 0
    worst_cell: tuple[int, int, int] | None = None

    for r, raw_mat in blocks.items():
        mat = sp.csc_matrix(raw_mat, dtype=np.complex128) if not sp.issparse(raw_mat) else raw_mat.tocsc()
        nr = (-int(r[0]), -int(r[1]), -int(r[2]))
        if nr not in blocks:
            val = float(np.max(np.abs(mat.data))) if mat.nnz > 0 else 0.0
            if val > 1e-12:
                missing_pairs += 1
            if val > max_diff:
                max_diff = val
                worst_cell = r
            if mat.nnz > 0:
                sq_sum += float(np.sum(np.abs(mat.data) ** 2))
                total_entries += int(mat.nnz)
            continue
        other = blocks[nr]
        other_csc = sp.csc_matrix(other, dtype=np.complex128) if not sp.issparse(other) else other.tocsc()
        diff = (mat - other_csc.getH()).tocsc()
        diff.eliminate_zeros()
        if diff.nnz > 0:
            abs_data = np.abs(diff.data)
            val = float(np.max(abs_data))
            if val > max_diff:
                max_diff = val
                worst_cell = r
            sq_sum += float(np.sum(abs_data**2))
            total_entries += int(diff.nnz)

    rms = float(np.sqrt(sq_sum / total_entries)) if total_entries > 0 else 0.0
    return HermiticityReport(
        max_residual=max_diff,
        rms_residual=rms,
        missing_conjugate_pairs=missing_pairs,
        n_cells=len(blocks),
        worst_cell=worst_cell,
    )


def symmetrize_blocks(
    blocks: Mapping[tuple[int, int, int], sp.csc_matrix],
) -> dict[tuple[int, int, int], sp.csc_matrix]:
    """Return explicitly Hermitized copy M_sym(R) = 0.5 * (M(R) + M(-R)^H)."""
    all_cells: set[tuple[int, int, int]] = set()
    for r in blocks:
        all_cells.add(r)
        all_cells.add((-r[0], -r[1], -r[2]))
    out: dict[tuple[int, int, int], sp.csc_matrix] = {}
    sample = next(iter(blocks.values()), None)
    shape = sample.shape if sample is not None else (0, 0)
    for r in sorted(all_cells):
        nr = (-r[0], -r[1], -r[2])
        m_r = blocks.get(r)
        m_nr = blocks.get(nr)
        if m_r is None and m_nr is None:
            continue
        if m_r is None:
            sym = 0.5 * m_nr.getH().tocsc()
        elif m_nr is None:
            sym = 0.5 * m_r.tocsc()
        else:
            sym = 0.5 * (m_r.tocsc() + m_nr.getH().tocsc())
        sym.eliminate_zeros()
        if sym.nnz > 0 or r == (0, 0, 0):
            out[r] = sym if sym.shape == shape else sp.csc_matrix(sym, shape=shape, dtype=np.complex128)
    return out


@dataclass
class DeepHStructure:
    """In-memory representation of a DeepH real-space tight-binding Hamiltonian & overlap."""

    n_ao: int
    counts: list[int]
    ls_per_atom: list[list[int]]
    species_per_atom: list[str]
    lattice: np.ndarray  # (3, 3), columns are direct lattice vectors a1, a2, a3 (Angstrom)
    rlat: np.ndarray  # (3, 3), columns are reciprocal vectors b1, b2, b3 (1/Angstrom)
    site_positions: np.ndarray  # (3, n_atoms) in Angstrom
    H_R: dict[tuple[int, int, int], sp.csc_matrix]
    S_R: dict[tuple[int, int, int], sp.csc_matrix]
    spinful: bool = False
    orthogonal_basis: bool = False
    fermi_energy_eV: float | None = None
    fermi_energy_is_zero_sentinel: bool = False
    n_electrons: float | None = None
    source_format: str = "synthetic"
    source_dir: str = ""
    h_filename: str = ""
    s_filename: str = ""
    orbital_order: str = "unknown"
    spinful_overlap_expanded: bool = False
    overlap_spin_layout: str = "spinless"
    raw_h_hermiticity: HermiticityReport = field(
        default_factory=lambda: HermiticityReport(0.0, 0.0, 0, 0, None)
    )
    raw_s_hermiticity: HermiticityReport = field(
        default_factory=lambda: HermiticityReport(0.0, 0.0, 0, 0, None)
    )
    symmetrized: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_atoms(self) -> int:
        return len(self.counts)

    @property
    def raw_h_hermitian_residual_eV(self) -> float:
        return float(self.raw_h_hermiticity.max_residual)

    @property
    def raw_s_hermitian_residual(self) -> float:
        return float(self.raw_s_hermiticity.max_residual)


def _check_for_shards(directory: Path) -> None:
    shards = sorted(
        p.name
        for p in directory.iterdir()
        if p.is_file()
        and p.name.endswith(".h5")
        and "_part" in p.name
        and (p.name.startswith("hamiltonian") or p.name.startswith("overlap"))
    )
    if shards:
        raise DeepHFormatError(
            f"Split DeepH shards (split_hkb) detected in {directory}: {shards[:4]}. "
            "Merge shards before evaluation."
        )


def _require_h5py(path: Path) -> Any:
    if not HAS_H5PY or h5py is None:
        raise DeepHFormatError(
            f"Cannot read HDF5 file {path} because `h5py` is not installed in this Python environment."
        )
    return h5py


def _detect_orbital_order(info: Mapping[str, Any], default_order: str) -> str:
    for key in ("orbital_order", "basis_order", "orbital_convention", "convention"):
        val = info.get(key)
        if isinstance(val, str) and val.strip():
            low = val.strip().lower()
            if "wiki" in low:
                return "wiki"
            if "openmx" in low:
                return "openmx"
            return low
    code = str(info.get("dft_code", info.get("code", ""))).strip().lower()
    if code == "openmx" and default_order == "openmx":
        return "openmx"
    return default_order


def _extract_fermi_and_electrons(info: Mapping[str, Any]) -> tuple[float | None, bool, float | None]:
    ef_raw = info.get("fermi_energy_eV", info.get("fermi_level"))
    ef: float | None = None
    zero_sentinel = False
    if ef_raw is not None:
        ef = float(ef_raw)
        if abs(ef) == 0.0:
            zero_sentinel = True

    ne_raw = info.get("n_electrons", info.get("occupation", info.get("n_valence")))
    n_elec = float(ne_raw) if ne_raw is not None else None
    return ef, zero_sentinel, n_elec


def _parse_poscar(
    poscar_path: Path,
    elements_orbital_map: Mapping[str, Sequence[int]],
) -> tuple[np.ndarray, np.ndarray, list[str], list[list[int]]]:
    lines = poscar_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 9:
        raise DeepHFormatError(f"POSCAR too short in {poscar_path}")
    scale = float(lines[1].split()[0])
    lat_rows = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)], dtype=np.float64)
    lattice = lat_rows.T  # columns are a1, a2, a3
    if scale < 0:
        vol = abs(float(np.linalg.det(lattice)))
        scale = float(np.cbrt(-scale / vol))
    lattice = lattice * scale

    elements = lines[5].split()
    amounts = [int(x) for x in lines[6].split()]
    if len(elements) != len(amounts):
        raise DeepHFormatError(f"POSCAR element/count mismatch in {poscar_path}")

    species_per_atom: list[str] = []
    ls_per_atom: list[list[int]] = []
    for el, amt in zip(elements, amounts):
        if el not in elements_orbital_map:
            raise DeepHFormatError(f"Element '{el}' missing from info.json elements_orbital_map")
        for _ in range(amt):
            species_per_atom.append(el)
            ls_per_atom.append([int(lv) for lv in elements_orbital_map[el]])

    n_atoms = len(species_per_atom)
    mode_idx = 8 if lines[7].strip().lower().startswith("s") else 7
    mode_char = lines[mode_idx].strip().lower()
    if len(lines) < mode_idx + 1 + n_atoms:
        raise DeepHFormatError(f"POSCAR missing atomic coordinates in {poscar_path}")
    coords = np.array(
        [[float(x) for x in lines[mode_idx + 1 + a].split()[:3]] for a in range(n_atoms)],
        dtype=np.float64,
    ).T
    site_positions = lattice @ coords if mode_char.startswith("d") else scale * coords
    return lattice, site_positions, species_per_atom, ls_per_atom


def _normalize_v1_csr(
    pairs: np.ndarray,
    bounds: np.ndarray,
    shapes: np.ndarray,
    entries_len: int,
    path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pairs = np.asarray(pairs, dtype=np.int64)
    bounds = np.asarray(bounds, dtype=np.int64).ravel()
    shapes = np.asarray(shapes, dtype=np.int64)
    if pairs.ndim != 2:
        raise DeepHFormatError(f"Invalid atom_pairs ndim={pairs.ndim} in {path}")
    if pairs.shape[0] == 5 and pairs.shape[1] != 5:
        pairs = pairs.T
    elif pairs.shape[1] != 5:
        raise DeepHFormatError(f"Invalid atom_pairs shape {pairs.shape} in {path}")

    n_blocks = pairs.shape[0]
    if len(bounds) != n_blocks + 1:
        raise DeepHFormatError(f"chunk_boundaries length {len(bounds)} != {n_blocks + 1} in {path}")
    if bounds[0] != 0 or bounds[-1] != entries_len:
        raise DeepHFormatError(
            f"chunk_boundaries endpoints [{bounds[0]}, {bounds[-1]}] != [0, {entries_len}] in {path}"
        )
    if shapes.ndim != 2:
        raise DeepHFormatError(f"Invalid chunk_shapes ndim={shapes.ndim} in {path}")
    if shapes.shape == (2, n_blocks) and shapes.shape != (n_blocks, 2):
        shapes = shapes.T
    elif shapes.shape != (n_blocks, 2):
        raise DeepHFormatError(f"Invalid chunk_shapes shape {shapes.shape} in {path}")
    return pairs, bounds, shapes


def _assemble_v1_blocks(
    pairs: np.ndarray,
    bounds: np.ndarray,
    shapes: np.ndarray,
    entries_1d: np.ndarray,
    orbital_counts: list[int],
    spinful: bool,
    *,
    overlap: bool = False,
    path: str = "",
) -> tuple[dict[tuple[int, int, int], sp.csc_matrix], bool, str]:
    entries_1d = np.asarray(entries_1d, dtype=np.complex128).ravel()
    pairs, bounds, shapes = _normalize_v1_csr(pairs, bounds, shapes, len(entries_1d), path)
    counts = [c * (2 if spinful else 1) for c in orbital_counts]
    starts = np.cumsum([0] + counts)
    n_ao = int(starts[-1])

    by_cell: dict[tuple[int, int, int], list[int]] = {}
    for k in range(pairs.shape[0]):
        r = (int(pairs[k, 0]), int(pairs[k, 1]), int(pairs[k, 2]))
        by_cell.setdefault(r, []).append(k)

    expanded_any = False
    layout = "spinless" if not spinful else ("pre_doubled" if overlap else "spinful")

    blocks: dict[tuple[int, int, int], sp.csc_matrix] = {}
    for r, keys in by_cell.items():
        k0 = keys[0]
        i0, j0 = int(pairs[k0, 3]), int(pairs[k0, 4])
        if not (0 <= i0 < len(counts) and 0 <= j0 < len(counts)):
            raise DeepHFormatError(f"Atom index out of range ({i0}, {j0}) in {path}")
        already_doubled = bool(spinful and overlap and tuple(shapes[k0]) == (counts[i0], counts[j0]))
        copies = 2 if (spinful and overlap and not already_doubled) else 1
        if copies == 2:
            expanded_any = True
            layout = "spatial_expanded"

        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vals_list: list[np.ndarray] = []
        seen_pairs: set[tuple[int, int]] = set()
        for k in keys:
            i, j = int(pairs[k, 3]), int(pairs[k, 4])
            if (i, j) in seen_pairs:
                raise DeepHFormatError(f"Duplicate atom pair ({i}, {j}) in cell {r} in {path}")
            seen_pairs.add((i, j))
            nr, nc = int(shapes[k, 0]), int(shapes[k, 1])
            expected = (counts[i] // copies, counts[j] // copies)
            if (nr, nc) != expected or nr * nc != int(bounds[k + 1] - bounds[k]):
                raise DeepHFormatError(
                    f"Block {k} shape {(nr, nc)} != expected {expected} (len={bounds[k+1]-bounds[k]}) in {path}"
                )
            blk = entries_1d[bounds[k] : bounds[k + 1]].reshape(nr, nc)
            for s in range(copies):
                r_off = int(starts[i]) + s * nr
                c_off = int(starts[j]) + s * nc
                rr, cc = np.meshgrid(
                    np.arange(r_off, r_off + nr, dtype=np.int64),
                    np.arange(c_off, c_off + nc, dtype=np.int64),
                    indexing="ij",
                )
                rows_list.append(rr.ravel())
                cols_list.append(cc.ravel())
                vals_list.append(blk.ravel())

        if rows_list:
            mat = sp.csc_matrix(
                (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
                shape=(n_ao, n_ao),
                dtype=np.complex128,
            )
            mat.eliminate_zeros()
        else:
            mat = sp.csc_matrix((n_ao, n_ao), dtype=np.complex128)
        blocks[r] = mat

    return blocks, expanded_any, layout


def detect_deeph_format(directory: str | Path) -> str:
    """Detect whether directory is `deeph_v1` or `deeph_v0`."""
    d = Path(directory)
    if not d.is_dir():
        raise DeepHFormatError(f"Input path is not a directory: {d}")
    _check_for_shards(d)
    if (d / "POSCAR").is_file() and any(
        (d / fn).is_file()
        for fn in ("hamiltonian.h5", "hamiltonian_pred.h5", "hamiltonians_pred.h5", "hamiltonian.npz")
    ):
        return "deeph_v1"
    if (d / "orbital_types.dat").is_file() and any(
        (d / fn).is_file()
        for fn in ("hamiltonians.h5", "hamiltonians_pred.h5", "hamiltonian.h5", "hamiltonians.npz")
    ):
        return "deeph_v0"
    raise DeepHFormatError(
        f"Unrecognized DeepH directory layout in {d}. "
        "Expected DeepH-v1 (POSCAR + hamiltonian*.h5) or DeepH-v0 (orbital_types.dat + hamiltonians*.h5)."
    )


def _select_h_file(d: Path, candidates: Sequence[str], explicit: str | None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if not p.is_absolute():
            p = d / explicit
        if not p.is_file():
            raise DeepHFormatError(f"Explicit Hamiltonian file not found: {p}")
        return p
    for fn in candidates:
        p = d / fn
        if p.is_file():
            return p
    raise DeepHFormatError(f"No Hamiltonian file found in {d} (checked {list(candidates)})")


def _select_s_file(d: Path, candidates: Sequence[str], explicit: str | None) -> Path | None:
    if explicit is not None:
        p = Path(explicit)
        if not p.is_absolute():
            p = d / explicit
        if not p.is_file():
            raise DeepHFormatError(f"Explicit overlap file not found: {p}")
        return p
    for fn in candidates:
        p = d / fn
        if p.is_file():
            return p
    return None


def _load_v0_blocks_from_h5(
    path: Path,
    counts: list[int],
    starts: np.ndarray,
    n_ao: int,
    *,
    spinful: bool = False,
    overlap: bool = False,
) -> tuple[dict[tuple[int, int, int], sp.csc_matrix], bool, str]:
    h5 = _require_h5py(path)
    dense: dict[tuple[int, int, int], np.ndarray] = {}
    expanded_any = False
    layout = "spinless" if not spinful else ("pre_doubled" if overlap else "spinful")

    with h5.File(path, "r") as f:
        for key in f.keys():
            v = json.loads(key)
            r = (int(v[0]), int(v[1]), int(v[2]))
            i, j = int(v[3]) - 1, int(v[4]) - 1
            if not (0 <= i < len(counts) and 0 <= j < len(counts)):
                raise DeepHFormatError(f"1-based atom indices ({v[3]}, {v[4]}) out of range in {path}")
            blk = read_complex_array(f[key])
            if spinful and overlap and blk.shape == (counts[i] // 2, counts[j] // 2):
                blk = la.block_diag(blk, blk)
                expanded_any = True
                layout = "spatial_expanded"
            if blk.shape != (counts[i], counts[j]):
                raise DeepHFormatError(
                    f"DeepH-v0 block {key} shape {blk.shape} != expected {(counts[i], counts[j])} in {path}"
                )
            mat = dense.setdefault(r, np.zeros((n_ao, n_ao), dtype=np.complex128))
            mat[starts[i] : starts[i + 1], starts[j] : starts[j + 1]] = blk

    blocks = {r: sp.csc_matrix(m) for r, m in dense.items()}
    for m in blocks.values():
        m.eliminate_zeros()
    return blocks, expanded_any, layout


def _load_v0_blocks_from_npz(
    path: Path,
    counts: list[int],
    starts: np.ndarray,
    n_ao: int,
    *,
    spinful: bool = False,
    overlap: bool = False,
) -> tuple[dict[tuple[int, int, int], sp.csc_matrix], bool, str]:
    dense: dict[tuple[int, int, int], np.ndarray] = {}
    expanded_any = False
    layout = "spinless" if not spinful else ("pre_doubled" if overlap else "spinful")
    with np.load(path) as f:
        for key in f.files:
            v = json.loads(key)
            r = (int(v[0]), int(v[1]), int(v[2]))
            i, j = int(v[3]) - 1, int(v[4]) - 1
            blk = np.asarray(f[key], dtype=np.complex128)
            if spinful and overlap and blk.shape == (counts[i] // 2, counts[j] // 2):
                blk = la.block_diag(blk, blk)
                expanded_any = True
                layout = "spatial_expanded"
            if blk.shape != (counts[i], counts[j]):
                raise DeepHFormatError(
                    f"DeepH-v0 npz block {key} shape {blk.shape} != expected {(counts[i], counts[j])} in {path}"
                )
            mat = dense.setdefault(r, np.zeros((n_ao, n_ao), dtype=np.complex128))
            mat[starts[i] : starts[i + 1], starts[j] : starts[j + 1]] = blk
    blocks = {r: sp.csc_matrix(m) for r, m in dense.items()}
    for m in blocks.values():
        m.eliminate_zeros()
    return blocks, expanded_any, layout


def load_deeph_structure(
    directory: str | Path,
    *,
    h_file: str | None = None,
    s_file: str | None = None,
    symmetrize: bool = False,
    hermitian_tol: float | None = None,
    n_electrons_override: float | None = None,
    orbital_order_override: str | None = None,
) -> DeepHStructure:
    """Load a DeepH-v0 or DeepH-v1 directory into a `DeepHStructure`.

    Parameters
    ----------
    directory:
        Path to the DeepH sample directory.
    h_file:
        Optional explicit Hamiltonian filename or path (e.g. `hamiltonian.h5`,
        `hamiltonians_pred.h5`).
    s_file:
        Optional explicit overlap filename or path (e.g. `overlap.h5`, `overlaps.h5`,
        or an overlap file from a paired reference directory).
    symmetrize:
        If True, explicitly Hermitize H(R) and S(R) *after* computing and recording
        raw Hermiticity residuals. Default False (NEVER silently fix).
    hermitian_tol:
        If provided, raise `HermiticityError` when raw H or S residual exceeds this value.
    n_electrons_override:
        Optional override for valence electron count when missing from `info.json`.
    orbital_order_override:
        Optional override for orbital ordering convention (`"openmx"` or `"wiki"`).
    """
    d = Path(directory)
    if h_file is not None and (d / "POSCAR").is_file() and (d / "info.json").is_file():
        # Explicit prediction file: do not require (or look for) the reference Hamiltonian.
        _check_for_shards(d)
        fmt = "deeph_v1"
    else:
        fmt = detect_deeph_format(d)

    if fmt == "deeph_v0":
        struct = _load_v0(d, h_file=h_file, s_file=s_file)
    else:
        struct = _load_v1(d, h_file=h_file, s_file=s_file)

    if n_electrons_override is not None:
        struct.n_electrons = float(n_electrons_override)
    if orbital_order_override is not None:
        struct.orbital_order = str(orbital_order_override).strip().lower()

    # Always compute RAW Hermiticity residuals BEFORE any optional symmetrization!
    struct.raw_h_hermiticity = check_hermiticity(struct.H_R)
    struct.raw_s_hermiticity = check_hermiticity(struct.S_R)

    if hermitian_tol is not None:
        if struct.raw_h_hermiticity.max_residual > hermitian_tol:
            raise HermiticityError(
                f"Raw Hamiltonian Hermiticity residual {struct.raw_h_hermiticity.max_residual:.3e} eV "
                f"exceeds tolerance {hermitian_tol:.3e} eV "
                f"(missing_pairs={struct.raw_h_hermiticity.missing_conjugate_pairs}, "
                f"worst_cell={struct.raw_h_hermiticity.worst_cell})"
            )
        if struct.raw_s_hermiticity.max_residual > hermitian_tol:
            raise HermiticityError(
                f"Raw Overlap Hermiticity residual {struct.raw_s_hermiticity.max_residual:.3e} "
                f"exceeds tolerance {hermitian_tol:.3e} "
                f"(missing_pairs={struct.raw_s_hermiticity.missing_conjugate_pairs}, "
                f"worst_cell={struct.raw_s_hermiticity.worst_cell})"
            )

    if symmetrize:
        struct.H_R = symmetrize_blocks(struct.H_R)
        struct.S_R = symmetrize_blocks(struct.S_R)
        struct.symmetrized = True

    return struct


def _load_v0(d: Path, *, h_file: str | None = None, s_file: str | None = None) -> DeepHStructure:
    info_path = d / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    spinful = bool(info.get("isspinful", info.get("spinful", False)))
    orthogonal = bool(info.get("isorthogonal", info.get("orthogonal_basis", False)))

    orb_lines = [
        ln.strip()
        for ln in (d / "orbital_types.dat").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ls_per_atom = [[int(x) for x in ln.split()] for ln in orb_lines]
    orbital_counts = [sum(2 * lv + 1 for lv in ls) for ls in ls_per_atom]
    counts = [c * (2 if spinful else 1) for c in orbital_counts]
    n_ao = int(sum(counts))
    starts = np.cumsum([0] + counts)

    elem_path = d / "element.dat"
    if elem_path.is_file():
        elems = [ln.strip() for ln in elem_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        species_per_atom = elems if len(elems) == len(counts) else [f"atom{i + 1}" for i in range(len(counts))]
    else:
        species_per_atom = [f"atom{i + 1}" for i in range(len(counts))]

    rlat = np.loadtxt(d / "rlat.dat", dtype=np.float64).reshape(3, 3)
    lat_path = d / "lat.dat"
    if lat_path.is_file():
        lat_raw = np.loadtxt(lat_path, dtype=np.float64).reshape(3, 3)
        if np.allclose(rlat.T @ lat_raw, 2.0 * np.pi * np.eye(3), atol=1e-5):
            lattice = lat_raw
        elif np.allclose(rlat.T @ lat_raw.T, 2.0 * np.pi * np.eye(3), atol=1e-5):
            lattice = lat_raw.T
        else:
            lattice = lat_raw
    else:
        lattice = 2.0 * np.pi * np.linalg.inv(rlat).T

    site_raw = np.atleast_2d(np.loadtxt(d / "site_positions.dat", dtype=np.float64))
    if site_raw.shape == (len(counts), 3) and len(counts) != 3:
        site_positions = site_raw.T
    elif site_raw.shape == (3, len(counts)):
        site_positions = site_raw
    elif site_raw.shape[1] == 3:
        site_positions = site_raw.T
    else:
        site_positions = site_raw

    h_path = _select_h_file(
        d,
        ("hamiltonians.h5", "hamiltonians_pred.h5", "hamiltonian.h5", "hamiltonians.npz"),
        h_file,
    )
    if h_path.suffix == ".npz":
        H_R, _, _ = _load_v0_blocks_from_npz(h_path, counts, starts, n_ao, spinful=spinful, overlap=False)
    else:
        H_R, _, _ = _load_v0_blocks_from_h5(h_path, counts, starts, n_ao, spinful=spinful, overlap=False)

    s_name = ""
    expanded = False
    layout = "orthogonal" if orthogonal else ("spinless" if not spinful else "pre_doubled")
    if orthogonal:
        S_R = {(0, 0, 0): sp.eye(n_ao, dtype=np.complex128, format="csc")}
    else:
        s_path = _select_s_file(d, ("overlaps.h5", "overlap.h5", "overlaps.npz"), s_file)
        if s_path is None:
            raise DeepHFormatError(f"Missing overlaps.h5 in non-orthogonal DeepH-v0 directory {d}")
        s_name = s_path.name
        if s_path.suffix == ".npz":
            S_R, expanded, layout = _load_v0_blocks_from_npz(
                s_path, counts, starts, n_ao, spinful=spinful, overlap=True
            )
        else:
            S_R, expanded, layout = _load_v0_blocks_from_h5(
                s_path, counts, starts, n_ao, spinful=spinful, overlap=True
            )

    ef, zero_sentinel, n_elec = _extract_fermi_and_electrons(info)
    orbital_order = _detect_orbital_order(info, default_order="openmx")

    return DeepHStructure(
        n_ao=n_ao,
        counts=counts,
        ls_per_atom=ls_per_atom,
        species_per_atom=species_per_atom,
        lattice=lattice,
        rlat=rlat,
        site_positions=site_positions,
        H_R=H_R,
        S_R=S_R,
        spinful=spinful,
        orthogonal_basis=orthogonal,
        fermi_energy_eV=ef,
        fermi_energy_is_zero_sentinel=zero_sentinel,
        n_electrons=n_elec,
        source_format="deeph_v0",
        source_dir=str(d),
        h_filename=h_path.name,
        s_filename=s_name,
        orbital_order=orbital_order,
        spinful_overlap_expanded=expanded,
        overlap_spin_layout=layout,
        metadata={"info": info},
    )


def _read_v1_csr_h5(
    path: Path,
    orbital_counts: list[int],
    spinful: bool,
    *,
    overlap: bool = False,
) -> tuple[dict[tuple[int, int, int], sp.csc_matrix], bool, str]:
    h5 = _require_h5py(path)
    with h5.File(path, "r") as f:
        pairs = f["atom_pairs"][:]
        bounds = f["chunk_boundaries"][:]
        shapes = f["chunk_shapes"][:]
        entries = read_complex_array(f["entries"])
    return _assemble_v1_blocks(
        pairs, bounds, shapes, entries, orbital_counts, spinful, overlap=overlap, path=str(path)
    )


def _read_v1_csr_npz(
    path: Path,
    orbital_counts: list[int],
    spinful: bool,
    *,
    overlap: bool = False,
) -> tuple[dict[tuple[int, int, int], sp.csc_matrix], bool, str]:
    with np.load(path) as f:
        pairs = f["atom_pairs"]
        bounds = f["chunk_boundaries"]
        shapes = f["chunk_shapes"]
        entries = f["entries"]
    return _assemble_v1_blocks(
        pairs, bounds, shapes, entries, orbital_counts, spinful, overlap=overlap, path=str(path)
    )


def _load_v1(d: Path, *, h_file: str | None = None, s_file: str | None = None) -> DeepHStructure:
    info_path = d / "info.json"
    if not info_path.is_file():
        raise DeepHFormatError(f"DeepH-v1 directory {d} missing info.json")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if "elements_orbital_map" not in info:
        raise DeepHFormatError(f"DeepH-v1 info.json missing elements_orbital_map in {d}")

    lattice, site_positions, species_per_atom, ls_per_atom = _parse_poscar(
        d / "POSCAR", info["elements_orbital_map"]
    )
    rlat = 2.0 * np.pi * np.linalg.inv(lattice).T
    orbital_counts = [sum(2 * lv + 1 for lv in ls) for ls in ls_per_atom]

    if "atoms_quantity" in info and len(orbital_counts) != int(info["atoms_quantity"]):
        raise DeepHFormatError(
            f"POSCAR atom count {len(orbital_counts)} != info.json atoms_quantity {info['atoms_quantity']}"
        )
    if "orbits_quantity" in info and sum(orbital_counts) != int(info["orbits_quantity"]):
        raise DeepHFormatError(
            f"POSCAR orbital count {sum(orbital_counts)} != info.json orbits_quantity {info['orbits_quantity']}"
        )

    spinful = bool(info.get("spinful", info.get("isspinful", False)))
    orthogonal = bool(info.get("orthogonal_basis", info.get("isorthogonal", False)))
    counts = [c * (2 if spinful else 1) for c in orbital_counts]
    n_ao = int(sum(counts))

    h_path = _select_h_file(
        d,
        ("hamiltonian.h5", "hamiltonian_pred.h5", "hamiltonians_pred.h5", "hamiltonian.npz"),
        h_file,
    )
    if h_path.suffix == ".npz":
        H_R, _, _ = _read_v1_csr_npz(h_path, orbital_counts, spinful, overlap=False)
    else:
        H_R, _, _ = _read_v1_csr_h5(h_path, orbital_counts, spinful, overlap=False)

    s_name = ""
    expanded = False
    layout = "orthogonal" if orthogonal else ("spinless" if not spinful else "pre_doubled")
    if orthogonal:
        S_R = {(0, 0, 0): sp.eye(n_ao, dtype=np.complex128, format="csc")}
    else:
        s_path = _select_s_file(d, ("overlap.h5", "overlaps.h5", "overlap.npz"), s_file)
        if s_path is None:
            raise DeepHFormatError(f"Missing overlap.h5 in non-orthogonal DeepH-v1 directory {d}")
        s_name = s_path.name
        if s_path.suffix == ".npz":
            S_R, expanded, layout = _read_v1_csr_npz(s_path, orbital_counts, spinful, overlap=True)
        else:
            S_R, expanded, layout = _read_v1_csr_h5(s_path, orbital_counts, spinful, overlap=True)

    ef, zero_sentinel, n_elec = _extract_fermi_and_electrons(info)
    orbital_order = _detect_orbital_order(info, default_order="wiki")

    return DeepHStructure(
        n_ao=n_ao,
        counts=counts,
        ls_per_atom=ls_per_atom,
        species_per_atom=species_per_atom,
        lattice=lattice,
        rlat=rlat,
        site_positions=site_positions,
        H_R=H_R,
        S_R=S_R,
        spinful=spinful,
        orthogonal_basis=orthogonal,
        fermi_energy_eV=ef,
        fermi_energy_is_zero_sentinel=zero_sentinel,
        n_electrons=n_elec,
        source_format="deeph_v1",
        source_dir=str(d),
        h_filename=h_path.name,
        s_filename=s_name,
        orbital_order=orbital_order,
        spinful_overlap_expanded=expanded,
        overlap_spin_layout=layout,
        metadata={"info": info},
    )


def write_deeph_v1_csr(
    out_dir: str | Path,
    *,
    lattice: np.ndarray,
    site_positions: np.ndarray,
    species_per_atom: Sequence[str],
    elements_orbital_map: Mapping[str, Sequence[int]],
    H_R: Mapping[tuple[int, int, int], sp.spmatrix | np.ndarray],
    S_R: Mapping[tuple[int, int, int], sp.spmatrix | np.ndarray] | None = None,
    spinful: bool = False,
    orthogonal_basis: bool = False,
    overlap_spatial_only: bool = False,
    fermi_energy_eV: float | None = None,
    n_electrons: float | None = None,
    orbital_order: str = "wiki",
    h_filename: str = "hamiltonian.h5",
    s_filename: str = "overlap.h5",
    use_npz: bool = False,
) -> Path:
    """Write a synthetic DeepH-v1 CSR directory (`POSCAR`, `info.json`, `hamiltonian.h5`, `overlap.h5`).

    Useful for T03 round-trip unit tests and exporting fixtures.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    lat = np.asarray(lattice, dtype=np.float64).reshape(3, 3)  # columns are a1, a2, a3
    pos = np.asarray(site_positions, dtype=np.float64)
    if pos.shape != (3, len(species_per_atom)):
        if pos.shape == (len(species_per_atom), 3):
            pos = pos.T
        else:
            raise ValueError(f"site_positions shape {pos.shape} incompatible with {len(species_per_atom)} atoms")

    # Preserve species order grouped contiguously in POSCAR
    uniq_species: list[str] = []
    uniq_counts: list[int] = []
    for sp_name in species_per_atom:
        if uniq_species and uniq_species[-1] == sp_name:
            uniq_counts[-1] += 1
        else:
            uniq_species.append(sp_name)
            uniq_counts.append(1)

    frac = np.linalg.solve(lat, pos)
    poscar_lines = [
        "Generated by deeph_metal.physics.io.write_deeph_v1_csr",
        "1.0",
        *(f"  {lat[0, c]:.12f}  {lat[1, c]:.12f}  {lat[2, c]:.12f}" for c in range(3)),
        "  " + " ".join(uniq_species),
        "  " + " ".join(str(c) for c in uniq_counts),
        "Direct",
        *(f"  {frac[0, a]:.12f}  {frac[1, a]:.12f}  {frac[2, a]:.12f}" for a in range(len(species_per_atom))),
    ]
    (out / "POSCAR").write_text("\n".join(poscar_lines) + "\n", encoding="utf-8")

    orbital_counts = [sum(2 * int(lv) + 1 for lv in elements_orbital_map[el]) for el in species_per_atom]
    counts = [c * (2 if spinful else 1) for c in orbital_counts]
    starts = np.cumsum([0] + counts)

    info: dict[str, Any] = {
        "atoms_quantity": len(species_per_atom),
        "orbits_quantity": int(sum(orbital_counts)),
        "orthogonal_basis": bool(orthogonal_basis),
        "spinful": bool(spinful),
        "orbital_order": orbital_order,
        "elements_orbital_map": {k: [int(x) for x in v] for k, v in elements_orbital_map.items()},
    }
    if fermi_energy_eV is not None:
        info["fermi_energy_eV"] = float(fermi_energy_eV)
    if n_electrons is not None:
        info["occupation"] = float(n_electrons)
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    def _pack_csr(
        blocks_map: Mapping[tuple[int, int, int], sp.spmatrix | np.ndarray],
        *,
        spatial_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pairs_list: list[list[int]] = []
        shapes_list: list[list[int]] = []
        bounds_list: list[int] = [0]
        chunks: list[np.ndarray] = []
        n_atoms = len(counts)
        for r in sorted(blocks_map.keys()):
            mat = blocks_map[r]
            arr = mat.toarray() if sp.issparse(mat) else np.asarray(mat, dtype=np.complex128)
            for i in range(n_atoms):
                for j in range(n_atoms):
                    if spatial_only and spinful:
                        nr = orbital_counts[i]
                        nc = orbital_counts[j]
                        blk = arr[starts[i] : starts[i] + nr, starts[j] : starts[j] + nc]
                    else:
                        blk = arr[starts[i] : starts[i + 1], starts[j] : starts[j + 1]]
                    if np.max(np.abs(blk)) == 0.0 and r != (0, 0, 0):
                        continue
                    pairs_list.append([int(r[0]), int(r[1]), int(r[2]), i, j])
                    shapes_list.append([int(blk.shape[0]), int(blk.shape[1])])
                    flat = blk.ravel()
                    chunks.append(flat)
                    bounds_list.append(bounds_list[-1] + int(flat.size))
        pairs_arr = np.asarray(pairs_list, dtype=np.int64)
        shapes_arr = np.asarray(shapes_list, dtype=np.int64)
        bounds_arr = np.asarray(bounds_list, dtype=np.int64)
        entries_arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.complex128)
        if np.max(np.abs(entries_arr.imag)) == 0.0 if entries_arr.size else True:
            entries_arr = entries_arr.real.astype(np.float64)
        return pairs_arr, bounds_arr, shapes_arr, entries_arr

    def _write_csr_file(target: Path, data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
        pairs_arr, bounds_arr, shapes_arr, entries_arr = data
        if use_npz or target.suffix == ".npz":
            np.savez(
                target,
                atom_pairs=pairs_arr,
                chunk_boundaries=bounds_arr,
                chunk_shapes=shapes_arr,
                entries=entries_arr,
            )
        else:
            h5 = _require_h5py(target)
            with h5.File(target, "w") as f:
                f.create_dataset("atom_pairs", data=pairs_arr)
                f.create_dataset("chunk_boundaries", data=bounds_arr)
                f.create_dataset("chunk_shapes", data=shapes_arr)
                f.create_dataset("entries", data=entries_arr)

    _write_csr_file(out / h_filename, _pack_csr(H_R, spatial_only=False))
    if not orthogonal_basis:
        if S_R is None:
            raise ValueError("S_R is required when orthogonal_basis=False")
        _write_csr_file(out / s_filename, _pack_csr(S_R, spatial_only=overlap_spatial_only))

    return out
