"""Graph data pipeline for DeepH-v0/v1 HDF5 structures with strict split enforcement.

Loads structures via `deeph_metal.physics.io.load_deeph_structure` into padded/bucketed
atomic-block graphs `(R, i, j)` ready for JAX/Flax training and evaluation:
- Radial + real spherical harmonic (l <= 2) geometric edge features
- Orbital-type masks `(E, max_orb, max_orb)` and per-atom angular-momentum indices
- Overlap block features + padded `S_blocks`
- Exact conjugate edge index `rev_edge_idx` mapping `(R, i, j) -> (-R, j, i)`
- Fast, JAX-differentiable Bloch matrix assembly `assemble_bloch_jax`
- Optional FP64 cached reference eigenbasis `(U_k, e*_kn, mu*, S_k^{-1/2})` + derived
  reference orbital occupations and real-space density matrix blocks (Routes B/D/F/G)
- Strict `split.json` enforcement via `deeph_metal.data.manifest.load_split_ids`:
  NEVER reads `locked_test` structures unless `allow_locked_test=True`.
- Exports predicted `hamiltonians_pred.h5` via `deeph_metal.physics.io.write_deeph_v1_csr`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from deeph_metal.data.manifest import load_split_ids
from deeph_metal.physics.io import (
    DeepHStructure,
    load_deeph_structure,
    write_deeph_v1_csr,
)
from deeph_metal.physics.spectral import (
    assemble_bloch_matrix,
    compute_overlap_inv_sqrt,
    fermi_dirac,
    generate_kmesh,
    infer_electron_count_from_fermi,
    orthogonalize_hamiltonian,
    solve_fermi_level,
)

# Standard periodic table symbol -> atomic number mapping (1..118)
_PERIODIC_SYMBOLS: tuple[str, ...] = (
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt",
    "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
ELEMENT_TO_Z: dict[str, int] = {sym: idx + 1 for idx, sym in enumerate(_PERIODIC_SYMBOLS)}

DEFAULT_NODE_BUCKETS: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
DEFAULT_EDGE_BUCKETS: tuple[int, ...] = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
DEFAULT_ORB_BUCKETS: tuple[int, ...] = (8, 16, 24, 32, 48, 64)


def _select_bucket(value: int, buckets: Sequence[int]) -> int:
    for b in buckets:
        if value <= b:
            return int(b)
    # Power-of-two fallback above largest configured bucket
    b = max(int(buckets[-1]), 1)
    while b < value:
        b *= 2
    return b


def _real_spherical_harmonics_l2(unit_vec: np.ndarray) -> np.ndarray:
    """Compute real spherical harmonics for l = 0, 1, 2 from unit vectors `(E, 3)` -> `(E, 9)`."""
    x = unit_vec[:, 0]
    y = unit_vec[:, 1]
    z = unit_vec[:, 2]
    # Standard real harmonics (unit-normalized up to constant factors)
    y00 = np.full_like(x, 0.28209479177387814)  # 1 / (2 sqrt(pi))
    c1 = 0.4886025119029199  # sqrt(3 / (4 pi))
    y1m1 = c1 * y
    y10 = c1 * z
    y1p1 = c1 * x
    c2_xy = 1.0925484305920792  # 0.5 * sqrt(15 / pi)
    c2_z2 = 0.31539156525252005  # 0.25 * sqrt(5 / pi)
    c2_x2y2 = 0.5462742152960396  # 0.25 * sqrt(15 / pi)
    y2m2 = c2_xy * (x * y)
    y2m1 = c2_xy * (y * z)
    y20 = c2_z2 * (3.0 * z * z - 1.0)
    y2p1 = c2_xy * (x * z)
    y2p2 = c2_x2y2 * (x * x - y * y)
    return np.stack([y00, y1m1, y10, y1p1, y2m2, y2m1, y20, y2p1, y2p2], axis=-1)


def _gaussian_rbf(distances: np.ndarray, r_cut: float = 8.0, n_rbf: int = 32) -> np.ndarray:
    """Smooth Gaussian radial basis with cosine cutoff envelope `(E,)` -> `(E, n_rbf)`."""
    d = np.asarray(distances, dtype=np.float32)
    centers = np.linspace(0.0, float(r_cut), int(n_rbf), dtype=np.float32)
    step = float(r_cut) / max(int(n_rbf) - 1, 1)
    gamma = 1.0 / (step * step + 1e-6)
    rbf = np.exp(-gamma * (d[:, None] - centers[None, :]) ** 2)
    # Cosine cutoff envelope (equals 1 at d=0, smoothly 0 for d >= r_cut)
    env = np.where(d < r_cut, 0.5 * (np.cos(np.pi * np.clip(d / max(r_cut, 1e-6), 0.0, 1.0)) + 1.0), 0.0)
    return (rbf * env[:, None]).astype(np.float32)


def _species_to_atomic_number(sym: str) -> int:
    s = str(sym).strip()
    if s in ELEMENT_TO_Z:
        return ELEMENT_TO_Z[s]
    if s.isdigit():
        return int(np.clip(int(s), 1, 118))
    # Strip trailing digits (e.g. "atom1", "Fe1")
    alpha = "".join(ch for ch in s if ch.isalpha())
    if alpha in ELEMENT_TO_Z:
        return ELEMENT_TO_Z[alpha]
    return 1


@dataclass
class ReferenceSpectralCache:
    """Cached FP64 reference spectral data for Routes B, D, F, and G."""

    kpoints: np.ndarray  # (n_k, 3) float32
    k_weights: np.ndarray  # (n_k,) float32
    S_k: np.ndarray  # (n_k, n_ao, n_ao) complex64
    S_inv_half: np.ndarray  # (n_k, n_ao, n_ao) complex64
    A_ref: np.ndarray  # (n_k, n_ao, n_ao) complex64
    eps_ref: np.ndarray  # (n_k, n_ao) float32
    mu_ref: float
    e_ref: np.ndarray  # (n_k, n_ao) float32
    U_ref: np.ndarray  # (n_k, n_ao, n_ao) complex64
    n_electrons: float
    smearing_eV: float
    fermi_dos_weight: np.ndarray  # (n_k,) float32 (for Route D fermi_importance)
    ref_orbital_occ: np.ndarray  # (n_ao,) float32 (for Route G orbital_occ)
    ref_atom_occ: np.ndarray  # (n_atoms,) float32 (for Route F offline reference)
    ref_density_blocks: np.ndarray  # (E, max_orb, max_orb, n_comp) float32 (for Route G)
    cond_S_max: float = 1.0


@dataclass
class GraphSample:
    """Single crystal structure encoded as an atomic-block graph `(R, i, j)`."""

    structure_id: str
    n_atoms: int
    n_edges: int
    n_ao: int
    max_orb: int
    n_comp: int  # 1 (spinless real) or 2 (spinful complex: real, imag)
    spinful: bool
    n_electrons: float

    # Node arrays (length N)
    atom_z: np.ndarray  # (N,) int32
    node_shell_feats: np.ndarray  # (N, 5) float32: [n_s, n_p, n_d, n_f, n_orb_norm]
    node_mask: np.ndarray  # (N,) float32
    orb_mask: np.ndarray  # (N, max_orb) float32
    orb_l: np.ndarray  # (N, max_orb) int32 (-1 for padded slots)
    ao_starts: np.ndarray  # (N_real + 1,) int32

    # Edge arrays (length E)
    src_idx: np.ndarray  # (E,) int32
    dst_idx: np.ndarray  # (E,) int32
    rev_edge_idx: np.ndarray  # (E,) int32 mapping (R, i, j) -> (-R, j, i)
    R_vec: np.ndarray  # (E, 3) int32
    edge_vec: np.ndarray  # (E, 3) float32
    edge_dist: np.ndarray  # (E,) float32
    edge_geom_feats: np.ndarray  # (E, F_geom) float32
    edge_s_summary: np.ndarray  # (E, 6) float32
    edge_mask: np.ndarray  # (E,) float32
    is_self_edge: np.ndarray  # (E,) float32
    block_mask: np.ndarray  # (E, max_orb, max_orb) float32

    # Operator blocks
    S_blocks: np.ndarray  # (E, max_orb, max_orb, n_comp) float32
    H_target: np.ndarray  # (E, max_orb, max_orb, n_comp) float32

    # Fast Bloch scatter indexing (for JAX-differentiable H(k) assembly)
    unique_R: np.ndarray  # (n_R, 3) int32
    edge_r_idx: np.ndarray  # (E,) int32
    scatter_r_idx: np.ndarray  # (n_nz_entries,) int32
    scatter_row_idx: np.ndarray  # (n_nz_entries,) int32
    scatter_col_idx: np.ndarray  # (n_nz_entries,) int32
    scatter_edge_idx: np.ndarray  # (n_nz_entries,) int32
    scatter_a_idx: np.ndarray  # (n_nz_entries,) int32
    scatter_b_idx: np.ndarray  # (n_nz_entries,) int32

    # Optional metadata & cached reference spectral quantities
    counts: list[int] = field(default_factory=list)
    ls_per_atom: list[list[int]] = field(default_factory=list)
    species_per_atom: list[str] = field(default_factory=list)
    lattice: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    site_positions: np.ndarray = field(default_factory=lambda: np.zeros((3, 0), dtype=np.float64))
    orbital_order: str = "wiki"
    data_hash: str = ""
    split_role: str = ""
    spectral_cache: ReferenceSpectralCache | None = None
    # Optional Route G padded per-node orbital occupation target & non-physical control target
    ref_node_orb_occ: np.ndarray | None = None  # (N, max_orb) float32
    ref_density_blocks: np.ndarray | None = None  # (E, max_orb, max_orb, n_comp) float32
    nonphys_node_target: np.ndarray | None = None  # (N, max_orb) float32
    nonphys_edge_target: np.ndarray | None = None  # (E, max_orb, max_orb, n_comp) float32

    def to_jax_dict(self) -> dict[str, Any]:
        """Return pure array dictionary suitable for passing into `jax.jit` functions."""
        import jax.numpy as jnp

        out: dict[str, Any] = {
            "atom_z": jnp.asarray(self.atom_z, dtype=jnp.int32),
            "node_shell_feats": jnp.asarray(self.node_shell_feats, dtype=jnp.float32),
            "node_mask": jnp.asarray(self.node_mask, dtype=jnp.float32),
            "orb_mask": jnp.asarray(self.orb_mask, dtype=jnp.float32),
            "orb_l": jnp.asarray(self.orb_l, dtype=jnp.int32),
            "src_idx": jnp.asarray(self.src_idx, dtype=jnp.int32),
            "dst_idx": jnp.asarray(self.dst_idx, dtype=jnp.int32),
            "rev_edge_idx": jnp.asarray(self.rev_edge_idx, dtype=jnp.int32),
            "edge_geom_feats": jnp.asarray(self.edge_geom_feats, dtype=jnp.float32),
            "edge_s_summary": jnp.asarray(self.edge_s_summary, dtype=jnp.float32),
            "edge_mask": jnp.asarray(self.edge_mask, dtype=jnp.float32),
            "is_self_edge": jnp.asarray(self.is_self_edge, dtype=jnp.float32),
            "block_mask": jnp.asarray(self.block_mask, dtype=jnp.float32),
            "S_blocks": jnp.asarray(self.S_blocks, dtype=jnp.float32),
            "H_target": jnp.asarray(self.H_target, dtype=jnp.float32),
        }
        if self.ref_node_orb_occ is not None:
            out["ref_node_orb_occ"] = jnp.asarray(self.ref_node_orb_occ, dtype=jnp.float32)
        if self.ref_density_blocks is not None:
            out["ref_density_blocks"] = jnp.asarray(self.ref_density_blocks, dtype=jnp.float32)
        if self.nonphys_node_target is not None:
            out["nonphys_node_target"] = jnp.asarray(self.nonphys_node_target, dtype=jnp.float32)
        if self.nonphys_edge_target is not None:
            out["nonphys_edge_target"] = jnp.asarray(self.nonphys_edge_target, dtype=jnp.float32)
        return out


def _extract_edge_list(struct: DeepHStructure) -> tuple[list[tuple[tuple[int, int, int], int, int]], dict[tuple[int, int, int], np.ndarray], dict[tuple[int, int, int], np.ndarray]]:
    """Collect canonical conjugate-closed atomic block edge list `(R, i, j)`."""
    n_atoms = struct.n_atoms
    counts = struct.counts
    starts = np.cumsum([0] + counts)

    all_cells = sorted(set(struct.H_R.keys()) | set(struct.S_R.keys()) | {(0, 0, 0)})
    H_dense: dict[tuple[int, int, int], np.ndarray] = {}
    S_dense: dict[tuple[int, int, int], np.ndarray] = {}
    for r in all_cells:
        if r in struct.H_R:
            m = struct.H_R[r]
            H_dense[r] = m.toarray() if sp.issparse(m) else np.asarray(m, dtype=np.complex128)
        else:
            H_dense[r] = np.zeros((struct.n_ao, struct.n_ao), dtype=np.complex128)
        if r in struct.S_R:
            m = struct.S_R[r]
            S_dense[r] = m.toarray() if sp.issparse(m) else np.asarray(m, dtype=np.complex128)
        else:
            S_dense[r] = np.zeros((struct.n_ao, struct.n_ao), dtype=np.complex128)

    edge_set: set[tuple[tuple[int, int, int], int, int]] = set()
    # Always include all on-site self blocks (0, 0, 0), i, i
    for i in range(n_atoms):
        edge_set.add(((0, 0, 0), i, i))

    for r in all_cells:
        h_mat = H_dense[r]
        s_mat = S_dense[r]
        for i in range(n_atoms):
            r0, r1 = int(starts[i]), int(starts[i + 1])
            for j in range(n_atoms):
                c0, c1 = int(starts[j]), int(starts[j + 1])
                h_blk = h_mat[r0:r1, c0:c1]
                s_blk = s_mat[r0:r1, c0:c1]
                if np.any(h_blk != 0.0) or np.any(s_blk != 0.0):
                    edge_set.add((r, i, j))
                    # Ensure conjugate pair (-R, j, i) is present for exact structural Hermiticity
                    nr = (-r[0], -r[1], -r[2])
                    edge_set.add((nr, j, i))
                    if nr not in H_dense:
                        H_dense[nr] = np.zeros((struct.n_ao, struct.n_ao), dtype=np.complex128)
                        S_dense[nr] = np.zeros((struct.n_ao, struct.n_ao), dtype=np.complex128)

    edges = sorted(edge_set)
    return edges, H_dense, S_dense


def _compute_nonphys_control_targets(
    node_shell_feats: np.ndarray,
    orb_mask: np.ndarray,
    edge_geom_feats: np.ndarray,
    block_mask: np.ndarray,
    n_comp: int,
    seed: int = 1337,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic geometry-derived non-physical targets for Route G matched control (§4.G)."""
    rng = np.random.default_rng(seed)
    N, max_orb = orb_mask.shape
    E = block_mask.shape[0]
    w_node = rng.standard_normal((node_shell_feats.shape[1], max_orb)).astype(np.float32) * 0.5
    node_tgt = np.tanh(node_shell_feats @ w_node) * orb_mask

    # Project geometric features into deterministic block pattern (symmetrized along orbital axes)
    w_edge = rng.standard_normal((edge_geom_feats.shape[1], max_orb * max_orb * n_comp)).astype(np.float32) * 0.25
    edge_raw = np.tanh(edge_geom_feats @ w_edge).reshape(E, max_orb, max_orb, n_comp)
    edge_tgt = edge_raw * block_mask[..., None]
    return node_tgt.astype(np.float32), edge_tgt.astype(np.float32)


def build_reference_spectral_cache(
    struct: DeepHStructure,
    sample: GraphSample,
    *,
    kmesh: tuple[int, int, int] = (4, 4, 4),
    smearing_eV: float = 0.05,
    n_electrons: float | None = None,
    min_eig_tol: float = 1e-10,
) -> ReferenceSpectralCache:
    """Compute FP64 reference eigenbasis `(U_k, e*_kn, mu*)` and derived density targets."""
    kpts, kweights = generate_kmesh(kmesh)
    n_k = kpts.shape[0]
    n_ao = struct.n_ao

    S_k_list = np.empty((n_k, n_ao, n_ao), dtype=np.complex128)
    S_inv_half_list = np.empty((n_k, n_ao, n_ao), dtype=np.complex128)
    A_ref_list = np.empty((n_k, n_ao, n_ao), dtype=np.complex128)
    eps_ref = np.empty((n_k, n_ao), dtype=np.float64)
    U_ref_list = np.empty((n_k, n_ao, n_ao), dtype=np.complex128)
    cond_S_max = 1.0

    for ik in range(n_k):
        kpt = kpts[ik]
        S_k = assemble_bloch_matrix(struct.S_R, kpt, n_ao, enforce_hermitian=True)
        H_k = assemble_bloch_matrix(struct.H_R, kpt, n_ao, enforce_hermitian=True)
        _, S_inv_half, cond_info = compute_overlap_inv_sqrt(S_k, min_eig_tol=min_eig_tol)
        A_k = orthogonalize_hamiltonian(H_k, S_inv_half)
        ev, U = la.eigh(A_k)
        S_k_list[ik] = S_k
        S_inv_half_list[ik] = S_inv_half
        A_ref_list[ik] = A_k
        eps_ref[ik] = ev
        U_ref_list[ik] = U
        cond_S_max = max(cond_S_max, float(cond_info.cond))

    ne = n_electrons if n_electrons is not None else struct.n_electrons
    if ne is None:
        if struct.fermi_energy_eV is not None and not struct.fermi_energy_is_zero_sentinel:
            ne = infer_electron_count_from_fermi(
                eps_ref, kweights, struct.fermi_energy_eV, smearing_eV=smearing_eV, spinful=struct.spinful
            )
        else:
            # Fallback half-filling if synthetic test omitted explicit electron count
            g_s = 1.0 if struct.spinful else 2.0
            ne = 0.5 * g_s * n_ao

    mu_ref = solve_fermi_level(eps_ref, kweights, float(ne), smearing_eV=smearing_eV, spinful=struct.spinful)
    e_ref = eps_ref - mu_ref

    # Route D Fermi-surface importance score: sum_n |f'_tau(e*_kn)|
    occ = fermi_dirac(e_ref, smearing_eV)
    fp_abs = (1.0 / max(float(smearing_eV), 1e-6)) * occ * (1.0 - occ)
    fermi_dos_weight = np.sum(fp_abs, axis=1)

    # Derived reference AO density matrix D_k = g_s * C_k diag(f_tau(e*_k)) C_k^H, where C_k = S^{-1/2} U_k
    g_s = 1.0 if struct.spinful else 2.0
    D_k_list = np.empty((n_k, n_ao, n_ao), dtype=np.complex128)
    orb_occ = np.zeros(n_ao, dtype=np.float64)
    for ik in range(n_k):
        C_k = S_inv_half_list[ik] @ U_ref_list[ik]
        D_k = g_s * ((C_k * occ[ik][None, :]) @ C_k.conj().T)
        D_k = 0.5 * (D_k + D_k.conj().T)
        D_k_list[ik] = D_k
        # Mulliken orbital occupation: Re[(D_k S_k)_{aa}]
        ds_diag = np.real(np.sum(D_k * S_k_list[ik].T, axis=1))
        orb_occ += float(kweights[ik]) * ds_diag

    starts = sample.ao_starts
    atom_occ = np.array(
        [float(np.sum(orb_occ[int(starts[a]) : int(starts[a + 1])])) for a in range(struct.n_atoms)],
        dtype=np.float32,
    )

    # Real-space density blocks D*(R) = sum_k w_k exp(-i 2 pi k . R) D_k
    unique_R = sample.unique_R
    phases_inv = np.exp(-2j * np.pi * (kpts @ unique_R.T))  # (n_k, n_R)
    D_R_dense = np.einsum("k,kr,kij->rij", kweights, phases_inv, D_k_list)  # (n_R, n_ao, n_ao)

    ref_density_blocks = np.zeros_like(sample.H_target, dtype=np.float32)
    for e in range(sample.n_edges):
        ri = int(sample.edge_r_idx[e])
        i = int(sample.src_idx[e])
        j = int(sample.dst_idx[e])
        ci = int(starts[i + 1] - starts[i])
        cj = int(starts[j + 1] - starts[j])
        blk = D_R_dense[ri, starts[i] : starts[i + 1], starts[j] : starts[j + 1]]
        ref_density_blocks[e, :ci, :cj, 0] = blk.real.astype(np.float32)
        if sample.n_comp == 2:
            ref_density_blocks[e, :ci, :cj, 1] = blk.imag.astype(np.float32)

    return ReferenceSpectralCache(
        kpoints=kpts.astype(np.float32),
        k_weights=kweights.astype(np.float32),
        S_k=S_k_list.astype(np.complex64),
        S_inv_half=S_inv_half_list.astype(np.complex64),
        A_ref=A_ref_list.astype(np.complex64),
        eps_ref=eps_ref.astype(np.float32),
        mu_ref=float(mu_ref),
        e_ref=e_ref.astype(np.float32),
        U_ref=U_ref_list.astype(np.complex64),
        n_electrons=float(ne),
        smearing_eV=float(smearing_eV),
        fermi_dos_weight=fermi_dos_weight.astype(np.float32),
        ref_orbital_occ=orb_occ.astype(np.float32),
        ref_atom_occ=atom_occ,
        ref_density_blocks=ref_density_blocks,
        cond_S_max=cond_S_max,
    )


def build_graph_sample(
    struct: DeepHStructure,
    *,
    structure_id: str | None = None,
    r_cut: float = 8.0,
    n_rbf: int = 32,
    max_orb_override: int | None = None,
    compute_spectral_cache: bool = False,
    kmesh: tuple[int, int, int] = (4, 4, 4),
    smearing_eV: float = 0.05,
    n_electrons_override: float | None = None,
    data_hash: str = "",
    split_role: str = "",
) -> GraphSample:
    """Convert a `DeepHStructure` into a `GraphSample` with geometric & block features."""
    sid = structure_id or (Path(struct.source_dir).name if struct.source_dir else "structure")
    n_atoms = struct.n_atoms
    counts = [int(c) for c in struct.counts]
    starts = np.cumsum([0] + counts, dtype=np.int32)
    max_orb = max(int(max(counts)) if counts else 1, int(max_orb_override or 1))
    n_comp = 2 if struct.spinful else 1

    # Node features
    atom_z = np.array([_species_to_atomic_number(sp_name) for sp_name in struct.species_per_atom], dtype=np.int32)
    node_shell_feats = np.zeros((n_atoms, 5), dtype=np.float32)
    orb_mask = np.zeros((n_atoms, max_orb), dtype=np.float32)
    orb_l = np.full((n_atoms, max_orb), -1, dtype=np.int32)

    for a in range(n_atoms):
        c_a = counts[a]
        orb_mask[a, :c_a] = 1.0
        ls = struct.ls_per_atom[a]
        for lv in ls:
            if 0 <= int(lv) <= 3:
                node_shell_feats[a, int(lv)] += 1.0
        node_shell_feats[a, 4] = float(c_a) / 32.0
        # Populate per-orbital angular momentum l
        n_spin_copies = 2 if struct.spinful else 1
        cursor = 0
        for _ in range(n_spin_copies):
            for lv in ls:
                dim = 2 * int(lv) + 1
                orb_l[a, cursor : cursor + dim] = int(lv)
                cursor += dim

    # Edge list & dense operator blocks
    edges, H_dense, S_dense = _extract_edge_list(struct)
    n_edges = len(edges)
    edge_to_idx = {key: idx for idx, key in enumerate(edges)}

    src_idx = np.empty(n_edges, dtype=np.int32)
    dst_idx = np.empty(n_edges, dtype=np.int32)
    rev_edge_idx = np.empty(n_edges, dtype=np.int32)
    R_vec = np.empty((n_edges, 3), dtype=np.int32)
    edge_vec = np.empty((n_edges, 3), dtype=np.float32)
    is_self_edge = np.zeros(n_edges, dtype=np.float32)
    block_mask = np.zeros((n_edges, max_orb, max_orb), dtype=np.float32)
    S_blocks = np.zeros((n_edges, max_orb, max_orb, n_comp), dtype=np.float32)
    H_target = np.zeros((n_edges, max_orb, max_orb, n_comp), dtype=np.float32)
    edge_s_summary = np.zeros((n_edges, 6), dtype=np.float32)

    unique_R_list = sorted({r for r, _, _ in edges})
    r_to_idx = {r: idx for idx, r in enumerate(unique_R_list)}
    unique_R = np.asarray(unique_R_list, dtype=np.int32)
    edge_r_idx = np.empty(n_edges, dtype=np.int32)

    lat = np.asarray(struct.lattice, dtype=np.float64).reshape(3, 3)  # columns are a1, a2, a3
    pos = np.asarray(struct.site_positions, dtype=np.float64)
    if pos.shape != (3, n_atoms):
        pos = pos.T

    sc_r: list[np.ndarray] = []
    sc_row: list[np.ndarray] = []
    sc_col: list[np.ndarray] = []
    sc_e: list[np.ndarray] = []
    sc_a: list[np.ndarray] = []
    sc_b: list[np.ndarray] = []

    for idx, (r, i, j) in enumerate(edges):
        src_idx[idx] = i
        dst_idx[idx] = j
        rev_edge_idx[idx] = edge_to_idx[((-r[0], -r[1], -r[2]), j, i)]
        R_vec[idx] = r
        edge_r_idx[idx] = r_to_idx[r]
        shift = lat @ np.asarray(r, dtype=np.float64)
        vec = pos[:, j] + shift - pos[:, i]
        edge_vec[idx] = vec.astype(np.float32)
        if r == (0, 0, 0) and i == j:
            is_self_edge[idx] = 1.0

        ci, cj = counts[i], counts[j]
        block_mask[idx, :ci, :cj] = 1.0
        r0, r1 = int(starts[i]), int(starts[i + 1])
        c0, c1 = int(starts[j]), int(starts[j + 1])

        h_blk = H_dense[r][r0:r1, c0:c1]
        s_blk = S_dense[r][r0:r1, c0:c1]
        H_target[idx, :ci, :cj, 0] = h_blk.real.astype(np.float32)
        S_blocks[idx, :ci, :cj, 0] = s_blk.real.astype(np.float32)
        if n_comp == 2:
            H_target[idx, :ci, :cj, 1] = h_blk.imag.astype(np.float32)
            S_blocks[idx, :ci, :cj, 1] = s_blk.imag.astype(np.float32)

        # Overlap block summary features (invariant statistics)
        s_abs = np.abs(s_blk)
        s_frob = float(np.sqrt(np.mean(s_abs**2))) if s_abs.size else 0.0
        s_max = float(np.max(s_abs)) if s_abs.size else 0.0
        s_mean = float(np.mean(s_blk.real)) if s_abs.size else 0.0
        diag_len = min(ci, cj)
        s_diag = float(np.mean(np.real(np.diag(s_blk[:diag_len, :diag_len])))) if diag_len > 0 else 0.0
        edge_s_summary[idx] = np.array(
            [s_frob, s_max, s_mean, s_diag, float(ci) / 32.0, float(cj) / 32.0],
            dtype=np.float32,
        )

        # Precompute Bloch scatter indices for active block entries
        aa, bb = np.meshgrid(np.arange(ci, dtype=np.int32), np.arange(cj, dtype=np.int32), indexing="ij")
        aa_f = aa.ravel()
        bb_f = bb.ravel()
        sc_r.append(np.full(aa_f.size, edge_r_idx[idx], dtype=np.int32))
        sc_row.append(r0 + aa_f)
        sc_col.append(c0 + bb_f)
        sc_e.append(np.full(aa_f.size, idx, dtype=np.int32))
        sc_a.append(aa_f)
        sc_b.append(bb_f)

    edge_dist = np.linalg.norm(edge_vec, axis=-1).astype(np.float32)
    unit_vec = np.where(edge_dist[:, None] > 1e-8, edge_vec / np.maximum(edge_dist[:, None], 1e-8), 0.0)
    rbf = _gaussian_rbf(edge_dist, r_cut=r_cut, n_rbf=n_rbf)
    ylm = _real_spherical_harmonics_l2(unit_vec).astype(np.float32)
    dist_norm = (edge_dist / max(float(r_cut), 1e-6))[:, None]
    edge_geom_feats = np.concatenate(
        [rbf, ylm, dist_norm, is_self_edge[:, None], edge_s_summary], axis=-1
    ).astype(np.float32)

    ne = n_electrons_override if n_electrons_override is not None else struct.n_electrons
    if ne is None:
        ne = 0.5 * (1.0 if struct.spinful else 2.0) * struct.n_ao

    nonphys_node, nonphys_edge = _compute_nonphys_control_targets(
        node_shell_feats, orb_mask, edge_geom_feats, block_mask, n_comp
    )

    sample = GraphSample(
        structure_id=sid,
        n_atoms=n_atoms,
        n_edges=n_edges,
        n_ao=struct.n_ao,
        max_orb=max_orb,
        n_comp=n_comp,
        spinful=struct.spinful,
        n_electrons=float(ne),
        atom_z=atom_z,
        node_shell_feats=node_shell_feats,
        node_mask=np.ones(n_atoms, dtype=np.float32),
        orb_mask=orb_mask,
        orb_l=orb_l,
        ao_starts=starts,
        src_idx=src_idx,
        dst_idx=dst_idx,
        rev_edge_idx=rev_edge_idx,
        R_vec=R_vec,
        edge_vec=edge_vec,
        edge_dist=edge_dist,
        edge_geom_feats=edge_geom_feats,
        edge_s_summary=edge_s_summary,
        edge_mask=np.ones(n_edges, dtype=np.float32),
        is_self_edge=is_self_edge,
        block_mask=block_mask,
        S_blocks=S_blocks,
        H_target=H_target,
        unique_R=unique_R,
        edge_r_idx=edge_r_idx,
        scatter_r_idx=np.concatenate(sc_r),
        scatter_row_idx=np.concatenate(sc_row),
        scatter_col_idx=np.concatenate(sc_col),
        scatter_edge_idx=np.concatenate(sc_e),
        scatter_a_idx=np.concatenate(sc_a),
        scatter_b_idx=np.concatenate(sc_b),
        counts=counts,
        ls_per_atom=[list(ls) for ls in struct.ls_per_atom],
        species_per_atom=list(struct.species_per_atom),
        lattice=lat.copy(),
        site_positions=pos.copy(),
        orbital_order=struct.orbital_order,
        data_hash=data_hash,
        split_role=split_role,
        nonphys_node_target=nonphys_node,
        nonphys_edge_target=nonphys_edge,
    )

    if compute_spectral_cache:
        cache = build_reference_spectral_cache(
            struct, sample, kmesh=kmesh, smearing_eV=smearing_eV, n_electrons=n_electrons_override
        )
        sample.spectral_cache = cache
        sample.n_electrons = cache.n_electrons
        # Pack per-node orbital occupations (N, max_orb)
        node_occ = np.zeros((n_atoms, max_orb), dtype=np.float32)
        for a in range(n_atoms):
            c_a = counts[a]
            node_occ[a, :c_a] = cache.ref_orbital_occ[int(starts[a]) : int(starts[a + 1])]
        sample.ref_node_orb_occ = node_occ
        sample.ref_density_blocks = cache.ref_density_blocks

    return sample


def pad_graph_to_bucket(
    sample: GraphSample,
    *,
    node_bucket: int | None = None,
    edge_bucket: int | None = None,
    orb_bucket: int | None = None,
    node_buckets: Sequence[int] = DEFAULT_NODE_BUCKETS,
    edge_buckets: Sequence[int] = DEFAULT_EDGE_BUCKETS,
    orb_buckets: Sequence[int] = DEFAULT_ORB_BUCKETS,
) -> GraphSample:
    """Pad a `GraphSample` to fixed bucket shapes `(N_pad, E_pad, max_orb_pad)` for JAX JIT reuse."""
    N0 = sample.atom_z.shape[0]
    E0 = sample.src_idx.shape[0]
    O0 = sample.max_orb

    N_pad = int(node_bucket) if node_bucket is not None else _select_bucket(N0, node_buckets)
    E_pad = int(edge_bucket) if edge_bucket is not None else _select_bucket(E0, edge_buckets)
    O_pad = int(orb_bucket) if orb_bucket is not None else _select_bucket(O0, orb_buckets)
    if N_pad < N0 or E_pad < E0 or O_pad < O0:
        raise ValueError(
            f"Target bucket ({N_pad}, {E_pad}, {O_pad}) smaller than sample ({N0}, {E0}, {O0})"
        )

    def _pad_1d(arr: np.ndarray, target: int, fill: Any = 0) -> np.ndarray:
        out = np.full((target,), fill, dtype=arr.dtype)
        out[: arr.shape[0]] = arr
        return out

    def _pad_2d(arr: np.ndarray, t0: int, t1: int, fill: Any = 0) -> np.ndarray:
        out = np.full((t0, t1), fill, dtype=arr.dtype)
        out[: arr.shape[0], : arr.shape[1]] = arr
        return out

    def _pad_3d(arr: np.ndarray, t0: int, t1: int, t2: int, fill: Any = 0) -> np.ndarray:
        out = np.full((t0, t1, t2), fill, dtype=arr.dtype)
        out[: arr.shape[0], : arr.shape[1], : arr.shape[2]] = arr
        return out

    def _pad_4d(arr: np.ndarray, t0: int, t1: int, t2: int, t3: int, fill: Any = 0) -> np.ndarray:
        out = np.full((t0, t1, t2, t3), fill, dtype=arr.dtype)
        out[: arr.shape[0], : arr.shape[1], : arr.shape[2], : arr.shape[3]] = arr
        return out

    # Also update cached ref_density_blocks inside spectral_cache if present so shape matches O_pad
    new_cache = sample.spectral_cache
    if sample.spectral_cache is not None and (
        sample.spectral_cache.ref_density_blocks.shape[0] != E_pad
        or sample.spectral_cache.ref_density_blocks.shape[1] != O_pad
    ):
        sc = sample.spectral_cache
        new_cache = ReferenceSpectralCache(
            kpoints=sc.kpoints,
            k_weights=sc.k_weights,
            S_k=sc.S_k,
            S_inv_half=sc.S_inv_half,
            A_ref=sc.A_ref,
            eps_ref=sc.eps_ref,
            mu_ref=sc.mu_ref,
            e_ref=sc.e_ref,
            U_ref=sc.U_ref,
            n_electrons=sc.n_electrons,
            smearing_eV=sc.smearing_eV,
            fermi_dos_weight=sc.fermi_dos_weight,
            ref_orbital_occ=sc.ref_orbital_occ,
            ref_atom_occ=sc.ref_atom_occ,
            ref_density_blocks=_pad_4d(sc.ref_density_blocks, E_pad, O_pad, O_pad, sample.n_comp, 0.0),
            cond_S_max=sc.cond_S_max,
        )

    # For padded edges, point rev_edge_idx to itself so Hermiticity gather stays in-bounds
    rev_pad = np.arange(E_pad, dtype=np.int32)
    rev_pad[:E0] = sample.rev_edge_idx

    ref_node_occ_pad = (
        _pad_2d(sample.ref_node_orb_occ, N_pad, O_pad, 0.0)
        if sample.ref_node_orb_occ is not None
        else None
    )
    ref_dens_pad = (
        _pad_4d(sample.ref_density_blocks, E_pad, O_pad, O_pad, sample.n_comp, 0.0)
        if sample.ref_density_blocks is not None
        else None
    )
    nonphys_node_pad = (
        _pad_2d(sample.nonphys_node_target, N_pad, O_pad, 0.0)
        if sample.nonphys_node_target is not None
        else None
    )
    nonphys_edge_pad = (
        _pad_4d(sample.nonphys_edge_target, E_pad, O_pad, O_pad, sample.n_comp, 0.0)
        if sample.nonphys_edge_target is not None
        else None
    )

    return GraphSample(
        structure_id=sample.structure_id,
        n_atoms=sample.n_atoms,
        n_edges=sample.n_edges,
        n_ao=sample.n_ao,
        max_orb=O_pad,
        n_comp=sample.n_comp,
        spinful=sample.spinful,
        n_electrons=sample.n_electrons,
        atom_z=_pad_1d(sample.atom_z, N_pad, 0),
        node_shell_feats=_pad_2d(sample.node_shell_feats, N_pad, sample.node_shell_feats.shape[1], 0.0),
        node_mask=_pad_1d(sample.node_mask, N_pad, 0.0),
        orb_mask=_pad_2d(sample.orb_mask, N_pad, O_pad, 0.0),
        orb_l=_pad_2d(sample.orb_l, N_pad, O_pad, -1),
        ao_starts=sample.ao_starts.copy(),
        src_idx=_pad_1d(sample.src_idx, E_pad, 0),
        dst_idx=_pad_1d(sample.dst_idx, E_pad, 0),
        rev_edge_idx=rev_pad,
        R_vec=_pad_2d(sample.R_vec, E_pad, 3, 0),
        edge_vec=_pad_2d(sample.edge_vec, E_pad, 3, 0.0),
        edge_dist=_pad_1d(sample.edge_dist, E_pad, 0.0),
        edge_geom_feats=_pad_2d(sample.edge_geom_feats, E_pad, sample.edge_geom_feats.shape[1], 0.0),
        edge_s_summary=_pad_2d(sample.edge_s_summary, E_pad, sample.edge_s_summary.shape[1], 0.0),
        edge_mask=_pad_1d(sample.edge_mask, E_pad, 0.0),
        is_self_edge=_pad_1d(sample.is_self_edge, E_pad, 0.0),
        block_mask=_pad_3d(sample.block_mask, E_pad, O_pad, O_pad, 0.0),
        S_blocks=_pad_4d(sample.S_blocks, E_pad, O_pad, O_pad, sample.n_comp, 0.0),
        H_target=_pad_4d(sample.H_target, E_pad, O_pad, O_pad, sample.n_comp, 0.0),
        unique_R=sample.unique_R.copy(),
        edge_r_idx=_pad_1d(sample.edge_r_idx, E_pad, 0),
        scatter_r_idx=sample.scatter_r_idx.copy(),
        scatter_row_idx=sample.scatter_row_idx.copy(),
        scatter_col_idx=sample.scatter_col_idx.copy(),
        scatter_edge_idx=sample.scatter_edge_idx.copy(),
        scatter_a_idx=sample.scatter_a_idx.copy(),
        scatter_b_idx=sample.scatter_b_idx.copy(),
        counts=list(sample.counts),
        ls_per_atom=[list(ls) for ls in sample.ls_per_atom],
        species_per_atom=list(sample.species_per_atom),
        lattice=sample.lattice.copy(),
        site_positions=sample.site_positions.copy(),
        orbital_order=sample.orbital_order,
        data_hash=sample.data_hash,
        split_role=sample.split_role,
        spectral_cache=new_cache,
        ref_node_orb_occ=ref_node_occ_pad,
        ref_density_blocks=ref_dens_pad,
        nonphys_node_target=nonphys_node_pad,
        nonphys_edge_target=nonphys_edge_pad,
    )


def assemble_bloch_jax(
    H_blocks: Any,
    sample: GraphSample,
    kpoints: Any,
    *,
    enforce_hermitian: bool = True,
) -> Any:
    """Differentiably assemble dense Bloch matrices `H(k)` of shape `(n_k, n_ao, n_ao)` in JAX.

    Matches `deeph_metal.physics.spectral.assemble_bloch_matrix` exactly.
    """
    import jax
    import jax.numpy as jnp

    n_R = sample.unique_R.shape[0]
    n_ao = int(sample.n_ao)
    vals_re = H_blocks[sample.scatter_edge_idx, sample.scatter_a_idx, sample.scatter_b_idx, 0]
    H_R_re = jnp.zeros((n_R, n_ao, n_ao), dtype=jnp.float32).at[
        sample.scatter_r_idx, sample.scatter_row_idx, sample.scatter_col_idx
    ].add(vals_re)

    if sample.n_comp == 2:
        vals_im = H_blocks[sample.scatter_edge_idx, sample.scatter_a_idx, sample.scatter_b_idx, 1]
        H_R_im = jnp.zeros((n_R, n_ao, n_ao), dtype=jnp.float32).at[
            sample.scatter_r_idx, sample.scatter_row_idx, sample.scatter_col_idx
        ].add(vals_im)
        H_R = H_R_re.astype(jnp.complex64) + 1j * H_R_im.astype(jnp.complex64)
    else:
        H_R = H_R_re.astype(jnp.complex64)

    k_arr = jnp.asarray(kpoints, dtype=jnp.float32)
    R_arr = jnp.asarray(sample.unique_R, dtype=jnp.float32)
    angles = 2.0 * jnp.pi * jnp.einsum("kd,rd->kr", k_arr, R_arr, precision=jax.lax.Precision.HIGHEST)
    phases = jnp.cos(angles).astype(jnp.complex64) + 1j * jnp.sin(angles).astype(jnp.complex64)
    # Use Precision.HIGHEST to avoid CUDA TF32 10-bit mantissa truncation on Bloch Hamiltonians!
    H_k = jnp.einsum("kr,rij->kij", phases, H_R, precision=jax.lax.Precision.HIGHEST)
    if enforce_hermitian:
        H_k = 0.5 * (H_k + jnp.swapaxes(jnp.conj(H_k), -1, -2))
    return H_k


def unpad_edge_blocks_to_H_R(
    H_blocks: np.ndarray,
    sample: GraphSample,
) -> dict[tuple[int, int, int], sp.csc_matrix]:
    """Convert predicted edge blocks `(E_pad, max_orb, max_orb, n_comp)` back to `{R: csc_matrix}`."""
    arr = np.asarray(H_blocks)
    n_ao = int(sample.n_ao)
    starts = sample.ao_starts
    dense_by_r: dict[tuple[int, int, int], np.ndarray] = {}

    for e in range(sample.n_edges):
        r = (int(sample.R_vec[e, 0]), int(sample.R_vec[e, 1]), int(sample.R_vec[e, 2]))
        i = int(sample.src_idx[e])
        j = int(sample.dst_idx[e])
        ci = int(starts[i + 1] - starts[i])
        cj = int(starts[j + 1] - starts[j])
        mat = dense_by_r.setdefault(r, np.zeros((n_ao, n_ao), dtype=np.complex128))
        blk = arr[e, :ci, :cj, 0].astype(np.complex128)
        if sample.n_comp == 2:
            blk = blk + 1j * arr[e, :ci, :cj, 1].astype(np.complex128)
        mat[starts[i] : starts[i + 1], starts[j] : starts[j + 1]] = blk

    out: dict[tuple[int, int, int], sp.csc_matrix] = {}
    for r, m in dense_by_r.items():
        csc = sp.csc_matrix(m, dtype=np.complex128)
        csc.eliminate_zeros()
        out[r] = csc
    return out


def export_predicted_hamiltonian_h5(
    H_blocks: np.ndarray,
    sample: GraphSample,
    out_dir: str | Path,
    *,
    h_filename: str = "hamiltonians_pred.h5",
    include_overlap: bool = True,
    use_npz: bool = False,
) -> Path:
    """Export predicted edge blocks as a DeepH-v1 directory readable by `deeph_metal.physics.evaluator`."""
    H_R_pred = unpad_edge_blocks_to_H_R(H_blocks, sample)
    S_R = unpad_edge_blocks_to_H_R(sample.S_blocks, sample) if include_overlap else None

    elements_orbital_map: dict[str, list[int]] = {}
    for sp_name, ls in zip(sample.species_per_atom, sample.ls_per_atom):
        elements_orbital_map.setdefault(sp_name, list(ls))

    return write_deeph_v1_csr(
        out_dir,
        lattice=sample.lattice,
        site_positions=sample.site_positions,
        species_per_atom=sample.species_per_atom,
        elements_orbital_map=elements_orbital_map,
        H_R=H_R_pred,
        S_R=S_R,
        spinful=sample.spinful,
        orthogonal_basis=not include_overlap,
        n_electrons=sample.n_electrons,
        orbital_order=sample.orbital_order,
        h_filename=h_filename,
        use_npz=use_npz,
    )


def _read_manifest_lookup(manifest_csv: str | Path | None) -> dict[str, dict[str, str]]:
    if manifest_csv is None:
        return {}
    p = Path(manifest_csv)
    if not p.is_file():
        return {}
    out: dict[str, dict[str, str]] = {}
    with p.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sid = str(row.get("structure_id", "")).strip()
            if sid:
                out[sid] = dict(row)
    return out


def load_dataset_from_split(
    dft_root: str | Path,
    split_json: str | Path,
    role: str,
    *,
    manifest_csv: str | Path | None = None,
    allow_locked_test: bool = False,
    max_structures: int | None = None,
    r_cut: float = 8.0,
    n_rbf: int = 32,
    compute_spectral_cache: bool = False,
    kmesh: tuple[int, int, int] = (4, 4, 4),
    smearing_eV: float = 0.05,
    pad_to_buckets: bool = True,
    orb_bucket_override: int | None = None,
    symmetrize: bool = True,
) -> tuple[list[GraphSample], dict[str, str]]:
    """Load structures for `role` strictly enforcing `split.json` and `locked_test` guard.

    Raises `PermissionError` if `role == "locked_test"` and `locked_test=True` unless
    `allow_locked_test=True` is explicitly provided.
    """
    split_path = Path(split_json)
    split_doc = json.loads(split_path.read_text(encoding="utf-8"))
    # Strict enforcement via deeph_metal.data.manifest.load_split_ids
    structure_ids = load_split_ids(split_doc, role, allow_locked_test=allow_locked_test)
    if max_structures is not None and max_structures > 0:
        structure_ids = structure_ids[: int(max_structures)]

    manifest_map = _read_manifest_lookup(manifest_csv)
    root = Path(dft_root)
    samples: list[GraphSample] = []
    hash_acc = hashlib.sha256()

    # Determine common orbital bucket across split if padding enabled
    raw_structs: list[tuple[str, DeepHStructure, float | None, str]] = []
    max_orb_all = 1
    for sid in structure_ids:
        mrow = manifest_map.get(sid, {})
        rel = mrow.get("source_relpath") or sid
        sdir = root / rel
        ne_val: float | None = None
        if mrow.get("n_electrons"):
            try:
                ne_val = float(mrow["n_electrons"])
            except ValueError:
                ne_val = None
        struct = load_deeph_structure(
            sdir,
            symmetrize=symmetrize,
            n_electrons_override=ne_val,
        )
        max_orb_all = max(max_orb_all, max(struct.counts))
        dhash = str(mrow.get("data_hash", ""))
        hash_acc.update(f"{sid}:{dhash}\n".encode("utf-8"))
        raw_structs.append((sid, struct, ne_val, dhash))

    if orb_bucket_override is not None:
        if int(orb_bucket_override) < max_orb_all:
            raise ValueError(
                f"orb_bucket_override={orb_bucket_override} < max orbital count {max_orb_all} in role={role!r}"
            )
        orb_bucket = int(orb_bucket_override)
    else:
        orb_bucket = _select_bucket(max_orb_all, DEFAULT_ORB_BUCKETS) if pad_to_buckets else max_orb_all
    for sid, struct, ne_val, dhash in raw_structs:
        sample = build_graph_sample(
            struct,
            structure_id=sid,
            r_cut=r_cut,
            n_rbf=n_rbf,
            max_orb_override=orb_bucket if pad_to_buckets else None,
            compute_spectral_cache=compute_spectral_cache,
            kmesh=kmesh,
            smearing_eV=smearing_eV,
            n_electrons_override=ne_val,
            data_hash=dhash,
            split_role=role,
        )
        if pad_to_buckets:
            sample = pad_graph_to_bucket(sample, orb_bucket=orb_bucket)
        samples.append(sample)

    meta = {
        "split_hash": str(split_doc.get("split_hash", "")),
        "data_hash": hash_acc.hexdigest()[:16],
        "role": role,
        "n_structures": str(len(samples)),
    }
    return samples, meta
