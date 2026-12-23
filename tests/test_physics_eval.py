"""Comprehensive T03 unit & numerical verification tests for DeepH metal physics evaluator."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

from deeph_metal.physics.evaluator import (
    RESULTS_CSV_COLUMNS,
    EvaluationConfig,
    EvaluationMetadata,
    evaluate_batch,
    evaluate_pair,
    evaluate_structures,
    write_results_csv,
)
from deeph_metal.physics.io import (
    HAS_H5PY,
    DeepHStructure,
    HermiticityError,
    build_orbital_order_permutation,
    check_hermiticity,
    load_deeph_structure,
    openmx_to_wiki_permutation,
    write_deeph_v1_csr,
)
from deeph_metal.physics.spectral import (
    IllConditionedOverlapError,
    build_response_kernel_G,
    compute_kpoint_subspace_metrics,
    compute_near_fermi_energy_metrics,
    compute_projected_step_divergence,
    compute_route_b_response,
    fermi_dirac_derivative,
    generate_kmesh,
    solve_fermi_level,
    solve_generalized_eigen,
    verify_first_order_occupation_response,
)

MOTE2_DIR = Path(
    "/Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/"
    "AutoWannier-research/tests/MoTe2/preprocessed"
)
MOTE2_SOC_DIR = Path(
    "/Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/"
    "AutoWannier-research/tests/MoTe2_soc/preprocessed"
)


def _make_synthetic_structure(
    H_R: dict[tuple[int, int, int], np.ndarray],
    S_R: dict[tuple[int, int, int], np.ndarray],
    *,
    n_electrons: float,
    spinful: bool = False,
    orbital_order: str = "wiki",
) -> DeepHStructure:
    sample = next(iter(H_R.values()))
    n_ao = int(sample.shape[0])
    H_sp = {r: sp.csc_matrix(m, dtype=np.complex128) for r, m in H_R.items()}
    S_sp = {r: sp.csc_matrix(m, dtype=np.complex128) for r, m in S_R.items()}
    lat = np.eye(3, dtype=np.float64) * 4.0
    rlat = 2.0 * np.pi * np.linalg.inv(lat).T
    return DeepHStructure(
        n_ao=n_ao,
        counts=[n_ao],
        ls_per_atom=[[0]],
        species_per_atom=["X"],
        lattice=lat,
        rlat=rlat,
        site_positions=np.zeros((3, 1), dtype=np.float64),
        H_R=H_sp,
        S_R=S_sp,
        spinful=spinful,
        orthogonal_basis=False,
        n_electrons=n_electrons,
        orbital_order=orbital_order,
        raw_h_hermiticity=check_hermiticity(H_sp),
        raw_s_hermiticity=check_hermiticity(S_sp),
    )


def _make_periodic_nonorthogonal_metal(seed: int = 7) -> tuple[
    dict[tuple[int, int, int], np.ndarray],
    dict[tuple[int, int, int], np.ndarray],
]:
    """Create a strictly Hermitian periodic 4-orbital non-orthogonal metallic Hamiltonian."""
    rng = np.random.default_rng(seed)
    n = 4
    # On-site Hermitian H(0) with bands straddling 0 eV
    A0 = rng.normal(0.0, 0.35, size=(n, n)) + 1j * rng.normal(0.0, 0.15, size=(n, n))
    H0 = 0.5 * (A0 + A0.conj().T) + np.diag([-0.6, -0.05, 0.08, 0.75])
    # Hopping H(1,0,0) and conjugate H(-1,0,0) = H(1,0,0)^H
    H1 = rng.normal(0.0, 0.12, size=(n, n)) + 1j * rng.normal(0.0, 0.05, size=(n, n))
    H2 = rng.normal(0.0, 0.08, size=(n, n)) + 1j * rng.normal(0.0, 0.03, size=(n, n))

    # Non-trivial strictly positive-definite overlap S(k)
    B0 = rng.normal(0.0, 0.08, size=(n, n))
    S0 = np.eye(n, dtype=np.complex128) + 0.5 * (B0 + B0.T)
    S1 = rng.normal(0.0, 0.03, size=(n, n)) + 1j * rng.normal(0.0, 0.01, size=(n, n))

    H_R = {
        (0, 0, 0): H0,
        (1, 0, 0): H1,
        (-1, 0, 0): H1.conj().T,
        (0, 1, 0): H2,
        (0, -1, 0): H2.conj().T,
    }
    S_R = {
        (0, 0, 0): S0,
        (1, 0, 0): S1,
        (-1, 0, 0): S1.conj().T,
    }
    return H_R, S_R


# ---------------------------------------------------------------------------
# 1. Exact two-level analytical test (§3.3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("d_meV", "expected_shift_meV"),
    [
        (1.0, float(np.sqrt(1.0**2 + 2.0**2) - 1.0)),  # 1.2360679775 meV
        (100.0, float(np.sqrt(100.0**2 + 2.0**2) - 100.0)),  # 0.0199980004 meV
    ],
)
def test_two_level_analytical_splitting_and_zero_cluster_projector(
    d_meV: float, expected_shift_meV: float
) -> None:
    """§3.3 hand-calculated test: S=I, H=diag(-d,d), real off-diag v=2 meV.

    - d=1 meV -> Delta eps_+ = 1.236068 meV
    - d=100 meV -> Delta eps_+ = 0.019998 meV
    - Full 2D cluster projector error ||P - P_hat||_F === 0 strictly!
    """
    d = d_meV * 1e-3  # eV
    v = 2.0e-3  # eV
    H_ref = np.array([[-d, 0.0], [0.0, d]], dtype=np.complex128)
    H_pred = np.array([[-d, v], [v, d]], dtype=np.complex128)
    S = np.eye(2, dtype=np.complex128)

    # Direct generalized eigensolver check
    ev_ref, _, _ = solve_generalized_eigen(H_ref, S)
    ev_pred, _, _ = solve_generalized_eigen(H_pred, S)
    shift_pos_meV = 1000.0 * (ev_pred[1] - ev_ref[1])
    assert shift_pos_meV == pytest.approx(expected_shift_meV, abs=1e-9)
    if d_meV == 1.0:
        assert shift_pos_meV == pytest.approx(1.2360679775, abs=1e-6)
    else:
        assert shift_pos_meV == pytest.approx(0.0199980004, abs=1e-6)

    # Full evaluator check: half-filled (n_electrons=2 for spinless 2-level => mu=0 by symmetry)
    ref = _make_synthetic_structure({(0, 0, 0): H_ref}, {(0, 0, 0): S}, n_electrons=2.0)
    pred = _make_synthetic_structure({(0, 0, 0): H_pred}, {(0, 0, 0): S}, n_electrons=2.0)
    cfg = EvaluationConfig(kmesh=(1, 1, 1), window_eV=0.25, smearing_eV=0.05)
    res = evaluate_structures(ref, pred, config=cfg)

    assert res.ok
    assert res.details["mu_ref_eV"] == pytest.approx(0.0, abs=1e-12)
    assert res.details["mu_pred_eV"] == pytest.approx(0.0, abs=1e-12)
    # Both levels shift by +/- expected_shift_meV => E_W == expected_shift_meV
    assert res.row["E_W_meV"] == pytest.approx(expected_shift_meV, abs=1e-9)
    # Full 2D cluster spans C^2 for both ref and pred => projector error strictly 0!
    assert res.row["projector_error"] == pytest.approx(0.0, abs=1e-15)
    assert res.row["rank_delta"] == pytest.approx(0.0, abs=1e-15)


# ---------------------------------------------------------------------------
# 2. Global gauge shift invariance H -> H + c S (§3.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shift_c_eV", [3.7, -11.25])
def test_gauge_shift_invariance(shift_c_eV: float) -> None:
    """Under H_pred(R) = H_ref(R) + c S(R), relative spectrum and aligned H-MAE are strictly invariant."""
    H_R, S_R = _make_periodic_nonorthogonal_metal(seed=11)
    H_shifted = {r: H_R[r] + shift_c_eV * S_R.get(r, np.zeros_like(H_R[r])) for r in H_R}

    ref = _make_synthetic_structure(H_R, S_R, n_electrons=4.0)
    pred = _make_synthetic_structure(H_shifted, S_R, n_electrons=4.0)
    cfg = EvaluationConfig(kmesh=(4, 4, 1), window_eV=0.5, smearing_eV=0.05)
    res = evaluate_structures(ref, pred, config=cfg)

    assert res.ok
    assert res.details["mu_pred_eV"] - res.details["mu_ref_eV"] == pytest.approx(shift_c_eV, abs=1e-10)
    assert res.row["E_W_meV"] == pytest.approx(0.0, abs=1e-10)
    assert res.row["E95_meV"] == pytest.approx(0.0, abs=1e-10)
    assert res.row["projector_error"] == pytest.approx(0.0, abs=1e-12)
    assert res.details["subspace"]["smooth_projector_error"] == pytest.approx(0.0, abs=1e-12)
    assert res.row["occupation_mismatch"] == pytest.approx(0.0, abs=1e-15)
    assert res.row["H_MAE_raw_meV"] > 100.0  # raw H-MAE sees the huge shift
    assert res.row["H_MAE_aligned_meV"] == pytest.approx(0.0, abs=1e-10)
    assert res.details["realspace_h_mae"]["global_gauge_shift_eV"] == pytest.approx(shift_c_eV, abs=1e-11)


# ---------------------------------------------------------------------------
# 3. Degenerate cluster unitary rotation invariance + unequal rank / empty window
# ---------------------------------------------------------------------------


def test_degenerate_cluster_unitary_rotation_invariance() -> None:
    """Arbitrary unitary rotation within a degenerate band cluster leaves P, smooth-g, and E_W invariant."""
    rng = np.random.default_rng(42)
    n = 5
    # Exact 3-fold degenerate cluster at e = 0 inside W = 0.25 eV; 2 outside bands at +/- 1.2 eV
    e_vals = np.array([-1.2, 0.0, 0.0, 0.0, 1.2], dtype=np.float64)
    # Random orthonormal eigenbasis U_ref
    M = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    U_ref, _ = la.qr(M)

    # Random 3x3 unitary Q inside the degenerate subspace (indices 1, 2, 3)
    G3 = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Q3, _ = la.qr(G3)
    Q_full = np.eye(n, dtype=np.complex128)
    Q_full[1:4, 1:4] = Q3
    U_rot = U_ref @ Q_full

    sub = compute_kpoint_subspace_metrics(U_ref, e_vals, U_rot, e_vals, window_eV=0.25)
    assert sub["rank_ref"] == 3
    assert sub["rank_pred"] == 3
    assert sub["equal_rank"] is True
    assert sub["projector_error"] == pytest.approx(0.0, abs=1e-14)
    assert sub["sin_theta_max"] == pytest.approx(0.0, abs=1e-7)
    assert sub["smooth_projector_error"] == pytest.approx(0.0, abs=1e-14)

    # Energy metric invariance
    nf = compute_near_fermi_energy_metrics(e_vals[None, :], e_vals[None, :], np.array([1.0]), window_eV=0.25)
    assert nf["E_W_meV"] == pytest.approx(0.0, abs=1e-15)


def test_unequal_rank_and_both_empty_projector_handling() -> None:
    """Verify unequal rank ||P - P_hat||_F^2/(r + r_hat) and both-empty NaN reporting."""
    U = np.eye(4, dtype=np.complex128)
    # Ref has 2 states in window (indices 1,2), pred has 3 states (indices 1,2,3)
    # ||P - P_hat||_F^2 = 2 + 3 - 2*2 = 1 -> normalized by 2+3 = 5 => 0.2
    sub_uneq = compute_kpoint_subspace_metrics(
        U, np.array([-1.0, -0.05, 0.05, 0.5]), U, np.array([-1.0, -0.05, 0.05, 0.1]), window_eV=0.25
    )
    assert sub_uneq["equal_rank"] is False
    assert sub_uneq["rank_delta"] == 1
    assert sub_uneq["projector_frob_sq"] == pytest.approx(1.0, abs=1e-14)
    assert sub_uneq["projector_error"] == pytest.approx(1.0 / 5.0, abs=1e-14)

    # Both empty: gapped insulator
    sub_empty = compute_kpoint_subspace_metrics(
        U, np.array([-1.0, -0.8, 0.8, 1.0]), U, np.array([-1.1, -0.7, 0.9, 1.1]), window_eV=0.25
    )
    assert sub_empty["both_empty"] is True
    assert np.isnan(sub_empty["projector_error"])

    nf_empty = compute_near_fermi_energy_metrics(
        np.array([[-1.0, -0.8, 0.8, 1.0]]),
        np.array([[-1.1, -0.7, 0.9, 1.1]]),
        np.array([1.0]),
        window_eV=0.25,
    )
    assert nf_empty["empty_window"] is True
    assert np.isnan(nf_empty["E_W_meV"])
    assert nf_empty["band_gap_ref_eV"] == pytest.approx(1.6, abs=1e-12)
    assert nf_empty["band_gap_error_meV"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Hermiticity residual detection (NEVER silently fix!)
# ---------------------------------------------------------------------------


def test_hermiticity_residual_detected_and_not_silently_fixed(tmp_path: Path) -> None:
    """Raw Hermiticity residual is always detected before optional symmetrization."""
    H0 = np.array([[0.1, 0.2], [0.25, -0.1]], dtype=np.complex128)  # asymmetry = 0.05 eV
    H1 = np.array([[0.0, 0.03], [0.0, 0.0]], dtype=np.complex128)  # missing (-1,0,0) conjugate partner!
    S0 = np.eye(2, dtype=np.complex128)

    d = write_deeph_v1_csr(
        tmp_path / "nonherm",
        lattice=np.eye(3) * 4.0,
        site_positions=np.zeros((3, 1)),
        species_per_atom=["Al"],
        elements_orbital_map={"Al": [0, 0]},
        H_R={(0, 0, 0): H0, (1, 0, 0): H1},
        S_R={(0, 0, 0): S0},
        n_electrons=2.0,
        h_filename="hamiltonian.npz",
        s_filename="overlap.npz",
        use_npz=True,
    )

    # Strict load must raise HermiticityError
    with pytest.raises(HermiticityError):
        load_deeph_structure(d, hermitian_tol=1e-4, symmetrize=False)

    # Default load (symmetrize=False) must NOT silently modify H(R)
    raw = load_deeph_structure(d, hermitian_tol=None, symmetrize=False)
    assert raw.symmetrized is False
    assert raw.raw_h_hermitian_residual_eV == pytest.approx(0.05, abs=1e-12)
    assert raw.raw_h_hermiticity.missing_conjugate_pairs == 1
    assert check_hermiticity(raw.H_R).max_residual == pytest.approx(0.05, abs=1e-12)

    # Explicit symmetrize=True records RAW residual BEFORE fixing
    sym = load_deeph_structure(d, hermitian_tol=None, symmetrize=True)
    assert sym.symmetrized is True
    assert sym.raw_h_hermitian_residual_eV == pytest.approx(0.05, abs=1e-12)
    assert check_hermiticity(sym.H_R).max_residual < 1e-14


# ---------------------------------------------------------------------------
# 5. Ill-conditioned and non-PD overlap S flagging
# ---------------------------------------------------------------------------


def test_ill_conditioned_and_non_pd_overlap_flagging() -> None:
    """Ill-conditioned S(k) is flagged with exact cond_S_max; non-PD S(k) emits failure_reason."""
    H0 = np.diag([-0.1, 0.1]).astype(np.complex128)
    # 5a. Ill-conditioned but strictly PD: lambda_min=1e-8, lambda_max=2.0 -> cond=2e8
    S_ill = np.diag([1e-8, 2.0]).astype(np.complex128)
    ref_ill = _make_synthetic_structure({(0, 0, 0): H0}, {(0, 0, 0): S_ill}, n_electrons=2.0)
    cfg = EvaluationConfig(kmesh=(1, 1, 1), cond_warn_tol=1e6, fail_on_ill_conditioned=False)
    res_ill = evaluate_structures(ref_ill, ref_ill, config=cfg)
    assert res_ill.ok
    assert res_ill.row["cond_S_max"] == pytest.approx(2.0e8, rel=1e-6)
    assert res_ill.details["ill_conditioned_S"] is True

    # With fail_on_ill_conditioned=True, emits clean failure_reason instead of crashing
    cfg_strict = EvaluationConfig(kmesh=(1, 1, 1), cond_warn_tol=1e6, fail_on_ill_conditioned=True)
    res_strict = evaluate_structures(ref_ill, ref_ill, config=cfg_strict)
    assert not res_strict.ok
    assert "ill_conditioned_S" in res_strict.row["failure_reason"]

    # 5b. Non-PD overlap: lambda_min = -0.05
    S_bad = np.diag([-0.05, 1.0]).astype(np.complex128)
    with pytest.raises(IllConditionedOverlapError):
        solve_generalized_eigen(H0, S_bad)

    ref_bad = _make_synthetic_structure({(0, 0, 0): H0}, {(0, 0, 0): S_bad}, n_electrons=2.0)
    res_bad = evaluate_structures(ref_bad, ref_bad, config=cfg)
    assert not res_bad.ok
    assert "IllConditionedOverlapError" in res_bad.row["failure_reason"]
    assert res_bad.row["accept"] is False
    assert res_bad.row["fallback"] is True


# ---------------------------------------------------------------------------
# 6. Route B response operator G_mn degenerate limit & first-order Delta-f (T10)
# ---------------------------------------------------------------------------


def test_route_b_G_degenerate_limit_and_first_order_response() -> None:
    """Verify G_mn finite degenerate limit, O(alpha^2) first-order Delta-f & Delta-mu accuracy, and insulator guard."""
    tau = 0.05
    # 6a. Exact & near-degenerate limit
    e_deg = np.array([-0.2, 0.0, 0.0, 1e-10, 0.3], dtype=np.float64)
    G = build_response_kernel_G(e_deg, tau)
    assert np.all(np.isfinite(G))
    assert np.allclose(G, G.T, atol=1e-14)
    expected_fp0 = float(fermi_dirac_derivative(0.0, tau))  # -1/(4*tau) = -5.0
    assert G[1, 1] == pytest.approx(expected_fp0, rel=1e-12)
    assert G[1, 2] == pytest.approx(expected_fp0, rel=1e-12)
    assert G[1, 3] == pytest.approx(expected_fp0, rel=1e-10)

    # 6b. Multi-k metallic first-order Delta-rho and Delta-mu vs exact finite difference
    rng = np.random.default_rng(123)
    n_k, n_orb = 4, 5
    A_ref_list = []
    dA_list = []
    for _ in range(n_k):
        M = rng.normal(0.0, 0.3, size=(n_orb, n_orb)) + 1j * rng.normal(0.0, 0.2, size=(n_orb, n_orb))
        A = 0.5 * (M + M.conj().T) + np.diag([-0.6, -0.08, 0.02, 0.12, 0.8])
        P = rng.normal(0.0, 0.1, size=(n_orb, n_orb)) + 1j * rng.normal(0.0, 0.05, size=(n_orb, n_orb))
        dA = 0.5 * (P + P.conj().T)
        A_ref_list.append(A)
        dA_list.append(dA)
    weights = np.full(n_k, 1.0 / n_k)

    ver = verify_first_order_occupation_response(
        A_ref_list, dA_list, weights, n_electrons=5.0, tau_eV=0.05, alphas=(1e-2, 1e-3, 1e-4)
    )
    assert ver["delta_mu_valid"] is True
    s0, s1, s2 = ver["scaling"]
    # Relative error must scale linearly with alpha (remainder is O(alpha^2))
    assert s1["drho_rel_err"] < 1e-3
    assert s2["drho_rel_err"] < 1e-4
    assert s0["drho_rel_err"] / s1["drho_rel_err"] == pytest.approx(10.0, rel=0.15)
    assert s1["delta_mu_rel_err"] < 1e-3
    assert s0["delta_mu_rel_err"] / s1["delta_mu_rel_err"] == pytest.approx(10.0, rel=0.15)

    # 6c. Zero-denominator guard (wide-gap insulator at small tau)
    e_ins = [np.array([-3.0, -2.5, 2.5, 3.0])]
    U_ins = [np.eye(4, dtype=np.complex128)]
    dA_ins = [np.diag([0.05, -0.02, 0.03, 0.01]).astype(np.complex128)]
    resp_ins = compute_route_b_response(e_ins, U_ins, dA_ins, np.array([1.0]), tau_eV=0.025)
    assert resp_ins["delta_mu_valid"] is False
    assert resp_ins["delta_mu"] == 0.0
    assert np.isfinite(resp_ins["loss_resp"])


def test_route_a_projected_step_divergence() -> None:
    """Verify D_PP captures intra-window steps and D_PQ captures cross-window coupling."""
    U_win = np.eye(4, dtype=np.complex128)[:, :2]  # first 2 orbitals in window
    dA_pp_only = np.zeros((4, 4), dtype=np.complex128)
    dA_pp_only[:2, :2] = np.array([[0.0, 0.1], [0.1, 0.0]])
    dA_pq_only = np.zeros((4, 4), dtype=np.complex128)
    dA_pq_only[:2, 2:] = np.array([[0.2, 0.0], [0.0, 0.0]])
    dA_pq_only[2:, :2] = dA_pq_only[:2, 2:].conj().T

    r_pp = compute_projected_step_divergence([dA_pp_only], U_win)
    assert r_pp["D_PP"] == pytest.approx(np.sqrt(0.02), rel=1e-12)
    assert r_pp["D_PQ"] == pytest.approx(0.0, abs=1e-14)

    r_pq = compute_projected_step_divergence([dA_pq_only], U_win)
    assert r_pq["D_PP"] == pytest.approx(0.0, abs=1e-14)
    assert r_pq["D_PQ"] == pytest.approx(0.2, rel=1e-12)


# ---------------------------------------------------------------------------
# 7. DeepH-v1 CSR synthetic round-trip + orbital order + CSV schema
# ---------------------------------------------------------------------------


def test_orbital_order_openmx_to_wiki_matches_deeph_dock() -> None:
    """Verify BASIS_TRANS_OPENMX2WIKI permutations and mismatch detection."""
    assert list(openmx_to_wiki_permutation(0)) == [0]
    assert list(openmx_to_wiki_permutation(1)) == [1, 2, 0]
    assert list(openmx_to_wiki_permutation(2)) == [2, 4, 0, 3, 1]
    assert list(openmx_to_wiki_permutation(3)) == [6, 4, 2, 0, 1, 3, 5]

    p_fw = build_orbital_order_permutation([[0, 1]], spinful=False, src_order="openmx", dst_order="wiki")
    p_bw = build_orbital_order_permutation([[0, 1]], spinful=False, src_order="wiki", dst_order="openmx")
    assert list(p_fw[p_bw]) == [0, 1, 2, 3]

    H_R, S_R = _make_periodic_nonorthogonal_metal(seed=5)
    ref = _make_synthetic_structure(H_R, S_R, n_electrons=4.0, orbital_order="wiki")
    pred = _make_synthetic_structure(H_R, S_R, n_electrons=4.0, orbital_order="openmx")
    res = evaluate_structures(ref, pred, config=EvaluationConfig(kmesh=(2, 2, 1)))
    assert not res.ok
    assert "orbital_order_mismatch" in res.row["failure_reason"]


@pytest.mark.parametrize("use_h5", [False, pytest.param(True, marks=pytest.mark.skipif(not HAS_H5PY, reason="h5py not installed"))])
@pytest.mark.parametrize("spinful,overlap_spatial_only", [(False, False), (True, True), (True, False)])
def test_deeph_v1_csr_roundtrip_and_evaluator_csv(
    tmp_path: Path, use_h5: bool, spinful: bool, overlap_spatial_only: bool
) -> None:
    """Round-trip synthetic DeepH-v1 CSR (spinless, spinful spatial-only S, spinful pre-doubled S)."""
    rng = np.random.default_rng(99)
    n_spatial = 4  # 1 atom with s + p orbitals = 4 spatial AOs
    n_ao = n_spatial * (2 if spinful else 1)

    A0 = rng.normal(0.0, 0.25, size=(n_ao, n_ao)) + (1j * rng.normal(0.0, 0.05, size=(n_ao, n_ao)) if spinful else 0.0)
    H0 = 0.5 * (A0 + A0.conj().T) + np.diag(np.linspace(-0.5, 0.5, n_ao))
    H1 = rng.normal(0.0, 0.06, size=(n_ao, n_ao))
    S0_sp = np.eye(n_spatial, dtype=np.complex128) + 0.03 * np.ones((n_spatial, n_spatial))
    S0 = la.block_diag(S0_sp, S0_sp) if spinful else S0_sp

    H_R = {(0, 0, 0): H0, (1, 0, 0): H1, (-1, 0, 0): H1.conj().T}
    S_R = {(0, 0, 0): S0}

    ext = "h5" if use_h5 else "npz"
    ref_dir = write_deeph_v1_csr(
        tmp_path / f"ref_{ext}_{spinful}_{overlap_spatial_only}",
        lattice=np.eye(3) * 4.0,
        site_positions=np.zeros((3, 1)),
        species_per_atom=["Cu"],
        elements_orbital_map={"Cu": [0, 1]},
        H_R=H_R,
        S_R=S_R,
        spinful=spinful,
        overlap_spatial_only=overlap_spatial_only,
        n_electrons=float(n_ao // 2 if spinful else n_ao),
        h_filename=f"hamiltonian.{ext}",
        s_filename=f"overlap.{ext}",
        use_npz=not use_h5,
    )
    # Predicted directory with small Hermitian perturbation + global gauge shift
    dH0 = np.diag(np.linspace(-0.004, 0.004, n_ao))
    H_pred_R = {
        (0, 0, 0): H0 + dH0 + 1.25 * S0,
        (1, 0, 0): H1,
        (-1, 0, 0): H1.conj().T,
    }
    pred_dir = write_deeph_v1_csr(
        tmp_path / f"pred_{ext}_{spinful}_{overlap_spatial_only}",
        lattice=np.eye(3) * 4.0,
        site_positions=np.zeros((3, 1)),
        species_per_atom=["Cu"],
        elements_orbital_map={"Cu": [0, 1]},
        H_R=H_pred_R,
        S_R=S_R,
        spinful=spinful,
        overlap_spatial_only=overlap_spatial_only,
        n_electrons=float(n_ao // 2 if spinful else n_ao),
        h_filename=f"hamiltonians_pred.{ext}" if use_h5 else f"hamiltonian.{ext}",
        s_filename=f"overlap.{ext}",
        use_npz=not use_h5,
    )

    loaded_ref = load_deeph_structure(ref_dir, hermitian_tol=1e-10)
    assert loaded_ref.source_format == "deeph_v1"
    assert loaded_ref.n_ao == n_ao
    assert loaded_ref.orbital_order == "wiki"
    assert loaded_ref.spinful_overlap_expanded is (spinful and overlap_spatial_only)
    assert np.allclose(loaded_ref.H_R[(0, 0, 0)].toarray(), H0, atol=1e-12)
    assert np.allclose(loaded_ref.S_R[(0, 0, 0)].toarray(), S0, atol=1e-12)

    cfg = EvaluationConfig(kmesh=(3, 3, 1), window_eV=0.25, tolerance_meV=10.0)
    meta = EvaluationMetadata(structure_id="Cu_synth", material="Cu", domain="P1_metal", action="direct", K=1)
    res = evaluate_pair(ref_dir, pred_dir, config=cfg, meta=meta)
    assert res.ok
    assert res.row["E_W_meV"] < 10.0
    assert res.row["H_MAE_aligned_meV"] < res.row["H_MAE_raw_meV"]
    assert "W_0.1eV" in res.details["robustness"]
    assert "W_0.25eV" in res.details["robustness"]
    assert "W_0.5eV" in res.details["robustness"]
    assert "dos_mae_states_per_eV" in res.details["dos"]

    # Verify exact §6.3 CSV header
    out_csv = tmp_path / f"results_{ext}_{spinful}_{overlap_spatial_only}.csv"
    write_results_csv([res.row], out_csv)
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    assert tuple(header) == RESULTS_CSV_COLUMNS


# ---------------------------------------------------------------------------
# 8. Real DeepH-v0 fixture tests (MoTe2 and MoTe2_soc)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_H5PY, reason="h5py not installed in current Python")
@pytest.mark.skipif(not MOTE2_DIR.is_dir(), reason="Local MoTe2 DeepH-v0 fixture not found")
def test_real_deeph_v0_mote2_fixture(tmp_path: Path) -> None:
    """Verify real DeepH-v0 fixture loading, Hermiticity, S(k) PD, gauge invariance, and CSV export."""
    ref = load_deeph_structure(MOTE2_DIR, h_file="hamiltonians_pred.h5", hermitian_tol=1e-3, symmetrize=False)
    assert ref.source_format == "deeph_v0"
    assert ref.spinful is False
    assert ref.counts == [14, 19, 19]
    assert ref.n_ao == 52
    assert ref.orbital_order == "openmx"
    assert ref.fermi_energy_eV is not None
    assert ref.fermi_energy_is_zero_sentinel is False
    assert ref.raw_h_hermitian_residual_eV < 1e-3
    assert ref.raw_s_hermitian_residual < 1e-3

    # Self-evaluation + gauge-shifted copy on 2D k-mesh (2, 2, 1)
    c_shift = 2.5
    H_shifted = {r: (ref.H_R[r] + c_shift * ref.S_R.get(r, sp.csc_matrix((ref.n_ao, ref.n_ao)))).tocsc() for r in ref.H_R}
    pred_shifted = DeepHStructure(
        **{
            **ref.__dict__,
            "H_R": H_shifted,
            "raw_h_hermiticity": check_hermiticity(H_shifted),
        }
    )
    cfg = EvaluationConfig(kmesh=(2, 2, 1), window_eV=0.25, smearing_eV=0.05, hermitian_tol=1e-3)
    res = evaluate_structures(
        ref,
        pred_shifted,
        config=cfg,
        meta=EvaluationMetadata(structure_id="MoTe2_fixture", material="MoTe2", domain="P0_pub"),
    )
    assert res.ok
    assert res.row["cond_S_max"] > 1.0 and np.isfinite(res.row["cond_S_max"])
    assert res.details["mu_pred_eV"] - res.details["mu_ref_eV"] == pytest.approx(c_shift, abs=1e-8)
    assert res.row["H_MAE_aligned_meV"] == pytest.approx(0.0, abs=1e-8)
    assert res.details["near_fermi"]["full_band_mae_meV"] == pytest.approx(0.0, abs=1e-8)

    out_csv = tmp_path / "mote2_results.csv"
    write_results_csv([res.row], out_csv)
    assert out_csv.is_file()


@pytest.mark.skipif(not HAS_H5PY, reason="h5py not installed in current Python")
@pytest.mark.skipif(not MOTE2_SOC_DIR.is_dir(), reason="Local MoTe2_soc DeepH-v0 fixture not found")
def test_real_deeph_v0_mote2_soc_spinful_overlap_expansion() -> None:
    """Verify real spinful DeepH-v0 fixture expands spatial-only overlaps.h5 via block_diag(S, S)."""
    s = load_deeph_structure(MOTE2_SOC_DIR, h_file="hamiltonians_pred.h5", hermitian_tol=1e-3)
    assert s.spinful is True
    assert s.spinful_overlap_expanded is True
    assert s.overlap_spin_layout == "spatial_expanded"
    assert s.counts == [38, 38, 38]
    assert s.n_ao == 114


def test_evaluator_cli_and_batch_streaming(tmp_path: Path) -> None:
    """Verify evaluator CLI single-pair & batch JSON execution and exact CSV output."""
    from deeph_metal.physics.evaluator import main as eval_main

    H_R, S_R = _make_periodic_nonorthogonal_metal(seed=21)
    ref_dir = write_deeph_v1_csr(
        tmp_path / "cli_ref",
        lattice=np.eye(3) * 4.0,
        site_positions=np.zeros((3, 1)),
        species_per_atom=["Al"],
        elements_orbital_map={"Al": [0, 1]},
        H_R=H_R,
        S_R=S_R,
        n_electrons=4.0,
        h_filename="hamiltonian.npz",
        s_filename="overlap.npz",
        use_npz=True,
    )
    H_pred_R = {r: (H_R[r] + (0.002 * np.eye(4) if r == (0, 0, 0) else 0.0)) for r in H_R}
    pred_dir = write_deeph_v1_csr(
        tmp_path / "cli_pred",
        lattice=np.eye(3) * 4.0,
        site_positions=np.zeros((3, 1)),
        species_per_atom=["Al"],
        elements_orbital_map={"Al": [0, 1]},
        H_R=H_pred_R,
        S_R=S_R,
        n_electrons=4.0,
        h_filename="hamiltonian.npz",
        s_filename="overlap.npz",
        use_npz=True,
    )
    out_csv = tmp_path / "cli_results.csv"
    out_json = tmp_path / "cli_details.json"
    rc = eval_main(
        [
            "--ref-dir",
            str(ref_dir),
            "--pred-dir",
            str(pred_dir),
            "--out-csv",
            str(out_csv),
            "--out-json",
            str(out_json),
            "--structure-id",
            "Al_cli",
            "--material",
            "Al",
            "--kmesh",
            "2",
            "2",
            "1",
        ]
    )
    assert rc == 0
    assert out_csv.is_file() and out_json.is_file()
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["structure_id"] == "Al_cli"
    assert rows[0]["failure_reason"] == ""
    assert float(rows[0]["E_W_meV"]) < 5.0
    assert float(rows[0]["E_W_meV"]) >= 0.0


# ---------------------------------------------------------------------------
# 9. Batch evaluation & §6.3 Plotting smoke test
# ---------------------------------------------------------------------------


def test_plotting_generates_six_figures_with_honest_missing_labels(tmp_path: Path) -> None:
    """Verify plotting.py writes all 6 figures and honestly marks missing data without fabricating."""
    pytest.importorskip("matplotlib")
    from deeph_metal.plotting import generate_all_figures

    rows = [
        {
            "structure_id": "Cu_01",
            "parent_id": "Cu_p1",
            "split": "dev",
            "material": "Cu",
            "domain": "P1",
            "model_hash": "m1",
            "seed": 0,
            "action": "loop",
            "K": 2,
            "prefix_len": 0,
            "n_orb": 18,
            "kmesh": "6x6x6",
            "smearing_eV": 0.05,
            "cond_S_max": 120.0,
            "H_MAE_raw_meV": 1.2,
            "H_MAE_aligned_meV": 0.8,
            "E_W_meV": 14.0,
            "E95_meV": 25.0,
            "rank_delta": 0.2,
            "projector_error": 0.03,
            "occupation_mismatch": 0.05,
            "D_M": 0.4,
            "D_PP": 0.25,
            "D_PQ": 0.15,
            "geometry_ms": 1.0,
            "model_ms": 12.0,
            "probe_ms": 2.0,
            "solver_ms": 5.0,
            "total_ms": 20.0,
            "peak_GiB": 0.5,
            "accept": False,
            "fallback": True,
            "dft_core_hours": 0.0,
            "failure_reason": "",
        },
        {
            "structure_id": "Cu_01",
            "parent_id": "Cu_p1",
            "split": "dev",
            "material": "Cu",
            "domain": "P1",
            "model_hash": "m1",
            "seed": 0,
            "action": "loop",
            "K": 8,
            "prefix_len": 0,
            "n_orb": 18,
            "kmesh": "6x6x6",
            "smearing_eV": 0.05,
            "cond_S_max": 120.0,
            "H_MAE_raw_meV": 0.9,
            "H_MAE_aligned_meV": 0.5,
            "E_W_meV": 6.5,
            "E95_meV": 12.0,
            "rank_delta": 0.0,
            "projector_error": 0.01,
            "occupation_mismatch": 0.0,
            "D_M": 0.2,
            "D_PP": 0.1,
            "D_PQ": 0.05,
            "geometry_ms": 1.0,
            "model_ms": 48.0,
            "probe_ms": 2.0,
            "solver_ms": 5.0,
            "total_ms": 56.0,
            "peak_GiB": 0.5,
            "accept": True,
            "fallback": False,
            "dft_core_hours": 0.0,
            "failure_reason": "",
        },
    ]
    csv_path = write_results_csv(rows, tmp_path / "results.csv")
    fig_dir = tmp_path / "figures"
    manifest = generate_all_figures(csv_path, fig_dir, tolerance_meV=10.0)

    assert len(manifest["figures"]) == 6
    assert manifest["figures"]["fig1_hmae_vs_ew"]["status"] == "rendered"
    assert manifest["figures"]["fig2_gaps_vs_error"]["status"] == "missing_data"
    assert manifest["figures"]["fig3_e2_vs_e8"]["status"] == "rendered"
    assert manifest["figures"]["fig3_e2_vs_e8"]["quadrants"]["fixable"] == 1
    assert manifest["figures"]["fig4_cost_vs_risk"]["status"] == "rendered"
    assert manifest["figures"]["fig5_divergence_signals"]["status"] == "rendered"
    assert manifest["figures"]["fig6_failure_cases"]["status"] == "missing_data"
    for info in manifest["figures"].values():
        p = Path(info["path"])
        assert p.is_file() and p.stat().st_size > 1000
    assert (fig_dir / "figures_manifest.json").is_file()
