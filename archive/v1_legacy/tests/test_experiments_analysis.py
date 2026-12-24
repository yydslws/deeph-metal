"""Unit tests for T06 sensitivity, T07/T09 upgrade replay & oracle DP, and T11/Route C routing."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.sparse as sp

from deeph_metal.experiments.t06_sensitivity import (
    extract_counterexamples,
    fit_mechanism_regression,
    run_equal_norm_perturbation_study,
    run_residual_scaling_experiment,
)
from deeph_metal.experiments.t07_replay import (
    PairedActionRecord,
    compute_fixed_mixture_envelope,
    compute_four_cell_table,
    compute_oracle_allocation_curve,
    eval_envelope_cost_at_risk,
    eval_envelope_risk_at_cost,
    evaluate_route_a_gate,
    pair_results_rows,
    solve_exact_knapsack_01,
)
from deeph_metal.experiments.t11_routing import (
    FeatureLeakageError,
    assert_no_feature_leakage,
    binomial_upper_bound,
    calibrate_selective_threshold,
    cross_fit_routing_models,
    evaluate_selective_policy,
    parent_grouped_kfold,
    parent_grouped_paired_bootstrap,
    run_feature_ablation,
)
from deeph_metal.physics.evaluator import EvaluationConfig
from deeph_metal.physics.io import DeepHStructure, check_hermiticity


def _make_struct(H0: np.ndarray, S0: np.ndarray, n_electrons: float) -> DeepHStructure:
    n = H0.shape[0]
    H_sp = {(0, 0, 0): sp.csc_matrix(H0, dtype=np.complex128)}
    S_sp = {(0, 0, 0): sp.csc_matrix(S0, dtype=np.complex128)}
    lat = np.eye(3) * 4.0
    rlat = 2.0 * np.pi * np.linalg.inv(lat).T
    return DeepHStructure(
        n_ao=n,
        counts=[n],
        ls_per_atom=[[0]],
        species_per_atom=["Cu"],
        lattice=lat,
        rlat=rlat,
        site_positions=np.zeros((3, 1)),
        H_R=H_sp,
        S_R=S_sp,
        n_electrons=n_electrons,
        raw_h_hermiticity=check_hermiticity(H_sp),
        raw_s_hermiticity=check_hermiticity(S_sp),
    )


# ---------------------------------------------------------------------------
# T06: Residual scaling, equal-norm perturbations, counterexamples, regression
# ---------------------------------------------------------------------------


def test_t06_residual_scaling_and_equal_norm_perturbations() -> None:
    """Verify residual scaling linearity and intra- vs cross-cluster perturbation separation."""
    # 4-band system: near-degenerate doublet (-1 meV, +1 meV) inside W=0.25 eV + outside bands (-1.5, +1.5 eV)
    H_ref = np.diag([-1.5, -0.001, 0.001, 1.5]).astype(np.complex128)
    S = np.eye(4, dtype=np.complex128)
    dH = np.zeros((4, 4), dtype=np.complex128)
    dH[1, 2] = dH[2, 1] = 0.002  # 2 meV intra-cluster coupling

    ref = _make_struct(H_ref, S, n_electrons=4.0)
    pred = _make_struct(H_ref + dH, S, n_electrons=4.0)
    cfg = EvaluationConfig(kmesh=(1, 1, 1), window_eV=0.25, smearing_eV=0.05)

    scaling = run_residual_scaling_experiment(ref, pred, alphas=(0.5, 1.0, 2.0), config=cfg)
    assert len(scaling) == 3
    assert all(r["ok"] for r in scaling)
    # E_W strictly increases with alpha
    assert scaling[0]["E_W_meV"] < scaling[1]["E_W_meV"] < scaling[2]["E_W_meV"]
    assert scaling[1]["E_W_meV"] == pytest.approx(np.sqrt(1.0**2 + 2.0**2) - 1.0, abs=1e-6)

    # Equal-norm perturbations (10 meV Frobenius norm)
    pert = run_equal_norm_perturbation_study(ref, norm_meV=10.0, config=cfg, seed=7)
    assert set(pert.keys()) == {"diagonal", "intra_cluster", "cross_cluster"}
    # Intra-cluster perturbation causes large energy splitting while full-cluster projector error is strictly 0!
    assert pert["intra_cluster"]["E_W_meV"] > 5.0
    assert pert["intra_cluster"]["projector_error"] == pytest.approx(0.0, abs=1e-14)
    # Cross-cluster perturbation causes non-zero projector rotation with much smaller 2nd-order energy shift
    assert pert["cross_cluster"]["projector_error"] > 1e-6
    assert pert["cross_cluster"]["E_W_meV"] < pert["intra_cluster"]["E_W_meV"]


def test_t06_counterexamples_and_mechanism_regression() -> None:
    """Verify counterexample extraction separates ill-conditioned S and regression recovers effects."""
    rows = [
        {"structure_id": "s1", "material": "Cu", "H_MAE_aligned_meV": 0.4, "E_W_meV": 18.0, "cond_S_max": 120.0},
        {"structure_id": "s2", "material": "Cu", "H_MAE_aligned_meV": 0.3, "E_W_meV": 25.0, "cond_S_max": 5e7},
        {"structure_id": "s3", "material": "Cu", "H_MAE_aligned_meV": 2.5, "E_W_meV": 3.0, "cond_S_max": 80.0},
        {"structure_id": "s4", "material": "Al", "H_MAE_aligned_meV": 0.6, "E_W_meV": 2.0, "cond_S_max": 50.0},
    ]
    ce = extract_counterexamples(rows, tolerance_meV=10.0, low_hmae_meV=1.0, cond_ill_threshold=1e6)
    assert ce["n_counterexamples"] == 2
    assert ce["n_well_conditioned_counterexamples"] == 1
    assert ce["n_ill_conditioned_counterexamples"] == 1
    assert ce["well_conditioned_counterexamples"][0]["structure_id"] == "s1"
    assert ce["ill_conditioned_counterexamples"][0]["structure_id"] == "s2"

    # Synthetic mechanism regression with known positive driver (delta_A_norm_eV, log10_cond_S) & negative (intra_gap)
    rng = np.random.default_rng(17)
    n = 80
    intra = rng.uniform(1.0, 50.0, size=n)
    inter = rng.uniform(50.0, 300.0, size=n)
    cond = 10.0 ** rng.uniform(1.0, 5.0, size=n)
    da = rng.uniform(0.001, 0.05, size=n)
    dos = rng.uniform(0.5, 5.0, size=n)
    nat = rng.integers(2, 20, size=n).astype(float)
    ew = -0.15 * intra + 4.0 * np.log10(cond) + 300.0 * da + rng.normal(0.0, 0.5, size=n)

    recs = [
        {
            "intra_gap_min_meV": float(intra[i]),
            "inter_gap_min_meV": float(inter[i]),
            "cond_S_max": float(cond[i]),
            "delta_A_norm_eV": float(da[i]),
            "dos_at_ef": float(dos[i]),
            "n_atoms": float(nat[i]),
            "E_W_meV": float(ew[i]),
        }
        for i in range(n)
    ]
    reg = fit_mechanism_regression(recs, target="E_W_meV")
    assert reg["status"] == "ok"
    assert reg["r2"] > 0.90
    assert reg["features"]["intra_gap_min_meV"]["std_beta"] < 0.0
    assert reg["features"]["log10_cond_S_max"]["std_beta"] > 0.0
    assert reg["features"]["delta_A_norm_eV"]["std_beta"] > 0.0
    assert reg["features"]["delta_A_norm_eV"]["p_value"] < 1e-6


# ---------------------------------------------------------------------------
# T07 / T09: Replay 4-cell table, exact DP oracle, fixed-mix hull, Route A gate
# ---------------------------------------------------------------------------


def test_t07_exact_knapsack_dp_matches_bruteforce() -> None:
    """Verify exact 0-1 knapsack DP matches brute-force enumeration on heterogeneous costs & values."""
    values = np.array([3.5, 7.2, 4.1, 6.0, 2.8, 9.5, 5.0, -2.0], dtype=np.float64)
    costs = np.array([2.0, 5.0, 3.0, 4.0, 1.0, 7.0, 3.0, 1.0], dtype=np.float64)
    budget = 10.0

    dp_val, dp_cost, dp_idx = solve_exact_knapsack_01(values, costs, budget)
    assert dp_cost <= budget + 1e-12

    # Exhaustive brute force over all 2^8 subsets
    best_val = 0.0
    for mask in itertools.product((0, 1), repeat=len(values)):
        c_sum = sum(costs[i] for i, m in enumerate(mask) if m)
        v_sum = sum(values[i] for i, m in enumerate(mask) if m)
        if c_sum <= budget + 1e-12 and v_sum > best_val:
            best_val = v_sum

    assert dp_val == pytest.approx(best_val, abs=1e-12)
    assert 7 not in dp_idx  # negative-value item is never upgraded!


def test_t07_replay_four_cell_fixed_envelope_and_route_a_gate() -> None:
    """Verify 4-cell counts, non-waived base cost, fixed-mix hull, and Route A pass/fail gate."""
    # 20 structures: 6 fixable (E_a=15, E_b=4), 2 unfixable (20->18), 1 harmed (6->14), 11 already_ok (4->3)
    # Cheap cost_a = 10 ms, expensive cost_b = 40 ms
    records: list[PairedActionRecord] = []
    for i in range(6):
        records.append(PairedActionRecord(f"fix_{i}", f"p_{i}", 15.0, 4.0, 10.0, 40.0))
    for i in range(2):
        records.append(PairedActionRecord(f"unfix_{i}", f"pu_{i}", 20.0, 18.0, 10.0, 40.0))
    records.append(PairedActionRecord("harm_0", "ph_0", 6.0, 14.0, 10.0, 40.0))
    for i in range(11):
        records.append(PairedActionRecord(f"ok_{i}", f"po_{i}", 4.0, 3.0, 10.0, 40.0))

    tbl = compute_four_cell_table(records, tolerance_meV=10.0)
    assert tbl["counts"] == {"fixable": 6, "unfixable": 2, "harmed": 1, "already_ok": 11}
    assert tbl["r_a"] == pytest.approx(8 / 20)
    assert tbl["r_b"] == pytest.approx(3 / 20)
    assert tbl["net_prob_gain"] == pytest.approx((6 - 1) / 20)

    # Fixed mixture envelope with a dominated middle point (cost=25, risk=0.35 lies above line (10, 0.4)-(40, 0.15))
    env = compute_fixed_mixture_envelope([(10.0, 0.40), (25.0, 0.35), (40.0, 0.15)])
    assert env == [(10.0, 0.40), (40.0, 0.15)]
    assert eval_envelope_risk_at_cost(env, 25.0) == pytest.approx(0.275)
    assert eval_envelope_cost_at_risk(env, 0.275) == pytest.approx(25.0)

    # Sequential oracle (must pay 10 ms base + 40 ms upgrade for the 6 fixable = 10 + 0.3*40 = 22 ms -> risk 2/20 = 0.10!)
    # Base cost is NEVER waived: minimum oracle cost is 10.0 ms!
    oracle = compute_oracle_allocation_curve(records, tolerance_meV=10.0, cost_mode="sequential")
    assert oracle["base_cost_per_structure"] == pytest.approx(10.0)
    assert min(pt["actual_cost_per_structure"] for pt in oracle["points"]) >= 10.0 - 1e-12
    # At max useful budget, oracle achieves risk=0.10 (lower than always-b risk=0.15 because it skips harmed!)
    assert min(pt["risk"] for pt in oracle["points"]) == pytest.approx(0.10)

    gate_pass = evaluate_route_a_gate(records, tolerance_meV=10.0, cost_mode="sequential")
    assert gate_pass["passed"] is True
    assert gate_pass["best_rel_risk_reduction"] >= 0.20
    assert gate_pass["best_abs_risk_drop"] >= 0.02

    # Negative case: zero fixable items -> Route A gate MUST fail!
    no_fix = [PairedActionRecord(f"s_{i}", f"p_{i}", 15.0 if i < 4 else 4.0, 14.0 if i < 4 else 4.5, 10.0, 40.0) for i in range(10)]
    gate_fail = evaluate_route_a_gate(no_fix, tolerance_meV=10.0, cost_mode="sequential")
    assert gate_fail["passed"] is False


def test_t07_pair_results_rows_helper() -> None:
    """Verify results.csv row pairing helper skips failed rows and matches (structure_id, seed)."""
    rows = [
        {"structure_id": "a", "parent_id": "p1", "seed": 0, "action": "loop", "K": 2, "E_W_meV": 14.0, "total_ms": 10.0, "failure_reason": ""},
        {"structure_id": "a", "parent_id": "p1", "seed": 0, "action": "loop", "K": 8, "E_W_meV": 5.0, "total_ms": 40.0, "failure_reason": ""},
        {"structure_id": "b", "parent_id": "p2", "seed": 0, "action": "loop", "K": 2, "E_W_meV": 14.0, "total_ms": 10.0, "failure_reason": "non_pd_S"},
        {"structure_id": "b", "parent_id": "p2", "seed": 0, "action": "loop", "K": 8, "E_W_meV": 5.0, "total_ms": 40.0, "failure_reason": ""},
    ]
    paired = pair_results_rows(rows, action_a=("loop", 2), action_b=("loop", 8))
    assert len(paired) == 1
    assert paired[0].structure_id == "a"


# ---------------------------------------------------------------------------
# T11 / Route C: Zero leakage, grouped K-fold, ablation, binomial UB, bootstrap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_col",
    ["E_W_meV", "mu_ref_eV", "true_window", "E_b", "action_b_ms", "H_MAE_aligned_meV", "projector_error", "oracle_gain"],
)
def test_t11_feature_leakage_guard_rejects_forbidden_columns(bad_col: str) -> None:
    """Ground-truth, true window/mu, and action-b columns MUST raise FeatureLeakageError."""
    with pytest.raises(FeatureLeakageError):
        assert_no_feature_leakage(["n_orb", "D_M", bad_col])


def test_t11_parent_grouped_kfold_and_crossfit_ablation() -> None:
    """Verify zero parent overlap in grouped K-fold and sequential feature ablation."""
    rng = np.random.default_rng(77)
    n_parents = 15
    frames_per_parent = 4
    n = n_parents * frames_per_parent
    parent_ids = [f"parent_{p}" for p in range(n_parents) for _ in range(frames_per_parent)]

    folds = parent_grouped_kfold(parent_ids, n_splits=5, seed=0)
    assert len(folds) == 5
    seen_val = set()
    for tr, va in folds:
        tr_parents = {parent_ids[i] for i in tr}
        va_parents = {parent_ids[i] for i in va}
        assert tr_parents.isdisjoint(va_parents)
        seen_val.update(va.tolist())
    assert len(seen_val) == n

    # Construct synthetic dataset where D_M + D_PP strongly predict fixable errors
    n_orb = rng.integers(10, 40, size=n).astype(float)
    d_m = rng.normal(0.0, 1.0, size=n)
    cond_s = 10.0 ** rng.uniform(1.0, 3.0, size=n)
    d_pp = rng.normal(0.0, 1.0, size=n)
    d_pq = rng.normal(0.0, 1.0, size=n)

    # Strong signal in D_M and D_PP
    score = 1.6 * d_m + 1.8 * d_pp + rng.normal(0.0, 0.3, size=n)
    E_a = np.where(score > 0.5, 16.0 + score, 4.0 + 0.2 * np.abs(score))
    E_b = np.where(score > 0.5, 5.0, 3.8)  # all high-score cases are fixable, zero harmed

    records = [
        {
            "parent_id": parent_ids[i],
            "n_orb": float(n_orb[i]),
            "D_M": float(d_m[i]),
            "cond_S_max": float(cond_s[i]),
            "D_PP": float(d_pp[i]),
            "D_PQ": float(d_pq[i]),
            "E_a": float(E_a[i]),
            "E_b": float(E_b[i]),
        }
        for i in range(n)
    ]

    ablation = run_feature_ablation(records, tolerance_meV=10.0, n_splits=5, seed=0)
    by_stage = {s["stage"]: s for s in ablation}
    assert by_stage["geometry"]["status"] == "ok"
    assert by_stage["projected_divergence"]["status"] == "ok"
    # Adding D_M and D_PP/D_PQ dramatically increases AUROC over geometry alone
    auroc_geom = by_stage["geometry"]["metrics_by_model"]["logistic"]["auroc_r_a"]
    auroc_full = by_stage["projected_divergence"]["metrics_by_model"]["logistic"]["auroc_r_a"]
    assert auroc_full > 0.90
    assert auroc_full > auroc_geom + 0.20

    # Also verify direct cross_fit_routing_models rejects leakage
    X_full = np.column_stack([n_orb, d_m, d_pp])
    with pytest.raises(FeatureLeakageError):
        cross_fit_routing_models(X_full, ["n_orb", "D_M", "E_b"], parent_ids, E_a, E_b)


def test_t11_binomial_upper_bound_and_independent_calibration() -> None:
    """§6.2.4 exact check: n=59, k=0 -> 1 - 0.05^(1/59) < 0.05; n=58, k=0 -> > 0.05."""
    ub_59 = binomial_upper_bound(0, 59, alpha=0.05)
    ub_58 = binomial_upper_bound(0, 58, alpha=0.05)
    assert ub_59 == pytest.approx(1.0 - 0.05 ** (1.0 / 59.0), abs=1e-12)
    assert ub_59 < 0.05
    assert ub_58 > 0.05
    assert np.isnan(binomial_upper_bound(0, 0, alpha=0.05))

    # Independent calibration split -> frozen threshold applied to held-out eval split
    rng = np.random.default_rng(101)
    cal_scores = np.concatenate([rng.uniform(0.0, 0.3, size=80), rng.uniform(0.7, 1.0, size=20)])
    cal_bad = np.concatenate([np.zeros(80, dtype=bool), np.ones(20, dtype=bool)])
    cal = calibrate_selective_threshold(cal_scores, cal_bad, target_risk=0.05, alpha=0.05, use_upper_bound=True)
    assert cal["calibration_metrics"]["n_accepted"] >= 59
    assert cal["calibration_metrics"]["binomial_upper_bound"] <= 0.05

    test_scores = np.concatenate([rng.uniform(0.0, 0.28, size=60), rng.uniform(0.75, 1.0, size=15)])
    test_bad = np.concatenate([np.zeros(60, dtype=bool), np.ones(15, dtype=bool)])
    test_pids = [f"g_{i // 2}" for i in range(75)]
    ev = evaluate_selective_policy(
        test_scores, test_bad, cal["calibrated_threshold"], parent_ids=test_pids, alpha=0.05
    )
    assert ev["selective_risk"] == pytest.approx(0.0)
    assert ev["binomial_upper_bound"] < 0.05
    assert ev["n_accepted_groups"] == 30


def test_t11_parent_grouped_paired_bootstrap_ci() -> None:
    """Verify 2000-resample parent-grouped paired bootstrap CI (§6.2.5) and exploratory flag."""
    rng = np.random.default_rng(2026)
    n_groups = 25
    per_group = 4
    pids = [f"p_{g}" for g in range(n_groups) for _ in range(per_group)]
    group_effect = rng.normal(3.0, 1.0, size=n_groups)
    base = np.array([10.0 + group_effect[g] + rng.normal(0.0, 0.2) for g in range(n_groups) for _ in range(per_group)])
    cand = np.array([10.0 + rng.normal(0.0, 0.2) for _ in range(n_groups * per_group)])

    boot1 = parent_grouped_paired_bootstrap(base, cand, pids, n_resamples=2000, alpha=0.05, seed=42)
    boot2 = parent_grouped_paired_bootstrap(base, cand, pids, n_resamples=2000, alpha=0.05, seed=42)
    assert boot1["exploratory_only"] is False
    assert boot1["n_groups"] == 25
    assert boot1["ci_low"] > 0.0
    assert boot1["ci_low"] < boot1["point_estimate"] < boot1["ci_high"]
    assert boot1["ci_low"] == pytest.approx(boot2["ci_low"], abs=1e-15)

    # Small independent group count -> marked exploratory_only=True
    boot_small = parent_grouped_paired_bootstrap(base[:16], cand[:16], pids[:16], n_resamples=500, seed=0)
    assert boot_small["n_groups"] == 4
    assert boot_small["exploratory_only"] is True
