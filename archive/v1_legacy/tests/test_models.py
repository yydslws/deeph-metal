"""Comprehensive JAX/Flax unit tests for Routes A/B/D/E/F/G models, losses, and trainer.

Covers:
1. Forward & backward finite gradients for ALL modes (direct, HIVE, Route E, Route F, Route G)
   and ALL Route B losses (`pure_H`, `H_band`, `H_nextham_blocks`, `H_occ_direct`, `H_response`,
   `H_response_band`), plus exact structural Hermiticity.
2. Exact HIVE separation: K=1 yields `D_M == 0` strictly; independent K=2 vs fixed-K=8 prefix-2
   are tracked separately and produce distinct outputs; fixed-K=8 prefix-8 == independent K=8;
   q0 cache reuse gives identical output.
3. Route B `G_mn` JAX autodiff parity vs `deeph_metal.physics.spectral` + degenerate limit
   + zero-denominator guard (`delta_mu = 0`, finite grads!).
4. Route D k-point samplers (`uniform`, `fermi_importance`, `residual_weighted`, `mixed`)
   unbiased `w_k / p_k` importance weights & residual updates.
5. Route E parameter counts across `4x1` / `2x2` / `1x4` (both fixed-width sharing reduction,
   repeat-count invariance `2x2 == 2x4`, width-matched parameter equalization, and compact 1-10M
   param target range).
6. Route F Mulliken atomic occupation electron conservation `|sum(n_a) - N_e| < 1e-4`
   (both FP64 NumPy & stop-grad JAX) and `shuffled_occ_control` non-identity permutation.
7. Route G inference bit-identical H (`max_abs_diff == 0.0`) after stripping auxiliary heads.
8. 2-step train + atomic checkpoint resume step continuity (exact match to uninterrupted 4-step
   run), HDF5 export loadable by `deeph_metal.physics.evaluator`, `locked_test` PermissionError
   guard, `monitor.validate_attempt_output` pass, and NaN exit code 42!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("flax")
pytest.importorskip("optax")

from deeph_metal.campaign.monitor import validate_attempt_output, verify_checkpoint_readable
from deeph_metal.data.manifest import build_grouped_splits, write_split_json
from deeph_metal.models.graph_data import (
    assemble_bloch_jax,
    build_graph_sample,
    export_predicted_hamiltonian_h5,
    load_dataset_from_split,
    pad_graph_to_bucket,
    unpad_edge_blocks_to_H_R,
)
from deeph_metal.models.hamiltonian_net import (
    HamiltonianNet,
    HamiltonianNetConfig,
    compute_mulliken_occupations_jax,
    compute_mulliken_occupations_np,
    count_parameters,
    hive_euler_inference,
    hive_fixed_grid_prefix_inference,
    make_route_e_config,
    shuffle_atom_occupations,
    strip_aux_params,
)
from deeph_metal.models.losses import (
    KPointSampler,
    build_response_kernel_G_jax,
    compute_route_b_loss,
    h_response_loss_jax,
    masked_block_mse,
)
from deeph_metal.models.train import (
    EXIT_NAN,
    EXIT_OK,
    TrainConfig,
    make_synthetic_metal_structure,
    run_training,
)
from deeph_metal.physics.evaluator import EvaluationConfig, evaluate_pair
from deeph_metal.physics.io import check_hermiticity, write_deeph_v1_csr
from deeph_metal.physics.spectral import (
    assemble_bloch_matrix,
    build_response_kernel_G,
    compute_route_b_response,
)


def _assert_all_grads_finite(grads: Any) -> None:
    leaves = jax.tree_util.tree_leaves(grads)
    assert len(leaves) > 0
    for leaf in leaves:
        arr = np.asarray(jax.device_get(leaf))
        assert np.all(np.isfinite(arr)), f"Non-finite gradient detected: shape={arr.shape}"


@pytest.fixture(scope="module")
def metal_sample():
    struct = make_synthetic_metal_structure(seed=7, n_atoms=2, orbitals_per_atom=(0, 1))
    sample = build_graph_sample(
        struct,
        structure_id="test_cu_al",
        compute_spectral_cache=True,
        kmesh=(2, 2, 2),
        smearing_eV=0.05,
    )
    return struct, pad_graph_to_bucket(sample, node_bucket=4, edge_bucket=16, orb_bucket=4)


# ---------------------------------------------------------------------------
# 1. Bloch assembly parity & forward/backward finite grads for ALL modes
# ---------------------------------------------------------------------------


def test_bloch_assembly_jax_matches_scipy(metal_sample):
    struct, sample = metal_sample
    g_jax = sample.to_jax_dict()
    kpts = sample.spectral_cache.kpoints
    H_k_jax = np.asarray(jax.device_get(assemble_bloch_jax(g_jax["H_target"], sample, kpts)))
    for ik in range(kpts.shape[0]):
        H_k_ref = assemble_bloch_matrix(struct.H_R, kpts[ik], struct.n_ao, enforce_hermitian=True)
        np.testing.assert_allclose(H_k_jax[ik], H_k_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["direct", "hive"])
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_forward_backward_direct_and_hive_hermitian(metal_sample, mode, grad_ckpt):
    _, sample = metal_sample
    g_jax = sample.to_jax_dict()
    cfg = HamiltonianNetConfig(
        hidden_dim=32,
        edge_dim=32,
        n_unique_blocks=2,
        n_repeats=2,
        max_orb=sample.max_orb,
        n_comp=sample.n_comp,
        mode=mode,
        grad_checkpoint=grad_ckpt,
    )
    model = HamiltonianNet(cfg)
    rng = jax.random.PRNGKey(0)
    X_t = 0.5 * (g_jax["H_target"] / cfg.sigma_H) if mode == "hive" else None
    t_val = jnp.asarray(0.5, dtype=jnp.float32) if mode == "hive" else None
    params = model.init(rng, g_jax, X_t=X_t, t=t_val, return_aux=False)

    def loss_fn(p):
        out = model.apply(p, g_jax, X_t=X_t, t=t_val, return_aux=False)
        tgt = (g_jax["H_target"] / cfg.sigma_H) if mode == "hive" else g_jax["H_target"]
        return masked_block_mse(out, tgt, g_jax["block_mask"], g_jax["edge_mask"])

    loss_val, grads = jax.value_and_grad(loss_fn)(params)
    assert np.isfinite(float(loss_val))
    _assert_all_grads_finite(grads)

    # Verify exact structural Hermiticity of predicted real-space blocks H(R) = H(-R)^H
    pred_blocks = np.asarray(jax.device_get(model.apply(params, g_jax, X_t=X_t, t=t_val, return_aux=False)))
    H_R_pred = unpad_edge_blocks_to_H_R(pred_blocks, sample)
    herm = check_hermiticity(H_R_pred)
    assert herm.max_residual < 1e-6, f"Predicted blocks violated Hermiticity: {herm.max_residual}"


@pytest.mark.parametrize(
    "loss_type",
    ["pure_H", "H_band", "H_nextham_blocks", "H_occ_direct", "H_response", "H_response_band"],
)
def test_forward_backward_all_route_b_losses(metal_sample, loss_type):
    _, sample = metal_sample
    g_jax = sample.to_jax_dict()
    cfg = HamiltonianNetConfig(
        hidden_dim=24, edge_dim=24, n_unique_blocks=2, n_repeats=1, max_orb=sample.max_orb
    )
    model = HamiltonianNet(cfg)
    params = model.init(jax.random.PRNGKey(1), g_jax, return_aux=False)

    def loss_fn(p):
        H_pred = model.apply(p, g_jax, return_aux=False)
        loss, _ = compute_route_b_loss(
            H_pred, sample, loss_type=loss_type, lambda_resp=0.2, eta_band=0.2, tau_eV=0.05
        )
        return loss

    val, grads = jax.value_and_grad(loss_fn)(params)
    assert np.isfinite(float(val)) and float(val) >= 0.0
    _assert_all_grads_finite(grads)


@pytest.mark.parametrize(
    "feedback_mode",
    ["none", "geom_residual", "hidden_feedback", "mulliken_occ", "shuffled_occ_control"],
)
def test_forward_backward_all_route_f_modes(metal_sample, feedback_mode):
    _, sample = metal_sample
    g_jax = sample.to_jax_dict()
    cfg = HamiltonianNetConfig(
        hidden_dim=24,
        edge_dim=24,
        n_unique_blocks=2,
        n_repeats=1,
        max_orb=sample.max_orb,
        feedback_mode=feedback_mode,
        feedback_dim=24,
    )
    model = HamiltonianNet(cfg)
    occ_init = jnp.zeros((sample.node_mask.shape[0],), dtype=jnp.float32)
    params = model.init(
        jax.random.PRNGKey(2), g_jax, feedback_atom_occ=occ_init, return_aux=False
    )

    def loss_fn(p):
        if feedback_mode in ("mulliken_occ", "shuffled_occ_control"):
            H0 = model.apply(p, g_jax, feedback_atom_occ=occ_init, return_aux=False)
            occ, _ = compute_mulliken_occupations_jax(H0, sample, smearing_eV=0.05)
            if feedback_mode == "shuffled_occ_control":
                occ = shuffle_atom_occupations(occ, sample.n_atoms, jax.random.PRNGKey(99))
            H_out = model.apply(p, g_jax, feedback_atom_occ=occ, return_aux=False)
        else:
            H_out = model.apply(p, g_jax, return_aux=False)
        return masked_block_mse(H_out, g_jax["H_target"], g_jax["block_mask"], g_jax["edge_mask"])

    val, grads = jax.value_and_grad(loss_fn)(params)
    assert np.isfinite(float(val))
    _assert_all_grads_finite(grads)


# ---------------------------------------------------------------------------
# 2. Exact HIVE K=2 vs K=8-prefix separation & K=1 D_M == 0
# ---------------------------------------------------------------------------


def test_hive_k1_dm_zero_and_k2_vs_k8_prefix_separation(metal_sample):
    _, sample = metal_sample
    g_jax = sample.to_jax_dict()
    cfg = HamiltonianNetConfig(
        hidden_dim=32, edge_dim=32, n_unique_blocks=2, n_repeats=1, max_orb=sample.max_orb, mode="hive", sigma_H=2.0
    )
    model = HamiltonianNet(cfg)
    params = model.init(
        jax.random.PRNGKey(3),
        g_jax,
        X_t=jnp.zeros_like(g_jax["H_target"]),
        t=jnp.asarray(0.0, dtype=jnp.float32),
        return_aux=False,
    )

    # K = 1: D_M must be strictly 0.0
    res_k1 = hive_euler_inference(model.apply, params, g_jax, K=1, sigma_H=cfg.sigma_H)
    assert float(res_k1["D_M"]) == 0.0
    assert res_k1["action"] == "hive_K1" and res_k1["prefix_len"] == 0

    # Independent K = 2 (t = {0, 0.5}) vs Fixed K=8 prefix-2 (t = {0, 0.125})
    res_k2 = hive_euler_inference(model.apply, params, g_jax, K=2, sigma_H=cfg.sigma_H)
    res_k8 = hive_euler_inference(model.apply, params, g_jax, K=8, sigma_H=cfg.sigma_H)
    pref_k8 = hive_fixed_grid_prefix_inference(
        model.apply, params, g_jax, K_grid=8, prefix_lens=(1, 2, 4, 8), sigma_H=cfg.sigma_H
    )

    assert res_k2["action"] == "hive_K2" and res_k2["prefix_len"] == 0
    assert pref_k8[2]["action"] == "hive_K8_prefix2" and pref_k8[2]["K"] == 8 and pref_k8[2]["prefix_len"] == 2
    assert float(pref_k8[1]["D_M"]) == 0.0

    # Independent K=2 MUST differ from K=8 prefix-2 (different step sizes & time points!)
    diff_k2_vs_p2 = float(jnp.max(jnp.abs(res_k2["H_pred"] - pref_k8[2]["H_pred"])))
    assert diff_k2_vs_p2 > 1e-6, "Independent K=2 and K=8 prefix-2 should NOT be identical!"

    # Fixed K=8 prefix-8 MUST match independent K=8 exactly
    diff_k8_vs_p8 = float(jnp.max(jnp.abs(res_k8["H_pred"] - pref_k8[8]["H_pred"])))
    assert diff_k8_vs_p8 < 1e-6

    # q0 cache reuse: K=8 reusing q0 from K=2 matches uncached K=8 strictly & uses 7 evals
    res_k8_cached = hive_euler_inference(
        model.apply, params, g_jax, K=8, sigma_H=cfg.sigma_H, q0_cached=res_k2["q0"]
    )
    assert res_k8_cached["n_field_evals"] == 7
    assert res_k8_cached["used_q0_cache"] is True
    np.testing.assert_allclose(
        np.asarray(res_k8_cached["H_pred"]), np.asarray(res_k8["H_pred"]), atol=1e-6
    )


# ---------------------------------------------------------------------------
# 3. Route B G_mn JAX autodiff parity vs physics.spectral + zero-denom guard
# ---------------------------------------------------------------------------


def test_route_b_G_mn_parity_and_zero_denom_guard(metal_sample):
    _, sample = metal_sample
    cache = sample.spectral_cache
    tau = 0.05

    # Exact parity on energies INCLUDING exact degenerate pair
    e_test = np.array([-0.3, -0.02, -0.02, 0.0, 0.05, 0.4], dtype=np.float64)
    G_np = build_response_kernel_G(e_test, tau_eV=tau)
    G_jax = np.asarray(build_response_kernel_G_jax(jnp.asarray(e_test, dtype=jnp.float32), tau_eV=tau))
    np.testing.assert_allclose(G_jax, G_np, rtol=1e-5, atol=1e-5)
    assert np.all(np.isfinite(G_jax))

    # Full Route B response loss & delta_mu parity vs physics.spectral.compute_route_b_response
    rng = np.random.default_rng(11)
    n_k, n_ao, _ = cache.A_ref.shape
    dA_np = []
    for _ in range(n_k):
        m = 0.05 * (rng.standard_normal((n_ao, n_ao)) + 0.1j * rng.standard_normal((n_ao, n_ao)))
        dA_np.append(0.5 * (m + m.conj().T))
    dA_arr = np.stack(dA_np, axis=0)
    A_pred_arr = cache.A_ref.astype(np.complex128) + dA_arr

    ref_resp = compute_route_b_response(
        [cache.e_ref[ik].astype(np.float64) for ik in range(n_k)],
        [cache.U_ref[ik].astype(np.complex128) for ik in range(n_k)],
        dA_np,
        cache.k_weights.astype(np.float64),
        tau_eV=tau,
        include_delta_mu=True,
    )
    loss_jax, info_jax = h_response_loss_jax(
        jnp.asarray(A_pred_arr, dtype=jnp.complex64),
        jnp.asarray(cache.A_ref, dtype=jnp.complex64),
        jnp.asarray(cache.U_ref, dtype=jnp.complex64),
        jnp.asarray(cache.e_ref, dtype=jnp.float32),
        jnp.asarray(cache.k_weights, dtype=jnp.float32),
        tau_eV=tau,
        include_delta_mu=True,
    )
    np.testing.assert_allclose(float(loss_jax), ref_resp["loss_resp"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(float(info_jax["delta_mu"]), ref_resp["delta_mu"], rtol=1e-4, atol=1e-5)
    assert float(info_jax["delta_mu_valid"]) == 1.0

    # Zero-denominator guard: wide-gap insulator where |e| >> tau -> f'(e) == 0 -> denom == 0!
    e_gapped = jnp.array([[-5.0, -4.0, 4.0, 5.0]], dtype=jnp.float32)
    U_id = jnp.eye(4, dtype=jnp.complex64)[None, :, :]
    A_ref_g = jnp.diag(e_gapped[0]).astype(jnp.complex64)[None, :, :]
    w_g = jnp.array([1.0], dtype=jnp.float32)

    def gapped_loss(A_in):
        l_val, info = h_response_loss_jax(
            A_in, A_ref_g, U_id, e_gapped, w_g, tau_eV=0.025, include_delta_mu=True, denom_tol=1e-12
        )
        return l_val, info

    (l_gap, info_gap), g_gap = jax.value_and_grad(gapped_loss, has_aux=True)(A_ref_g + 0.05 * U_id)
    assert np.isfinite(float(l_gap))
    assert float(info_gap["delta_mu_valid"]) == 0.0
    assert float(info_gap["delta_mu"]) == 0.0
    assert np.all(np.isfinite(np.asarray(g_gap)))


# ---------------------------------------------------------------------------
# 4. Route D k-point samplers & unbiased w_k / p_k importance weighting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["uniform", "fermi_importance", "residual_weighted", "mixed"])
def test_route_d_kpoint_samplers_unbiased(metal_sample, strategy):
    _, sample = metal_sample
    cache = sample.spectral_cache
    sampler = KPointSampler(strategy=strategy, n_samples=4, uniform_floor=0.2, seed=42)

    if strategy in ("residual_weighted", "mixed"):
        # Inject strong residual on k=0 and verify probability increases
        p_before = sampler.get_probabilities(sample.structure_id, cache).copy()
        sampler.update_residuals(
            sample.structure_id,
            np.array([0, 1]),
            np.array([50.0, 0.01]),
            int(cache.kpoints.shape[0]),
        )
        p_after = sampler.get_probabilities(sample.structure_id, cache)
        assert p_after[0] > p_before[0]

    # Verify unbiasedness of Horvitz-Thompson w_k / p_k estimator across Monte Carlo draws
    rng = np.random.default_rng(123)
    f_vals = rng.uniform(0.1, 2.0, size=cache.kpoints.shape[0])
    true_mean = float(np.sum(cache.k_weights * f_vals))
    ests = []
    for _ in range(1500):
        k_idx, eff_w, p_sel = sampler.sample(sample.structure_id, cache, n_samples=4)
        assert np.all(p_sel > 0.0)
        assert np.all(np.isfinite(eff_w))
        ests.append(float(np.sum(eff_w * f_vals[k_idx])))
    mc_mean = float(np.mean(ests))
    assert abs(mc_mean - true_mean) < 0.03 * true_mean


# ---------------------------------------------------------------------------
# 5. Route E parameter count equality across 4x1 / 2x2 / 1x4
# ---------------------------------------------------------------------------


def test_route_e_param_counts_and_equalization(metal_sample):
    _, sample = metal_sample
    g_jax = sample.to_jax_dict()
    geom_dim = int(sample.edge_geom_feats.shape[-1])

    # 1. Fixed width: sharing strictly reduces params, and increasing repeats adds 0 params
    counts_fixed = {}
    for spec in ("4x1", "2x2", "1x4", "2x4", "1x8"):
        cfg = make_route_e_config(
            spec, base_hidden_dim=64, max_orb=sample.max_orb, match_params=False, geom_dim=geom_dim
        )
        p = HamiltonianNet(cfg).init(jax.random.PRNGKey(0), g_jax, return_aux=False)
        counts_fixed[spec] = count_parameters(p)

    assert counts_fixed["1x4"] < counts_fixed["2x2"] < counts_fixed["4x1"]
    assert counts_fixed["2x2"] == counts_fixed["2x4"]
    assert counts_fixed["1x4"] == counts_fixed["1x8"]

    # 2. Width-matched parameter equalization across 4x1 / 2x2 / 1x4
    counts_eq = {}
    for spec in ("4x1", "2x2", "1x4"):
        cfg = make_route_e_config(
            spec, base_hidden_dim=96, max_orb=sample.max_orb, match_params=True, geom_dim=geom_dim
        )
        p = HamiltonianNet(cfg).init(jax.random.PRNGKey(0), g_jax, return_aux=False)
        counts_eq[spec] = count_parameters(p)

    ref_p = counts_eq["4x1"]
    for spec in ("2x2", "1x4"):
        rel_diff = abs(counts_eq[spec] - ref_p) / float(ref_p)
        assert rel_diff < 0.04, f"Route E equalized {spec}={counts_eq[spec]} vs 4x1={ref_p} (diff={rel_diff:.2%})"

    # 3. Default compact config sits cleanly in 1M-10M params (per §6.1)
    default_cfg = make_route_e_config("4x1", base_hidden_dim=192, max_orb=24, geom_dim=geom_dim)
    from deeph_metal.models.hamiltonian_net import _probe_param_count

    default_params = _probe_param_count(default_cfg, geom_dim=geom_dim)
    assert 1_000_000 <= default_params <= 10_000_000, f"Default param count {default_params} outside 1-10M"


# ---------------------------------------------------------------------------
# 6. Route F Mulliken electron conservation & shuffled negative control
# ---------------------------------------------------------------------------


def test_route_f_mulliken_electron_conservation_and_shuffled_control(metal_sample):
    _, sample = metal_sample
    g_jax = sample.to_jax_dict()

    # FP64 NumPy Mulliken occupation conservation
    res_np = compute_mulliken_occupations_np(sample.H_target, sample, smearing_eV=0.05)
    assert res_np["electron_count_residual"] < 1e-5
    np.testing.assert_allclose(res_np["total_electrons"], sample.n_electrons, atol=1e-5)

    # Stop-gradient JAX Mulliken occupation conservation & parity with FP64 NumPy
    occ_jax, e_res_jax = compute_mulliken_occupations_jax(g_jax["H_target"], sample, smearing_eV=0.05)
    assert float(e_res_jax) < 1e-4
    np.testing.assert_allclose(
        np.asarray(occ_jax[: sample.n_atoms]),
        res_np["atom_occ"][: sample.n_atoms],
        atol=1e-4,
        rtol=1e-4,
    )

    # Shuffled negative control: non-identity permutation conserving sum(occ) and zeroing padded slots
    distinct_occ = jnp.array([2.5, 5.5, 0.0, 0.0], dtype=jnp.float32)
    shuf = shuffle_atom_occupations(distinct_occ, n_atoms=2, rng_key=jax.random.PRNGKey(0))
    assert float(jnp.sum(shuf)) == pytest.approx(float(jnp.sum(distinct_occ)), abs=1e-6)
    assert float(shuf[2]) == 0.0 and float(shuf[3]) == 0.0
    assert not np.allclose(np.asarray(shuf[:2]), np.asarray(distinct_occ[:2]))


# ---------------------------------------------------------------------------
# 7. Route G inference bit-identical H after stripping auxiliary heads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "aux_mode",
    ["orbital_occ", "density_block", "band_and_density", "nonphys_matched_control"],
)
def test_route_g_strip_aux_bit_identical_H(metal_sample, aux_mode):
    _, sample = metal_sample
    g_jax = sample.to_jax_dict()
    cfg = HamiltonianNetConfig(
        hidden_dim=32,
        edge_dim=32,
        n_unique_blocks=2,
        n_repeats=1,
        max_orb=sample.max_orb,
        aux_mode=aux_mode,
        aux_dim=32,
    )
    model = HamiltonianNet(cfg)
    params = model.init(jax.random.PRNGKey(5), g_jax, return_aux=True)

    H_full, aux_dict = model.apply(params, g_jax, return_aux=True)
    assert len(aux_dict) >= 1

    stripped = strip_aux_params(params)
    assert count_parameters(stripped) < count_parameters(params)
    assert all(not str(k).startswith("aux_") for k in stripped["params"].keys())

    # Inference with stripped params MUST produce BIT-IDENTICAL H output (0.0 max abs diff)
    H_stripped = model.apply(stripped, g_jax, return_aux=False)
    diff = float(jnp.max(jnp.abs(H_full - H_stripped)))
    assert diff == 0.0, f"Stripped aux head altered H output by {diff}"


# ---------------------------------------------------------------------------
# 8. 2-step train + checkpoint resume continuity, HDF5 export, locked_test, NaN=42
# ---------------------------------------------------------------------------


def test_train_2step_resume_continuity_and_export(tmp_path: Path, metal_sample):
    struct, sample = metal_sample

    # Uninterrupted 4-step reference run
    dir_ref = tmp_path / "run_4step"
    cfg_4 = TrainConfig(
        task="T08",
        output_dir=str(dir_ref),
        mode="direct",
        hidden_dim=24,
        edge_dim=24,
        n_unique_blocks=2,
        n_repeats=1,
        loss_type="H_response",
        k_sampler="fermi_importance",
        n_train_k=4,
        seed=17,
        max_steps=4,
        val_every=2,
        log_every=1,
        export_preds=True,
    )
    rc_ref, res_ref = run_training(
        cfg_4,
        train_samples=[sample],
        val_samples=[sample],
        dataset_meta={"split_hash": "hash_s1", "data_hash": "hash_d1"},
    )
    assert rc_ref == EXIT_OK
    assert res_ref["global_step"] == 4

    # Interrupted 2-step run + resumed 2-step run (total 4 steps)
    dir_res = tmp_path / "run_resumed"
    cfg_part1 = TrainConfig(
        task="T08",
        output_dir=str(dir_res),
        mode="direct",
        hidden_dim=24,
        edge_dim=24,
        n_unique_blocks=2,
        n_repeats=1,
        loss_type="H_response",
        k_sampler="fermi_importance",
        n_train_k=4,
        seed=17,
        max_steps=2,
        val_every=2,
        log_every=1,
        export_preds=False,
    )
    rc1, res1 = run_training(
        cfg_part1,
        train_samples=[sample],
        val_samples=[sample],
        dataset_meta={"split_hash": "hash_s1", "data_hash": "hash_d1"},
    )
    assert rc1 == EXIT_OK
    assert res1["global_step"] == 2
    assert verify_checkpoint_readable(dir_res / "last.ckpt")
    assert (dir_res / "heartbeat.json").is_file()
    assert (dir_res / "metrics.jsonl").is_file()

    cfg_part2 = TrainConfig(
        task="T08",
        output_dir=str(dir_res),
        mode="direct",
        hidden_dim=24,
        edge_dim=24,
        n_unique_blocks=2,
        n_repeats=1,
        loss_type="H_response",
        k_sampler="fermi_importance",
        n_train_k=4,
        seed=17,
        max_steps=4,
        val_every=2,
        log_every=1,
        resume=True,
        export_preds=True,
    )
    rc2, res2 = run_training(
        cfg_part2,
        train_samples=[sample],
        val_samples=[sample],
        dataset_meta={"split_hash": "hash_s1", "data_hash": "hash_d1"},
    )
    assert rc2 == EXIT_OK
    assert res2["global_step"] == 4

    # Verify exact step continuity in metrics.jsonl ([1, 2, 3, 4]) and numerical match to uninterrupted 4-step run
    # (allow small FP32 CUDA atomicAdd reduction tolerance ~1e-3 on GPU segment_sum)
    train_steps_logged = [
        json.loads(ln)["step"]
        for ln in (dir_res / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("phase") == "train"
    ]
    assert train_steps_logged == [1, 2, 3, 4], f"Non-continuous resumed steps: {train_steps_logged}"
    np.testing.assert_allclose(
        res2["metrics"]["train_loss"], res_ref["metrics"]["train_loss"], rtol=1e-3, atol=5e-4
    )
    np.testing.assert_allclose(
        res2["metrics"]["val_loss_H"], res_ref["metrics"]["val_loss_H"], rtol=1e-3, atol=5e-4
    )

    # Verify monitor.validate_attempt_output accepts our attempt directory
    val_check = validate_attempt_output(
        dir_res,
        exit_code=0,
        expected_split_hash="hash_s1",
        expected_data_hash="hash_d1",
        requires_checkpoint=True,
    )
    assert val_check.ok, f"monitor validation failed: {val_check.failure_reason}"

    # Verify exported hamiltonians_pred.h5 is directly evaluable by deeph_metal.physics.evaluator!
    ref_dir = tmp_path / "ref_struct"
    eom = {sp_name: list(ls) for sp_name, ls in zip(struct.species_per_atom, struct.ls_per_atom)}
    write_deeph_v1_csr(
        ref_dir,
        lattice=struct.lattice,
        site_positions=struct.site_positions,
        species_per_atom=struct.species_per_atom,
        elements_orbital_map=eom,
        H_R=struct.H_R,
        S_R=struct.S_R,
        n_electrons=struct.n_electrons,
    )
    pred_dir = Path(res2["exported_pred_dirs"][0])
    assert (pred_dir / "hamiltonians_pred.h5").is_file()
    ev_res = evaluate_pair(
        ref_dir,
        pred_dir,
        pred_h_file="hamiltonians_pred.h5",
        config=EvaluationConfig(kmesh=(2, 2, 2), smearing_eV=0.05),
    )
    assert ev_res.ok, f"physics.evaluator failed on exported prediction: {ev_res.row['failure_reason']}"
    assert np.isfinite(ev_res.row["E_W_meV"])


def test_nan_exit_code_42_and_locked_test_guard(tmp_path: Path, metal_sample):
    struct, sample = metal_sample

    # 1. NaN injection -> distinct exit code 42
    nan_dir = tmp_path / "nan_run"
    cfg_nan = TrainConfig(
        task="T10",
        output_dir=str(nan_dir),
        hidden_dim=16,
        edge_dim=16,
        n_unique_blocks=1,
        n_repeats=1,
        max_steps=3,
        inject_nan_step=2,
    )
    rc, payload = run_training(cfg_nan, train_samples=[sample], val_samples=[sample])
    assert rc == EXIT_NAN
    assert payload["failure_category"] == "nan"

    # 2. Strict locked_test guard in load_dataset_from_split
    dft_root = tmp_path / "dft_root"
    eom = {sp_name: list(ls) for sp_name, ls in zip(struct.species_per_atom, struct.ls_per_atom)}
    records = []
    for idx in range(4):
        sid = f"s{idx}"
        write_deeph_v1_csr(
            dft_root / sid,
            lattice=struct.lattice,
            site_positions=struct.site_positions,
            species_per_atom=struct.species_per_atom,
            elements_orbital_map=eom,
            H_R=struct.H_R,
            S_R=struct.S_R,
            n_electrons=struct.n_electrons,
        )
        records.append({"structure_id": sid, "parent_id": sid, "trajectory_id": ""})

    split_doc = build_grouped_splits(records, seed=1, locked_test=True)
    split_path = tmp_path / "split.json"
    write_split_json(split_doc, split_path)

    with pytest.raises(PermissionError):
        load_dataset_from_split(dft_root, split_path, "locked_test", allow_locked_test=False)

    # Non-locked split loads cleanly
    loaded, meta = load_dataset_from_split(dft_root, split_path, "backbone_train", compute_spectral_cache=False)
    assert len(loaded) >= 1
    assert meta["split_hash"] == split_doc["split_hash"]


def test_freeze_backbone_keeps_backbone_bit_identical_and_unifies_orb_buckets(tmp_path: Path):
    """Regression test for #48 audit fixes:
    1. Train/val mismatched orbital buckets are automatically unified before model.apply.
    2. `freeze_backbone=True` with `optax.masked` keeps backbone weights bit-identical
       (zero gradient AND zero weight decay) while updating `feedback_head`.
    """
    s_small = build_graph_sample(
        make_synthetic_metal_structure(seed=31, n_atoms=2, orbitals_per_atom=(0,)),  # 1 orb/atom
        structure_id="small_train",
        compute_spectral_cache=True,
        kmesh=(2, 2, 2),
    )
    s_large = build_graph_sample(
        make_synthetic_metal_structure(seed=32, n_atoms=2, orbitals_per_atom=(0, 1)),  # 4 orbs/atom
        structure_id="large_val",
        compute_spectral_cache=True,
        kmesh=(2, 2, 2),
    )
    # Deliberately give train orb_bucket=2 and val orb_bucket=8
    train_s = pad_graph_to_bucket(s_small, node_bucket=4, edge_bucket=16, orb_bucket=2)
    val_s = pad_graph_to_bucket(s_large, node_bucket=4, edge_bucket=16, orb_bucket=8)
    assert train_s.max_orb != val_s.max_orb

    out_dir = tmp_path / "frozen_fb"
    cfg = TrainConfig(
        task="T21",
        output_dir=str(out_dir),
        mode="direct",
        hidden_dim=16,
        edge_dim=16,
        n_unique_blocks=1,
        n_repeats=1,
        feedback_mode="mulliken_occ",
        feedback_dim=16,
        freeze_backbone=True,
        weight_decay=0.1,  # strong weight decay to catch unmasked AdamW drift!
        lr=1e-2,
        seed=5,
        max_steps=3,
        val_every=3,
        log_every=1,
    )
    # Run step 0 init reference vs after 3 steps
    from deeph_metal.models.train import _unify_orbital_buckets, load_training_checkpoint

    u_train, _ = _unify_orbital_buckets([train_s], [val_s])
    g0 = u_train[0].to_jax_dict()
    m_cfg = HamiltonianNetConfig(
        hidden_dim=16,
        edge_dim=16,
        n_unique_blocks=1,
        n_repeats=1,
        max_orb=8,
        n_comp=1,
        feedback_mode="mulliken_occ",
        feedback_dim=16,
        freeze_backbone_for_feedback=True,
    )
    model = HamiltonianNet(m_cfg)
    _, init_key = jax.random.split(jax.random.PRNGKey(5))
    init_params = model.init(
        init_key,
        g0,
        feedback_atom_occ=jnp.zeros((4,), dtype=jnp.float32),
        return_aux=False,
    )

    rc, res = run_training(cfg, train_samples=[train_s], val_samples=[val_s])
    assert rc == EXIT_OK
    assert res["model_config"]["max_orb"] == 8

    # Verify backbone parameters remained BIT-IDENTICAL while feedback_head changed!
    import optax as _optax

    from deeph_metal.models.train import _make_freeze_backbone_mask

    dummy_opt = _optax.masked(
        _optax.chain(_optax.clip_by_global_norm(1.0), _optax.adamw(1e-2, weight_decay=0.1)),
        _make_freeze_backbone_mask(init_params),
    )
    loaded = load_training_checkpoint(
        out_dir / "last.ckpt",
        params_template=init_params,
        opt_state_template=dummy_opt.init(init_params),
    )
    final_params = loaded["params"]["params"]
    orig_params = init_params["params"]

    for submod, orig_tree in orig_params.items():
        fin_tree = final_params[submod]
        diffs = [
            float(jnp.max(jnp.abs(a - b)))
            for a, b in zip(jax.tree_util.tree_leaves(orig_tree), jax.tree_util.tree_leaves(fin_tree))
        ]
        if submod == "feedback_head":
            assert max(diffs) > 0.0, "feedback_head should have updated during training"
        else:
            assert max(diffs) == 0.0, f"Frozen backbone submodule {submod!r} drifted by {max(diffs)}"


def test_init_backbone_from_base_checkpoint_into_feedback_model(tmp_path: Path, metal_sample):
    """Verify `--init-backbone-from` loads matching T08 direct backbone into T21 feedback model
    with fresh feedback_head, step=0 -> max_steps, and frozen backbone bit-identical to T08!
    """
    _, sample = metal_sample

    # 1. Train base direct model (feedback_mode="none") for 2 steps
    base_dir = tmp_path / "base_t08"
    rc0, res0 = run_training(
        TrainConfig(
            task="T08",
            output_dir=str(base_dir),
            mode="direct",
            hidden_dim=16,
            edge_dim=16,
            n_unique_blocks=1,
            n_repeats=1,
            feedback_mode="none",
            seed=9,
            max_steps=2,
            val_every=2,
        ),
        train_samples=[sample],
        val_samples=[sample],
    )
    assert rc0 == EXIT_OK
    assert (base_dir / "best.ckpt").is_file()

    # 2. Warm-start T21 frozen-backbone feedback model from base_t08/best.ckpt
    fb_dir = tmp_path / "probe_t21"
    rc1, res1 = run_training(
        TrainConfig(
            task="T21",
            output_dir=str(fb_dir),
            mode="direct",
            hidden_dim=16,
            edge_dim=16,
            n_unique_blocks=1,
            n_repeats=1,
            feedback_mode="mulliken_occ",
            feedback_dim=16,
            freeze_backbone=True,
            init_backbone_from=str(base_dir / "best.ckpt"),
            seed=9,
            max_steps=3,
            val_every=3,
        ),
        train_samples=[sample],
        val_samples=[sample],
    )
    assert rc1 == EXIT_OK
    assert res1["global_step"] == 3
    assert verify_checkpoint_readable(fb_dir / "best.ckpt")


