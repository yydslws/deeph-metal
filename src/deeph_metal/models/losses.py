"""JAX-differentiable losses for Route B & Route D k-point samplers (§4.B, §4.D).

Implements:
- `pure_H`: masked real-space Hamiltonian block MSE (with optional global gauge removal)
- `H_band`: direct near-Fermi eigenvalue supervision in window `|e*_kn| <= W`
- `H_nextham_blocks`: fixed PP/PQ/QQ subspace block-weighted loss (NextHAM loss transplant
  control without zero-step H0)
- `H_occ_direct`: smooth occupation matrix `f_tau(A_hat - mu_hat I)` direct supervision
  with custom degeneracy-safe matrix-function Fréchet derivative VJP
- `H_response`: exact §4.B first-order matrix-function difference-quotient kernel `G_mn`
  with shared real `Delta_mu` (and zero-denominator guard + `Delta_mu=0` control)
- `H_response_band`: combined `L_H + lambda * L_resp + eta * L_band`
- `KPointSampler`: Route D k-point samplers (`uniform`, `fermi_importance`,
  `residual_weighted`, `mixed`) with unbiased `w_k / p_k` importance weighting!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from .graph_data import GraphSample, ReferenceSpectralCache, assemble_bloch_jax


# ---------------------------------------------------------------------------
# Smooth Fermi-Dirac & exact difference-quotient kernel G_mn (JAX)
# ---------------------------------------------------------------------------


def fermi_dirac_jax(x: jnp.ndarray, tau: float) -> jnp.ndarray:
    """Numerically stable JAX Fermi-Dirac function f_tau(x) = 1 / (1 + exp(x / tau))."""
    z = jnp.asarray(x, dtype=jnp.float32) / jnp.asarray(tau, dtype=jnp.float32)
    return jax.nn.sigmoid(-z)


def fermi_dirac_derivative_jax(x: jnp.ndarray, tau: float) -> jnp.ndarray:
    """Exact derivative f'_tau(x) = -(1 / tau) * f_tau(x) * (1 - f_tau(x))."""
    f = fermi_dirac_jax(x, tau)
    return -(1.0 / jnp.asarray(tau, dtype=jnp.float32)) * f * (1.0 - f)


def build_response_kernel_G_jax(
    e_k: jnp.ndarray,
    tau_eV: float,
    *,
    deg_eps: float | None = None,
) -> jnp.ndarray:
    """JAX implementation of §4.B Fermi-Dirac difference-quotient kernel G_mn.

    G_mn = [f_tau(e_m) - f_tau(e_n)] / (e_m - e_n)   if |e_m - e_n| > eps,
         = f'_tau((e_m + e_n) / 2)                    otherwise.

    Uses double-`jnp.where` safe division so both forward values and autodiff gradients
    are strictly finite even at exact degeneracies `e_m == e_n`.
    Matches `deeph_metal.physics.spectral.build_response_kernel_G`.
    """
    e = jnp.asarray(e_k)
    dtype = e.dtype
    tau = jnp.asarray(tau_eV, dtype=dtype)
    eps_val = float(deg_eps) if deg_eps is not None else max(1e-7 * float(tau_eV), 1e-6 if dtype == jnp.float32 else 1e-10)
    eps = jnp.asarray(eps_val, dtype=dtype)

    f = jax.nn.sigmoid(-(e / tau))
    de = e[..., :, None] - e[..., None, :]
    mid = 0.5 * (e[..., :, None] + e[..., None, :])
    near_deg = jnp.abs(de) <= eps

    safe_de = jnp.where(near_deg, jnp.ones_like(de), de)
    G_diff = (f[..., :, None] - f[..., None, :]) / safe_de
    f_mid = jax.nn.sigmoid(-(mid / tau))
    G_deriv = -(1.0 / tau) * f_mid * (1.0 - f_mid)
    return jnp.where(near_deg, G_deriv, G_diff)


def solve_fermi_level_jax(
    eigvals: jnp.ndarray,
    k_weights: jnp.ndarray,
    n_electrons: float,
    *,
    smearing_eV: float = 0.05,
    spinful: bool = False,
    mu_init: float | jnp.ndarray | None = None,
    n_bisect: int = 36,
    n_newton: int = 4,
) -> jnp.ndarray:
    """Differentiable JAX chemical potential solver matching N(mu) = n_electrons.

    Uses `n_bisect` stop-gradient bisection iterations to find the exact root, followed
    by `n_newton` differentiable Newton steps (implicit differentiation via 1 step at
    convergence) so gradients through `mu(eigvals)` are exact and well-conditioned.
    """
    e = jnp.asarray(eigvals, dtype=jnp.float32)
    w = jnp.asarray(k_weights, dtype=jnp.float32)
    w = w / jnp.maximum(jnp.sum(w), 1e-12)
    g_s = jnp.asarray(1.0 if spinful else 2.0, dtype=jnp.float32)
    tau = jnp.asarray(smearing_eV, dtype=jnp.float32)
    ne = jnp.asarray(n_electrons, dtype=jnp.float32)

    e_sg = jax.lax.stop_gradient(e)
    pad = jnp.maximum(40.0 * tau, 2.0)
    lo = jnp.min(e_sg) - pad
    hi = jnp.max(e_sg) + pad

    def _bisect_body(_, state):
        l_val, h_val = state
        mid = 0.5 * (l_val + h_val)
        n_mid = g_s * jnp.sum(w[:, None] * jax.nn.sigmoid(-(e_sg - mid) / tau))
        l_next = jnp.where(n_mid < ne, mid, l_val)
        h_next = jnp.where(n_mid < ne, h_val, mid)
        return (l_next, h_next)

    lo_f, hi_f = jax.lax.fori_loop(0, n_bisect, _bisect_body, (lo, hi))
    mu = 0.5 * (lo_f + hi_f)

    # Differentiable Newton refinement (safe denominator guard for gapped insulators)
    def _newton_body(_, m_val):
        f = jax.nn.sigmoid(-(e - m_val) / tau)
        res = g_s * jnp.sum(w[:, None] * f) - ne
        # dN/dmu = (g_s / tau) * sum w f (1 - f) >= 0
        dndmu = (g_s / tau) * jnp.sum(w[:, None] * f * (1.0 - f))
        safe_den = jnp.where(dndmu > 1e-8, dndmu, 1.0)
        step = jnp.where(dndmu > 1e-8, res / safe_den, 0.0)
        step = jnp.clip(step, -2.0 * tau, 2.0 * tau)
        return m_val - step

    mu = jax.lax.fori_loop(0, n_newton, _newton_body, mu)
    return mu


# ---------------------------------------------------------------------------
# Masked real-space Hamiltonian loss (pure_H)
# ---------------------------------------------------------------------------


def masked_block_mse(
    pred: jnp.ndarray,
    target: jnp.ndarray,
    block_mask: jnp.ndarray,
    edge_mask: jnp.ndarray,
    *,
    S_blocks: jnp.ndarray | None = None,
    remove_global_gauge: bool = False,
) -> jnp.ndarray:
    """Masked MSE over valid orbital block entries `(E, O, O, C)`."""
    mask = block_mask[..., None] * edge_mask[:, None, None, None]
    diff = pred - target
    if remove_global_gauge and S_blocks is not None:
        s_m = S_blocks * mask
        num = jnp.sum(diff * s_m)
        den = jnp.sum(s_m * s_m)
        c = jnp.where(den > 1e-12, num / jnp.where(den > 1e-12, den, 1.0), 0.0)
        diff = diff - c * S_blocks
    sq = jnp.sum((diff * diff) * mask)
    denom = jnp.maximum(jnp.sum(mask) * pred.shape[-1], 1.0)
    return sq / denom


def _orthogonalize_k(H_k: jnp.ndarray, S_inv_half: jnp.ndarray) -> jnp.ndarray:
    hi = jax.lax.Precision.HIGHEST
    A_k = jnp.matmul(jnp.matmul(S_inv_half, H_k, precision=hi), S_inv_half, precision=hi)
    return 0.5 * (A_k + jnp.swapaxes(jnp.conj(A_k), -1, -2))


def _eigenbasis_rotate(U_ref: jnp.ndarray, dA: jnp.ndarray) -> jnp.ndarray:
    hi = jax.lax.Precision.HIGHEST
    return jnp.matmul(jnp.matmul(jnp.swapaxes(jnp.conj(U_ref), -1, -2), dA, precision=hi), U_ref, precision=hi)


# ---------------------------------------------------------------------------
# Degeneracy-safe matrix-function f_tau(A - mu I) with exact Fréchet VJP
# ---------------------------------------------------------------------------


def _smooth_fermi_matrix_func(A_k: jnp.ndarray, mu: jnp.ndarray, tau_eV: float) -> jnp.ndarray:
    """Compute smooth Fermi-Dirac matrix function f_tau(A_k - mu I) with degeneracy-safe VJP.

    Standard autodiff through `jnp.linalg.eigh` divides by `e_m - e_n` and produces NaN at
    exact degeneracies. The exact Daleckii-Krein Fréchet derivative of `f_tau(A)` is
    `dF = U (G_mn * (U^H dA U)) U^H`, which is smooth and finite everywhere!
    """
    tau_f = float(tau_eV)

    @jax.custom_vjp
    def _apply(A_in: jnp.ndarray, mu_in: jnp.ndarray) -> jnp.ndarray:
        A_h = 0.5 * (A_in + jnp.swapaxes(jnp.conj(A_in), -1, -2))
        ev, U = jnp.linalg.eigh(A_h)
        e = ev - mu_in
        f = jax.nn.sigmoid(-(e / tau_f))
        return jnp.einsum("...in,...n,...jn->...ij", U, f.astype(U.dtype), jnp.conj(U))

    def _fwd(A_in: jnp.ndarray, mu_in: jnp.ndarray):
        A_h = 0.5 * (A_in + jnp.swapaxes(jnp.conj(A_in), -1, -2))
        ev, U = jnp.linalg.eigh(A_h)
        e = ev - mu_in
        f = jax.nn.sigmoid(-(e / tau_f))
        rho = jnp.einsum("...in,...n,...jn->...ij", U, f.astype(U.dtype), jnp.conj(U))
        return rho, (e, U)

    def _bwd(res, g_rho: jnp.ndarray):
        e, U = res
        # Hermitize incoming cotangent
        g_h = 0.5 * (g_rho + jnp.swapaxes(jnp.conj(g_rho), -1, -2))
        G = build_response_kernel_G_jax(e, tau_f)
        # Rotate cotangent into eigenbasis: M = U^H g_h U
        M = jnp.swapaxes(jnp.conj(U), -1, -2) @ g_h @ U
        GM = G.astype(M.dtype) * M
        # Back to orthogonal AO basis: g_A = U (G * M) U^H
        g_A = U @ GM @ jnp.swapaxes(jnp.conj(U), -1, -2)
        g_A = 0.5 * (g_A + jnp.swapaxes(jnp.conj(g_A), -1, -2))
        # Derivative w.r.t. mu: d/dmu [f(e - mu)] = -f'(e - mu)
        fp = fermi_dirac_derivative_jax(e, tau_f)
        diag_M = jnp.real(jnp.diagonal(M, axis1=-2, axis2=-1))
        g_mu = -jnp.sum(fp * diag_M)
        return g_A, g_mu

    _apply.defvjp(_fwd, _bwd)
    return _apply(A_k, mu)


# ---------------------------------------------------------------------------
# Route B spectral / subspace / occupation / response losses
# ---------------------------------------------------------------------------


def h_band_loss_jax(
    A_pred: jnp.ndarray,
    e_ref: jnp.ndarray,
    k_weights: jnp.ndarray,
    n_electrons: float,
    *,
    window_eV: float = 0.25,
    smearing_eV: float = 0.05,
    spinful: bool = False,
    mu_ref: float | None = None,
    solve_pred_mu: bool = True,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Direct near-Fermi eigenvalue supervision in window `|e*_kn| <= W`."""
    w = jnp.asarray(k_weights, dtype=jnp.float32)
    w_norm = w / jnp.maximum(jnp.sum(w), 1e-12)
    # Eigenvalues only (no eigenvector gradient issues!)
    eps_pred = jnp.linalg.eigvalsh(A_pred)
    if solve_pred_mu:
        mu_pred = solve_fermi_level_jax(
            eps_pred, w_norm, n_electrons, smearing_eV=smearing_eV, spinful=spinful
        )
    else:
        mu_pred = jnp.asarray(0.0 if mu_ref is None else mu_ref, dtype=jnp.float32)
    e_pred = eps_pred - mu_pred

    win_mask = (jnp.abs(e_ref) <= float(window_eV)).astype(jnp.float32)
    # Fallback to all bands if a sampled k-subset has zero states in [-W, W] (e.g. gapped MoS2)
    has_win = jnp.sum(win_mask) > 0.0
    eff_mask = jnp.where(has_win, win_mask, jnp.ones_like(win_mask))
    w2d = w[:, None] * eff_mask
    diff = e_pred - e_ref
    denom = jnp.maximum(jnp.sum(w2d), 1e-12)
    loss = jnp.sum(w2d * (diff * diff)) / denom
    per_k = jnp.sum(eff_mask * (diff * diff), axis=-1) / jnp.maximum(jnp.sum(eff_mask, axis=-1), 1.0)
    return loss, {"mu_pred": mu_pred, "per_k_loss": per_k, "has_window_states": has_win.astype(jnp.float32)}


def h_nextham_blocks_loss_jax(
    A_pred: jnp.ndarray,
    A_ref: jnp.ndarray,
    U_ref: jnp.ndarray,
    e_ref: jnp.ndarray,
    k_weights: jnp.ndarray,
    *,
    window_eV: float = 0.25,
    w_pp: float = 10.0,
    w_pq: float = 3.0,
    w_qq: float = 1.0,
    remove_global_gauge: bool = False,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """NextHAM-style fixed PP/PQ/QQ block-weighted loss in reference eigenbasis U_k.

    NOTE (§4.B): Fixed-block loss transplant control (without zero-step H0).
    """
    w = jnp.asarray(k_weights, dtype=jnp.float32)
    dA = A_pred - A_ref
    if remove_global_gauge:
        n_ao = dA.shape[-1]
        tr = jnp.real(jnp.trace(dA, axis1=-2, axis2=-1))
        w_sum = jnp.maximum(jnp.sum(w), 1e-12)
        c = jnp.sum(w * tr) / (w_sum * float(n_ao))
        dA = dA - c * jnp.eye(n_ao, dtype=dA.dtype)[None, :, :]

    B = _eigenbasis_rotate(U_ref, dA)
    p_mask = (jnp.abs(e_ref) <= float(window_eV)).astype(jnp.float32)
    q_mask = 1.0 - p_mask

    pp = p_mask[:, :, None] * p_mask[:, None, :]
    qq = q_mask[:, :, None] * q_mask[:, None, :]
    pq = 1.0 - pp - qq
    weight_mat = float(w_pp) * pp + float(w_pq) * pq + float(w_qq) * qq

    b_sq = jnp.real(B * jnp.conj(B))
    n_ao = float(B.shape[-1])
    per_k = jnp.sum(weight_mat * b_sq, axis=(-2, -1)) / max(n_ao * n_ao, 1.0)
    loss = jnp.sum(w * per_k)
    return loss, {"per_k_loss": per_k}


def h_occ_direct_loss_jax(
    A_pred: jnp.ndarray,
    A_ref: jnp.ndarray,
    e_ref: jnp.ndarray,
    U_ref: jnp.ndarray,
    k_weights: jnp.ndarray,
    n_electrons: float,
    *,
    tau_eV: float = 0.05,
    spinful: bool = False,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Direct smooth occupation matrix supervision ||f_tau(A_hat - mu_hat I) - f_tau(A* - mu* I)||_F^2."""
    w = jnp.asarray(k_weights, dtype=jnp.float32)
    w_norm = w / jnp.maximum(jnp.sum(w), 1e-12)
    eps_pred = jnp.linalg.eigvalsh(A_pred)
    mu_pred = solve_fermi_level_jax(
        eps_pred, w_norm, n_electrons, smearing_eV=tau_eV, spinful=spinful
    )
    rho_pred = _smooth_fermi_matrix_func(A_pred, mu_pred, tau_eV)
    f_ref = fermi_dirac_jax(e_ref, tau_eV)
    rho_ref = jnp.einsum("kin,kn,kjn->kij", U_ref, f_ref.astype(U_ref.dtype), jnp.conj(U_ref))

    diff = rho_pred - rho_ref
    per_k = jnp.sum(jnp.real(diff * jnp.conj(diff)), axis=(-2, -1))
    loss = jnp.sum(w * per_k)
    return loss, {"mu_pred": mu_pred, "per_k_loss": per_k}


def h_response_loss_jax(
    A_pred: jnp.ndarray,
    A_ref: jnp.ndarray,
    U_ref: jnp.ndarray,
    e_ref: jnp.ndarray,
    k_weights: jnp.ndarray,
    *,
    tau_eV: float = 0.05,
    include_delta_mu: bool = True,
    remove_global_gauge: bool = False,
    denom_tol: float = 1e-12,
    deg_eps: float | None = None,
    cached_full_mesh_denom: float | None = None,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Exact §4.B Route B response-weighted loss in JAX.

    Matches `deeph_metal.physics.spectral.compute_route_b_response`:
      B_k = U_k^H (A_hat_k - A*_k) U_k
      Delta_mu = [sum_{kn} w_k f'_tau(e*_kn) Re(B_{knn})] / [sum_{kn} w_k f'_tau(e*_kn)]
      L_resp = sum_k w_k || G_k * (B_k - Delta_mu I) ||_F^2

    Zero-denominator guard: when |denom| <= denom_tol, smoothly disables Delta_mu (= 0)
    with strictly finite forward & backward values and sets `delta_mu_valid = 0.0`.
    """
    real_dtype = e_ref.dtype
    w = jnp.asarray(k_weights, dtype=real_dtype)
    dA = A_pred - A_ref
    n_ao = dA.shape[-1]

    global_c = jnp.asarray(0.0, dtype=real_dtype)
    if remove_global_gauge:
        tr = jnp.real(jnp.trace(dA, axis1=-2, axis2=-1))
        w_sum = jnp.maximum(jnp.sum(w), jnp.asarray(1e-12, dtype=real_dtype))
        global_c = jnp.sum(w * tr) / (w_sum * jnp.asarray(n_ao, dtype=real_dtype))
        dA = dA - global_c.astype(dA.dtype) * jnp.eye(n_ao, dtype=dA.dtype)[None, :, :]

    B = _eigenbasis_rotate(U_ref, dA)

    # First-order shared chemical potential shift Delta_mu
    fp = -(1.0 / jnp.asarray(tau_eV, dtype=real_dtype)) * jax.nn.sigmoid(-(e_ref / jnp.asarray(tau_eV, dtype=real_dtype))) * (
        1.0 - jax.nn.sigmoid(-(e_ref / jnp.asarray(tau_eV, dtype=real_dtype)))
    )
    diag_B = jnp.real(jnp.diagonal(B, axis1=-2, axis2=-1))
    mu_num = jnp.sum(w[:, None] * fp * diag_B)
    if cached_full_mesh_denom is not None:
        mu_den = jnp.asarray(cached_full_mesh_denom, dtype=real_dtype)
    else:
        mu_den = jnp.sum(w[:, None] * fp)

    valid = jnp.abs(mu_den) > jnp.asarray(denom_tol, dtype=real_dtype)
    safe_den = jnp.where(valid, mu_den, jnp.ones_like(mu_den))
    raw_dmu = jnp.where(valid, mu_num / safe_den, jnp.zeros_like(mu_num))
    delta_mu = raw_dmu if include_delta_mu else jnp.zeros_like(raw_dmu)

    G = build_response_kernel_G_jax(e_ref, tau_eV, deg_eps=deg_eps)
    eye = jnp.eye(n_ao, dtype=B.dtype)[None, :, :]
    B_eff = B - delta_mu.astype(B.dtype) * eye
    dF = G.astype(B.dtype) * B_eff
    per_k = jnp.sum(jnp.real(dF * jnp.conj(dF)), axis=(-2, -1))
    loss = jnp.sum(w * per_k)

    return loss, {
        "delta_mu": delta_mu,
        "delta_mu_valid": valid.astype(real_dtype),
        "delta_mu_denominator": mu_den,
        "global_gauge_removed_eV": global_c,
        "per_k_loss": per_k,
    }


def compute_route_b_loss(
    H_pred_blocks: jnp.ndarray,
    sample: GraphSample,
    *,
    loss_type: str = "pure_H",
    k_indices: jnp.ndarray | None = None,
    k_weights_override: jnp.ndarray | None = None,
    lambda_resp: float = 0.1,
    eta_band: float = 0.1,
    tau_eV: float = 0.05,
    window_eV: float = 0.25,
    include_delta_mu: bool = True,
    remove_global_gauge: bool = False,
    w_pp: float = 10.0,
    w_pq: float = 3.0,
    w_qq: float = 1.0,
    denom_tol: float = 1e-12,
    use_cached_full_mesh_denom: bool = False,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Unified Route B loss dispatcher supporting all 6 ablation modes (§4.B)."""
    valid_types = {
        "pure_H",
        "H_band",
        "H_nextham_blocks",
        "H_occ_direct",
        "H_response",
        "H_response_band",
    }
    if loss_type not in valid_types:
        raise ValueError(f"Unknown loss_type={loss_type!r}; expected one of {sorted(valid_types)}")

    block_mask = jnp.asarray(sample.block_mask, dtype=jnp.float32)
    edge_mask = jnp.asarray(sample.edge_mask, dtype=jnp.float32)
    H_target = jnp.asarray(sample.H_target, dtype=jnp.float32)
    S_blocks = jnp.asarray(sample.S_blocks, dtype=jnp.float32)

    loss_h = masked_block_mse(
        H_pred_blocks,
        H_target,
        block_mask,
        edge_mask,
        S_blocks=S_blocks,
        remove_global_gauge=remove_global_gauge,
    )
    aux: dict[str, jnp.ndarray] = {"loss_H": loss_h}
    if loss_type == "pure_H":
        aux["loss_total"] = loss_h
        return loss_h, aux

    if sample.spectral_cache is None:
        raise ValueError(f"loss_type={loss_type!r} requires sample.spectral_cache to be populated")
    cache: ReferenceSpectralCache = sample.spectral_cache

    if k_indices is not None:
        idx = jnp.asarray(k_indices, dtype=jnp.int32)
        kpts = jnp.asarray(cache.kpoints, dtype=jnp.float32)[idx]
        S_inv_half = jnp.asarray(cache.S_inv_half, dtype=jnp.complex64)[idx]
        A_ref = jnp.asarray(cache.A_ref, dtype=jnp.complex64)[idx]
        U_ref = jnp.asarray(cache.U_ref, dtype=jnp.complex64)[idx]
        e_ref = jnp.asarray(cache.e_ref, dtype=jnp.float32)[idx]
        w_k = (
            jnp.asarray(k_weights_override, dtype=jnp.float32)
            if k_weights_override is not None
            else jnp.asarray(cache.k_weights, dtype=jnp.float32)[idx]
        )
    else:
        kpts = jnp.asarray(cache.kpoints, dtype=jnp.float32)
        S_inv_half = jnp.asarray(cache.S_inv_half, dtype=jnp.complex64)
        A_ref = jnp.asarray(cache.A_ref, dtype=jnp.complex64)
        U_ref = jnp.asarray(cache.U_ref, dtype=jnp.complex64)
        e_ref = jnp.asarray(cache.e_ref, dtype=jnp.float32)
        w_k = (
            jnp.asarray(k_weights_override, dtype=jnp.float32)
            if k_weights_override is not None
            else jnp.asarray(cache.k_weights, dtype=jnp.float32)
        )

    H_pred_k = assemble_bloch_jax(H_pred_blocks, sample, kpts, enforce_hermitian=True)
    A_pred = _orthogonalize_k(H_pred_k, S_inv_half)

    total = loss_h
    cached_denom: float | None = None
    if use_cached_full_mesh_denom:
        full_fp = -(1.0 / float(tau_eV)) * (1.0 / (1.0 + np.exp(np.clip(cache.e_ref / tau_eV, -50.0, 50.0)))) * (
            1.0 - 1.0 / (1.0 + np.exp(np.clip(cache.e_ref / tau_eV, -50.0, 50.0)))
        )
        cached_denom = float(np.sum(cache.k_weights[:, None] * full_fp))

    if loss_type == "H_band":
        l_band, info = h_band_loss_jax(
            A_pred,
            e_ref,
            w_k,
            sample.n_electrons,
            window_eV=window_eV,
            smearing_eV=tau_eV,
            spinful=sample.spinful,
            mu_ref=cache.mu_ref,
        )
        total = loss_h + float(eta_band) * l_band
        aux["loss_band"] = l_band
        aux["per_k_loss"] = info["per_k_loss"]

    elif loss_type == "H_nextham_blocks":
        l_nh, info = h_nextham_blocks_loss_jax(
            A_pred,
            A_ref,
            U_ref,
            e_ref,
            w_k,
            window_eV=window_eV,
            w_pp=w_pp,
            w_pq=w_pq,
            w_qq=w_qq,
            remove_global_gauge=remove_global_gauge,
        )
        total = loss_h + float(lambda_resp) * l_nh
        aux["loss_nextham_blocks"] = l_nh
        aux["per_k_loss"] = info["per_k_loss"]

    elif loss_type == "H_occ_direct":
        l_occ, info = h_occ_direct_loss_jax(
            A_pred,
            A_ref,
            e_ref,
            U_ref,
            w_k,
            sample.n_electrons,
            tau_eV=tau_eV,
            spinful=sample.spinful,
        )
        total = loss_h + float(lambda_resp) * l_occ
        aux["loss_occ_direct"] = l_occ
        aux["per_k_loss"] = info["per_k_loss"]

    elif loss_type == "H_response":
        l_resp, info = h_response_loss_jax(
            A_pred,
            A_ref,
            U_ref,
            e_ref,
            w_k,
            tau_eV=tau_eV,
            include_delta_mu=include_delta_mu,
            remove_global_gauge=remove_global_gauge,
            denom_tol=denom_tol,
            cached_full_mesh_denom=cached_denom,
        )
        total = loss_h + float(lambda_resp) * l_resp
        aux["loss_resp"] = l_resp
        aux["delta_mu"] = info["delta_mu"]
        aux["delta_mu_valid"] = info["delta_mu_valid"]
        aux["per_k_loss"] = info["per_k_loss"]

    elif loss_type == "H_response_band":
        l_resp, info_r = h_response_loss_jax(
            A_pred,
            A_ref,
            U_ref,
            e_ref,
            w_k,
            tau_eV=tau_eV,
            include_delta_mu=include_delta_mu,
            remove_global_gauge=remove_global_gauge,
            denom_tol=denom_tol,
            cached_full_mesh_denom=cached_denom,
        )
        l_band, info_b = h_band_loss_jax(
            A_pred,
            e_ref,
            w_k,
            sample.n_electrons,
            window_eV=window_eV,
            smearing_eV=tau_eV,
            spinful=sample.spinful,
            mu_ref=cache.mu_ref,
        )
        total = loss_h + float(lambda_resp) * l_resp + float(eta_band) * l_band
        aux["loss_resp"] = l_resp
        aux["loss_band"] = l_band
        aux["delta_mu"] = info_r["delta_mu"]
        aux["delta_mu_valid"] = info_r["delta_mu_valid"]
        aux["per_k_loss"] = info_r["per_k_loss"] + info_b["per_k_loss"]

    aux["loss_total"] = total
    return total, aux


# ---------------------------------------------------------------------------
# Route D k-point samplers (§4.D)
# ---------------------------------------------------------------------------


@dataclass
class KPointSampler:
    """Route D k-point sampler with unbiased `w_k / p_k` importance weighting (§4.D).

    Supported strategies:
      - `uniform`: sample proportional to reference k-weights `w_k`
      - `fermi_importance`: sample proportional to near-Fermi DOS weight `sum_n |f'_tau(e*_kn)|`
      - `residual_weighted`: sample proportional to EMA historical per-k loss residual
      - `mixed`: convex combination of uniform, Fermi importance, and historical residual

    Always preserves a strictly positive uniform floor `uniform_floor` so `w_k / p_k`
    remains bounded and every k-point maintains nonzero support.
    """

    strategy: str = "uniform"
    n_samples: int = 4
    uniform_floor: float = 0.2
    ema_decay: float = 0.8
    unbiased_importance_weights: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        valid = {"uniform", "fermi_importance", "residual_weighted", "mixed"}
        if self.strategy not in valid:
            raise ValueError(f"Unknown k-point sampler strategy {self.strategy!r}; expected {sorted(valid)}")
        if not (0.0 < float(self.uniform_floor) <= 1.0):
            raise ValueError(f"uniform_floor must be in (0, 1], got {self.uniform_floor}")
        self._rng = np.random.default_rng(int(self.seed))
        self._residuals: dict[str, np.ndarray] = {}

    def get_probabilities(self, structure_id: str, cache: ReferenceSpectralCache) -> np.ndarray:
        """Compute sampling distribution `p_k` over the full k-mesh."""
        w = np.asarray(cache.k_weights, dtype=np.float64).ravel()
        w = w / np.maximum(np.sum(w), 1e-12)
        n_k = w.size

        if self.strategy == "uniform":
            return w

        floor = float(self.uniform_floor)
        # Fermi-surface importance distribution
        f_score = np.asarray(cache.fermi_dos_weight, dtype=np.float64).ravel()
        f_raw = w * np.maximum(f_score, 0.0)
        p_fermi = f_raw / np.sum(f_raw) if np.sum(f_raw) > 1e-12 else w.copy()

        # Historical residual distribution
        hist = self._residuals.get(structure_id)
        if hist is None or hist.size != n_k or np.sum(hist) <= 1e-12:
            p_res = w.copy()
        else:
            r_raw = w * np.maximum(hist, 1e-8)
            p_res = r_raw / np.sum(r_raw)

        if self.strategy == "fermi_importance":
            p = (1.0 - floor) * p_fermi + floor * w
        elif self.strategy == "residual_weighted":
            p = (1.0 - floor) * p_res + floor * w
        else:  # mixed
            rem = 1.0 - floor
            p = floor * w + 0.5 * rem * p_fermi + 0.5 * rem * p_res

        p = np.maximum(p, 1e-12)
        return p / np.sum(p)

    def sample(
        self,
        structure_id: str,
        cache: ReferenceSpectralCache,
        *,
        n_samples: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample k-indices and return `(k_indices, importance_weights, p_selected)`.

        When `unbiased_importance_weights=True`, sampling with replacement uses
        `eff_w_i = (1 / M) * (w_{k_i} / p_{k_i})`, which satisfies
        `E[sum_i eff_w_i * ell(k_i)] == sum_k w_k * ell(k)` strictly!
        """
        w = np.asarray(cache.k_weights, dtype=np.float64).ravel()
        w = w / np.maximum(np.sum(w), 1e-12)
        n_k = w.size
        m = int(n_samples) if n_samples is not None else int(self.n_samples)
        m = max(1, m)

        p = self.get_probabilities(structure_id, cache)
        # Sample with replacement so Horvitz-Thompson w_k / p_k is exact unbiased
        k_idx = self._rng.choice(n_k, size=m, replace=True, p=p).astype(np.int32)
        p_sel = p[k_idx]
        w_sel = w[k_idx]

        if self.unbiased_importance_weights:
            eff_w = (w_sel / np.maximum(p_sel, 1e-12)) / float(m)
        else:
            eff_w = np.full(m, 1.0 / float(m), dtype=np.float64)

        return k_idx, eff_w.astype(np.float32), p_sel.astype(np.float32)

    def update_residuals(
        self,
        structure_id: str,
        k_indices: np.ndarray,
        per_k_losses: np.ndarray,
        n_k_total: int,
    ) -> None:
        """Update EMA historical per-k residual table for `residual_weighted` / `mixed`."""
        idx = np.asarray(k_indices, dtype=np.int64).ravel()
        vals = np.asarray(per_k_losses, dtype=np.float64).ravel()
        if structure_id not in self._residuals or self._residuals[structure_id].size != n_k_total:
            init_val = float(np.mean(vals)) if vals.size and np.all(np.isfinite(vals)) else 1.0
            self._residuals[structure_id] = np.full(n_k_total, max(init_val, 1e-6), dtype=np.float64)
        buf = self._residuals[structure_id]
        beta = float(self.ema_decay)
        for ki, vi in zip(idx, vals):
            if 0 <= ki < n_k_total and np.isfinite(vi):
                buf[ki] = beta * buf[ki] + (1.0 - beta) * max(float(vi), 1e-8)

    def state_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "n_samples": self.n_samples,
            "uniform_floor": self.uniform_floor,
            "ema_decay": self.ema_decay,
            "unbiased_importance_weights": self.unbiased_importance_weights,
            "rng_state": self._rng.bit_generator.state,
            "residuals": {k: v.tolist() for k, v in self._residuals.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "rng_state" in state:
            self._rng.bit_generator.state = state["rng_state"]
        self._residuals = {
            str(k): np.asarray(v, dtype=np.float64)
            for k, v in state.get("residuals", {}).items()
        }
