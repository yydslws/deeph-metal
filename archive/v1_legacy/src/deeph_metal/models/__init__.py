"""JAX/Flax compact Hamiltonian model & training suite for DeepH Metal Routes A/B/D/E/F/G.

Provides:
- `graph_data`: DeepH HDF5/NPZ -> padded/bucketed atomic-block graph loader with
  strict `split.json` / `locked_test` enforcement, cached FP64 reference eigenbasis,
  and DeepH-v1 HDF5 prediction export.
- `hamiltonian_net`: Compact 1-10M param Flax Linen message-passing Hamiltonian
  network supporting Direct, HIVE-style iterative field (independent K & fixed-grid
  prefix means), Route E weight sharing, Route F Mulliken occupation feedback, and
  Route G removable multi-task auxiliary heads.
- `losses`: JAX-differentiable Route B spectral/response losses (`pure_H`, `H_band`,
  `H_nextham_blocks`, `H_occ_direct`, `H_response`, `H_response_band`) and Route D
  importance-weighted k-point samplers (`uniform`, `fermi_importance`,
  `residual_weighted`, `mixed`).
- `train`: Campaign-compatible training, benchmarking, atomic checkpoint/resume,
  heartbeat, NaN/OOM exit-code handling, and HDF5 prediction export CLI.
"""

from __future__ import annotations

from .graph_data import (
    ELEMENT_TO_Z,
    GraphSample,
    ReferenceSpectralCache,
    assemble_bloch_jax,
    build_graph_sample,
    build_reference_spectral_cache,
    export_predicted_hamiltonian_h5,
    load_dataset_from_split,
    pad_graph_to_bucket,
    unpad_edge_blocks_to_H_R,
)
from .hamiltonian_net import (
    HamiltonianNet,
    HamiltonianNetConfig,
    count_parameters,
    compute_mulliken_occupations_np,
    hive_euler_inference,
    hive_fixed_grid_prefix_inference,
    make_route_e_config,
    match_hidden_dim_for_params,
    strip_aux_params,
)
from .losses import (
    KPointSampler,
    build_response_kernel_G_jax,
    compute_route_b_loss,
    fermi_dirac_derivative_jax,
    fermi_dirac_jax,
    h_band_loss_jax,
    h_nextham_blocks_loss_jax,
    h_occ_direct_loss_jax,
    h_response_loss_jax,
    masked_block_mse,
    solve_fermi_level_jax,
)

__all__ = [
    # graph_data
    "ELEMENT_TO_Z",
    "GraphSample",
    "ReferenceSpectralCache",
    "assemble_bloch_jax",
    "build_graph_sample",
    "build_reference_spectral_cache",
    "export_predicted_hamiltonian_h5",
    "load_dataset_from_split",
    "pad_graph_to_bucket",
    "unpad_edge_blocks_to_H_R",
    # hamiltonian_net
    "HamiltonianNet",
    "HamiltonianNetConfig",
    "count_parameters",
    "compute_mulliken_occupations_np",
    "hive_euler_inference",
    "hive_fixed_grid_prefix_inference",
    "make_route_e_config",
    "match_hidden_dim_for_params",
    "strip_aux_params",
    # losses
    "KPointSampler",
    "build_response_kernel_G_jax",
    "compute_route_b_loss",
    "fermi_dirac_derivative_jax",
    "fermi_dirac_jax",
    "h_band_loss_jax",
    "h_nextham_blocks_loss_jax",
    "h_occ_direct_loss_jax",
    "h_response_loss_jax",
    "masked_block_mse",
    "solve_fermi_level_jax",
]
