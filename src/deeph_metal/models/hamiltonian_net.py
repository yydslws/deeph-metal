"""Compact 1-10M param Flax Linen Hamiltonian Network for Routes A/B/D/E/F/G.

Compatible with BOTH Flax 0.12.4 (JAX 0.9.1, sczd420) and Flax 0.12.7 (JAX 0.11.0, papp-gpu-bz).

Natively supports:
1. Direct Hamiltonian predictor (`mode="direct"`).
2. Exact HIVE-style iterative field `f_theta(X_t, t)` (`mode="hive"`, [R1] Eq. 2-8):
   - Normalization `Q = H* / sigma_H`, teacher path `X_t = t Q`, single-point training
     loss `||f_theta(t Q, t) - Q||_M^2`.
   - Independent K-step explicit Euler inference (`K in {2, 4, 8, 16}`) AND fixed-grid
     `K=8` prefix mean inference tracked strictly separately!
   - `D_M` step divergence (`D_M == 0` strictly for `K=1`).
3. Route E weight sharing via `(n_unique_blocks, n_repeats, hidden_dim)`:
   `4x1`, `2x2`, `1x4`, `8x1`, `4x2`, `2x4`, `1x8`, plus width-matched parameter-equalized
   configurations.
4. Route F electronic feedback correction head (`feedback_mode` in `none`, `geom_residual`,
   `hidden_feedback`, `mulliken_occ`, `shuffled_occ_control`) with stop-gradient smooth
   Mulliken atomic occupation `Re Tr_atom(D S)` and electron conservation check.
5. Route G multi-task auxiliary heads (`aux_mode` in `none`, `orbital_occ`,
   `density_block`, `band_and_density`, `nonphys_matched_control`), cleanly removable at
   inference via `strip_aux_params` with bit-identical Hamiltonian output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any, Callable, Mapping, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as la

from .graph_data import GraphSample, assemble_bloch_jax
from .losses import fermi_dirac_jax, solve_fermi_level_jax


VALID_MODES = ("direct", "hive")
VALID_FEEDBACK_MODES = (
    "none",
    "geom_residual",
    "hidden_feedback",
    "mulliken_occ",
    "shuffled_occ_control",
)
VALID_AUX_MODES = (
    "none",
    "orbital_occ",
    "density_block",
    "band_and_density",
    "nonphys_matched_control",
)


@dataclass(frozen=True)
class HamiltonianNetConfig:
    """Configuration for `HamiltonianNet` (default ~2.6M params at hidden_dim=192, 4x1)."""

    hidden_dim: int = 192
    edge_dim: int = 192
    n_unique_blocks: int = 4
    n_repeats: int = 1
    max_orb: int = 24
    n_comp: int = 1  # 1 (spinless real) or 2 (spinful complex)
    num_elements: int = 119
    mode: str = "direct"  # "direct" | "hive"
    sigma_H: float = 2.0  # HIVE normalization scale (eV)
    feedback_mode: str = "none"
    feedback_dim: int = 64
    freeze_backbone_for_feedback: bool = False
    aux_mode: str = "none"
    aux_dim: int = 128
    grad_checkpoint: bool = False

    def validate(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Invalid mode={self.mode!r}; expected one of {VALID_MODES}")
        if self.feedback_mode not in VALID_FEEDBACK_MODES:
            raise ValueError(
                f"Invalid feedback_mode={self.feedback_mode!r}; expected one of {VALID_FEEDBACK_MODES}"
            )
        if self.aux_mode not in VALID_AUX_MODES:
            raise ValueError(f"Invalid aux_mode={self.aux_mode!r}; expected one of {VALID_AUX_MODES}")
        if self.n_unique_blocks < 1 or self.n_repeats < 1:
            raise ValueError("n_unique_blocks and n_repeats must be >= 1")
        if self.hidden_dim < 8 or self.edge_dim < 8:
            raise ValueError("hidden_dim and edge_dim must be >= 8")
        if self.n_comp not in (1, 2):
            raise ValueError(f"n_comp must be 1 or 2, got {self.n_comp}")
        if self.sigma_H <= 0.0:
            raise ValueError(f"sigma_H must be > 0, got {self.sigma_H}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "HamiltonianNetConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)


def _sinusoidal_time_embedding(t: jnp.ndarray, dim: int) -> jnp.ndarray:
    """Sinusoidal embedding for scalar HIVE trajectory time t in [0, 1]."""
    half = dim // 2
    freqs = jnp.exp(-math.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / max(half - 1, 1))
    t_arr = jnp.asarray(t, dtype=jnp.float32).reshape(())
    args = t_arr * freqs * (2.0 * jnp.pi)
    emb = jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)
    if dim % 2 == 1:
        emb = jnp.pad(emb, [(0, 1)])
    return emb


def enforce_block_hermiticity(
    blocks: jnp.ndarray,
    rev_edge_idx: jnp.ndarray,
    block_mask: jnp.ndarray,
    edge_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Enforce exact structural Hermiticity H_{ij}(R) = 0.5 * (M_{ij}(R) + M_{ji}(-R)^H)."""
    rev = blocks[rev_edge_idx]  # (E, O, O, C)
    rev_t = jnp.swapaxes(rev, -3, -2)  # transpose orbital axes (a, b) -> (b, a)
    re = 0.5 * (blocks[..., 0] + rev_t[..., 0])
    if blocks.shape[-1] == 2:
        im = 0.5 * (blocks[..., 1] - rev_t[..., 1])
        out = jnp.stack([re, im], axis=-1)
    else:
        out = re[..., None]
    mask = block_mask[..., None] * edge_mask[:, None, None, None]
    return out * mask


class MPBlock(nn.Module):
    """Residual message-passing block with conjugate-edge coupling."""

    hidden_dim: int
    edge_dim: int

    @nn.compact
    def __call__(
        self,
        h_node: jnp.ndarray,
        h_edge: jnp.ndarray,
        src_idx: jnp.ndarray,
        dst_idx: jnp.ndarray,
        rev_edge_idx: jnp.ndarray,
        node_mask: jnp.ndarray,
        edge_mask: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        n_nodes = h_node.shape[0]
        h_src = h_node[src_idx]
        h_dst = h_node[dst_idx]

        # 1. Edge-to-node message
        msg_in = jnp.concatenate([h_src, h_dst, h_edge], axis=-1)
        msg = nn.Dense(self.hidden_dim, name="msg_fc1")(msg_in)
        msg = nn.silu(msg)
        msg = nn.Dense(self.hidden_dim, name="msg_fc2")(msg)
        msg = msg * edge_mask[:, None]

        # Degree-normalized segment aggregation to destination atom
        agg = jax.ops.segment_sum(msg, dst_idx, num_segments=n_nodes)
        deg = jax.ops.segment_sum(edge_mask, dst_idx, num_segments=n_nodes)
        agg = agg / jnp.maximum(deg[:, None], 1.0)

        # 2. Residual node update
        node_in = jnp.concatenate([h_node, agg], axis=-1)
        node_delta = nn.Dense(self.hidden_dim * 2, name="node_fc1")(node_in)
        node_delta = nn.silu(node_delta)
        node_delta = nn.Dense(self.hidden_dim, name="node_fc2")(node_delta)
        h_node_next = nn.LayerNorm(name="node_ln")(h_node + node_delta) * node_mask[:, None]

        # 3. Residual edge update with conjugate edge (R,i,j) <-> (-R,j,i) interaction
        h_src2 = h_node_next[src_idx]
        h_dst2 = h_node_next[dst_idx]
        h_rev = h_edge[rev_edge_idx]
        edge_in = jnp.concatenate([h_src2, h_dst2, h_edge, h_rev], axis=-1)
        edge_delta = nn.Dense(self.edge_dim, name="edge_fc1")(edge_in)
        edge_delta = nn.silu(edge_delta)
        edge_delta = nn.Dense(self.edge_dim, name="edge_fc2")(edge_delta)
        h_edge_next = nn.LayerNorm(name="edge_ln")(h_edge + edge_delta) * edge_mask[:, None]

        return h_node_next, h_edge_next


class BlockReadoutHead(nn.Module):
    """Decode edge embeddings + orbital angular momentum into Hermitized atomic blocks."""

    edge_dim: int
    max_orb: int
    n_comp: int
    orb_emb_dim: int = 16

    @nn.compact
    def __call__(
        self,
        h_edge: jnp.ndarray,
        orb_l: jnp.ndarray,
        src_idx: jnp.ndarray,
        dst_idx: jnp.ndarray,
        rev_edge_idx: jnp.ndarray,
        block_mask: jnp.ndarray,
        edge_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        E = h_edge.shape[0]
        O = self.max_orb
        C = self.n_comp

        # Direct edge -> block projection
        h = nn.Dense(self.edge_dim, name="readout_fc1")(h_edge)
        h = nn.silu(h)
        direct_blk = nn.Dense(O * O * C, name="readout_fc2")(h).reshape((E, O, O, C))

        # Orbital-type low-rank bilinear modulation using (orb_l[src], orb_l[dst])
        # Shift orb_l from {-1, 0, 1, 2, 3} -> {0, 1, 2, 3, 4}
        l_idx = jnp.clip(orb_l + 1, 0, 5)
        l_emb = nn.Embed(num_embeddings=6, features=self.orb_emb_dim, name="orb_l_embed")(l_idx)
        u_src = l_emb[src_idx]  # (E, O, D_o)
        u_dst = l_emb[dst_idx]  # (E, O, D_o)
        # Edge-conditioned bilinear core (E, D_o, C)
        core = nn.Dense(self.orb_emb_dim * C, name="orb_core")(h).reshape((E, self.orb_emb_dim, C))
        bilin = jnp.einsum("ead,edc,ebd->eabc", u_src, core, u_dst) / math.sqrt(float(self.orb_emb_dim))

        raw = direct_blk + 0.1 * bilin
        return enforce_block_hermiticity(raw, rev_edge_idx, block_mask, edge_mask)


class FeedbackCorrectionHead(nn.Module):
    """Route F correction head outputting Hermitized Delta_H from feedback signals."""

    feedback_dim: int
    max_orb: int
    n_comp: int

    @nn.compact
    def __call__(
        self,
        edge_feat: jnp.ndarray,
        rev_edge_idx: jnp.ndarray,
        block_mask: jnp.ndarray,
        edge_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        E = edge_feat.shape[0]
        h = nn.Dense(self.feedback_dim, name="fb_fc1")(edge_feat)
        h = nn.silu(h)
        h = nn.LayerNorm(name="fb_ln")(h)
        h = nn.Dense(self.feedback_dim, name="fb_fc2")(h)
        h = nn.silu(h)
        # Near-zero init on final projection so feedback starts as a clean residual perturbation
        raw = nn.Dense(
            self.max_orb * self.max_orb * self.n_comp,
            kernel_init=nn.initializers.normal(stddev=1e-3),
            bias_init=nn.initializers.zeros,
            name="fb_out",
        )(h).reshape((E, self.max_orb, self.max_orb, self.n_comp))
        return enforce_block_hermiticity(raw, rev_edge_idx, block_mask, edge_mask)


class AuxNodeOrbitalHead(nn.Module):
    """Route G auxiliary head predicting per-atom orbital occupations (N, max_orb)."""

    aux_dim: int
    max_orb: int

    @nn.compact
    def __call__(self, h_node: jnp.ndarray, orb_mask: jnp.ndarray) -> jnp.ndarray:
        h = nn.Dense(self.aux_dim, name="fc1")(h_node)
        h = nn.silu(h)
        h = nn.Dense(self.max_orb, name="fc2")(h)
        return h * orb_mask


class AuxDensityBlockHead(nn.Module):
    """Route G auxiliary head predicting real-space density matrix blocks (E, O, O, C)."""

    aux_dim: int
    max_orb: int
    n_comp: int

    @nn.compact
    def __call__(
        self,
        h_edge: jnp.ndarray,
        rev_edge_idx: jnp.ndarray,
        block_mask: jnp.ndarray,
        edge_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        E = h_edge.shape[0]
        h = nn.Dense(self.aux_dim, name="fc1")(h_edge)
        h = nn.silu(h)
        raw = nn.Dense(self.max_orb * self.max_orb * self.n_comp, name="fc2")(h).reshape(
            (E, self.max_orb, self.max_orb, self.n_comp)
        )
        return enforce_block_hermiticity(raw, rev_edge_idx, block_mask, edge_mask)


class HamiltonianNet(nn.Module):
    """Compact message-passing edge-block Hamiltonian network for Routes A/B/D/E/F/G."""

    config: HamiltonianNetConfig

    def setup(self) -> None:
        cfg = self.config
        cfg.validate()

        # Node & geometric edge encoders
        self.elem_embed = nn.Embed(num_embeddings=cfg.num_elements, features=cfg.hidden_dim)
        self.node_shell_fc1 = nn.Dense(cfg.hidden_dim)
        self.node_shell_fc2 = nn.Dense(cfg.hidden_dim)
        self.node_init_ln = nn.LayerNorm()

        self.edge_geom_fc1 = nn.Dense(cfg.edge_dim)
        self.edge_geom_fc2 = nn.Dense(cfg.edge_dim)
        self.edge_s_fc = nn.Dense(cfg.edge_dim)
        self.edge_init_ln = nn.LayerNorm()

        # HIVE trajectory conditioning layers (only active when mode == "hive")
        if cfg.mode == "hive":
            self.hive_time_fc1 = nn.Dense(cfg.edge_dim)
            self.hive_time_fc2 = nn.Dense(cfg.edge_dim)
            self.hive_state_fc1 = nn.Dense(cfg.edge_dim)
            self.hive_state_fc2 = nn.Dense(cfg.edge_dim)
            self.hive_film_scale = nn.Dense(cfg.edge_dim)
            self.hive_film_shift = nn.Dense(cfg.edge_dim)

        # Route E weight-sharing backbone: `n_unique_blocks` distinct MPBlocks repeated `n_repeats` times
        block_cls = nn.remat(MPBlock) if cfg.grad_checkpoint else MPBlock
        self.blocks = [
            block_cls(hidden_dim=cfg.hidden_dim, edge_dim=cfg.edge_dim, name=f"mp_block_{i}")
            for i in range(cfg.n_unique_blocks)
        ]

        # Primary Hamiltonian readout head (completely independent of Route G aux heads!)
        self.h_head = BlockReadoutHead(
            edge_dim=cfg.edge_dim,
            max_orb=cfg.max_orb,
            n_comp=cfg.n_comp,
            name="h_head",
        )

        # Route F feedback correction head
        if cfg.feedback_mode != "none":
            self.feedback_head = FeedbackCorrectionHead(
                feedback_dim=cfg.feedback_dim,
                max_orb=cfg.max_orb,
                n_comp=cfg.n_comp,
                name="feedback_head",
            )

        # Route G multi-task auxiliary heads — strictly prefixed `aux_` so `strip_aux_params`
        # removes them cleanly with zero impact on `h_head`!
        if cfg.aux_mode == "orbital_occ":
            self.aux_orbital_occ = AuxNodeOrbitalHead(aux_dim=cfg.aux_dim, max_orb=cfg.max_orb)
        elif cfg.aux_mode == "density_block":
            self.aux_density_block = AuxDensityBlockHead(
                aux_dim=cfg.aux_dim, max_orb=cfg.max_orb, n_comp=cfg.n_comp
            )
        elif cfg.aux_mode == "band_and_density":
            self.aux_orbital_occ = AuxNodeOrbitalHead(aux_dim=cfg.aux_dim, max_orb=cfg.max_orb)
            self.aux_density_block = AuxDensityBlockHead(
                aux_dim=cfg.aux_dim, max_orb=cfg.max_orb, n_comp=cfg.n_comp
            )
        elif cfg.aux_mode == "nonphys_matched_control":
            self.aux_nonphys_node = AuxNodeOrbitalHead(aux_dim=cfg.aux_dim, max_orb=cfg.max_orb)
            self.aux_nonphys_edge = AuxDensityBlockHead(
                aux_dim=cfg.aux_dim, max_orb=cfg.max_orb, n_comp=cfg.n_comp
            )

    def _encode_and_backbone(
        self,
        graph: Mapping[str, jnp.ndarray],
        *,
        X_t: jnp.ndarray | None = None,
        t: jnp.ndarray | float | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        cfg = self.config
        atom_z = jnp.clip(graph["atom_z"], 0, cfg.num_elements - 1)
        node_mask = graph["node_mask"]
        edge_mask = graph["edge_mask"]
        src_idx = graph["src_idx"]
        dst_idx = graph["dst_idx"]
        rev_edge_idx = graph["rev_edge_idx"]

        # Node initialization
        z_emb = self.elem_embed(atom_z)
        sh_emb = self.node_shell_fc2(nn.silu(self.node_shell_fc1(graph["node_shell_feats"])))
        h_node = self.node_init_ln(z_emb + sh_emb) * node_mask[:, None]

        # Edge initialization from geometry + overlap block
        geom_emb = self.edge_geom_fc2(nn.silu(self.edge_geom_fc1(graph["edge_geom_feats"])))
        s_flat = (graph["S_blocks"] * graph["block_mask"][..., None]).reshape((edge_mask.shape[0], -1))
        s_emb = self.edge_s_fc(s_flat)
        h_edge = self.edge_init_ln(geom_emb + 0.25 * s_emb) * edge_mask[:, None]

        # HIVE trajectory conditioning: condition on current state X_t and time t
        if cfg.mode == "hive":
            if X_t is None:
                X_t = jnp.zeros(
                    (edge_mask.shape[0], cfg.max_orb, cfg.max_orb, cfg.n_comp), dtype=jnp.float32
                )
            t_val = jnp.asarray(0.0 if t is None else t, dtype=jnp.float32)
            t_sin = _sinusoidal_time_embedding(t_val, cfg.edge_dim)
            t_emb = self.hive_time_fc2(nn.silu(self.hive_time_fc1(t_sin)))  # (edge_dim,)
            x_masked = X_t * graph["block_mask"][..., None]
            x_flat = x_masked.reshape((edge_mask.shape[0], -1))
            x_norm = jnp.sqrt(jnp.mean(x_flat * x_flat, axis=-1, keepdims=True) + 1e-8)
            x_in = jnp.concatenate([x_flat, x_norm], axis=-1)
            x_emb = self.hive_state_fc2(nn.silu(self.hive_state_fc1(x_in)))
            scale = 1.0 + 0.1 * jnp.tanh(self.hive_film_scale(t_emb[None, :]))
            shift = 0.1 * self.hive_film_shift(t_emb[None, :])
            h_edge = (h_edge * scale + shift + x_emb) * edge_mask[:, None]

        # Message-passing loops (Route E: n_unique_blocks repeated n_repeats times)
        for _ in range(cfg.n_repeats):
            for blk in self.blocks:
                h_node, h_edge = blk(
                    h_node, h_edge, src_idx, dst_idx, rev_edge_idx, node_mask, edge_mask
                )

        return h_node, h_edge

    def _apply_feedback(
        self,
        H_coarse: jnp.ndarray,
        h_node: jnp.ndarray,
        h_edge: jnp.ndarray,
        graph: Mapping[str, jnp.ndarray],
        feedback_atom_occ: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        cfg = self.config
        if cfg.feedback_mode == "none":
            return H_coarse

        src_idx = graph["src_idx"]
        dst_idx = graph["dst_idx"]
        rev_edge_idx = graph["rev_edge_idx"]
        block_mask = graph["block_mask"]
        edge_mask = graph["edge_mask"]
        E = edge_mask.shape[0]
        N = graph["node_mask"].shape[0]

        base_H = jax.lax.stop_gradient(H_coarse) if cfg.freeze_backbone_for_feedback else H_coarse

        if cfg.feedback_mode == "geom_residual":
            fb_in = jnp.concatenate(
                [
                    graph["edge_geom_feats"],
                    graph["node_shell_feats"][src_idx],
                    graph["node_shell_feats"][dst_idx],
                ],
                axis=-1,
            )
        elif cfg.feedback_mode == "hidden_feedback":
            hn_sg = jax.lax.stop_gradient(h_node)
            he_sg = jax.lax.stop_gradient(h_edge)
            hc_sg = jax.lax.stop_gradient(H_coarse)
            hc_abs = jnp.abs(hc_sg) * block_mask[..., None]
            hc_stats = jnp.stack(
                [
                    jnp.mean(hc_sg * block_mask[..., None], axis=(-3, -2, -1)),
                    jnp.sqrt(jnp.mean((hc_sg * block_mask[..., None]) ** 2, axis=(-3, -2, -1)) + 1e-8),
                    jnp.max(hc_abs, axis=(-3, -2, -1)),
                ],
                axis=-1,
            )
            fb_in = jnp.concatenate([hn_sg[src_idx], hn_sg[dst_idx], he_sg, hc_stats], axis=-1)
        elif cfg.feedback_mode in ("mulliken_occ", "shuffled_occ_control"):
            if feedback_atom_occ is None:
                occ = jnp.zeros((N,), dtype=jnp.float32)
            else:
                # Always stop-gradient on electronic occupation feedback (§4.F T21)
                occ = jax.lax.stop_gradient(jnp.asarray(feedback_atom_occ, dtype=jnp.float32))
            occ = occ * graph["node_mask"]
            # Edge-level occupation features: [occ_i, occ_j, occ_i - occ_j, occ_i + occ_j] + geometry
            occ_i = occ[src_idx]
            occ_j = occ[dst_idx]
            occ_feats = jnp.stack([occ_i, occ_j, occ_i - occ_j, occ_i + occ_j], axis=-1)
            fb_in = jnp.concatenate([graph["edge_geom_feats"], occ_feats], axis=-1)
        else:
            raise ValueError(f"Unsupported feedback_mode={cfg.feedback_mode!r}")

        delta_H = self.feedback_head(fb_in, rev_edge_idx, block_mask, edge_mask)
        return base_H + delta_H

    def __call__(
        self,
        graph: Mapping[str, jnp.ndarray],
        *,
        X_t: jnp.ndarray | None = None,
        t: jnp.ndarray | float | None = None,
        feedback_atom_occ: jnp.ndarray | None = None,
        return_aux: bool = False,
    ) -> jnp.ndarray | tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
        cfg = self.config
        h_node, h_edge = self._encode_and_backbone(graph, X_t=X_t, t=t)

        H_coarse = self.h_head(
            h_edge,
            graph["orb_l"],
            graph["src_idx"],
            graph["dst_idx"],
            graph["rev_edge_idx"],
            graph["block_mask"],
            graph["edge_mask"],
        )

        H_out = self._apply_feedback(
            H_coarse, h_node, h_edge, graph, feedback_atom_occ=feedback_atom_occ
        )

        if not return_aux:
            return H_out

        aux_outputs: dict[str, jnp.ndarray] = {}
        if cfg.aux_mode == "orbital_occ":
            aux_outputs["orbital_occ"] = self.aux_orbital_occ(h_node, graph["orb_mask"])
        elif cfg.aux_mode == "density_block":
            aux_outputs["density_block"] = self.aux_density_block(
                h_edge, graph["rev_edge_idx"], graph["block_mask"], graph["edge_mask"]
            )
        elif cfg.aux_mode == "band_and_density":
            aux_outputs["orbital_occ"] = self.aux_orbital_occ(h_node, graph["orb_mask"])
            aux_outputs["density_block"] = self.aux_density_block(
                h_edge, graph["rev_edge_idx"], graph["block_mask"], graph["edge_mask"]
            )
        elif cfg.aux_mode == "nonphys_matched_control":
            aux_outputs["nonphys_node"] = self.aux_nonphys_node(h_node, graph["orb_mask"])
            aux_outputs["nonphys_edge"] = self.aux_nonphys_edge(
                h_edge, graph["rev_edge_idx"], graph["block_mask"], graph["edge_mask"]
            )

        return H_out, aux_outputs


# ---------------------------------------------------------------------------
# Parameter counting, Route E equalization, and Route G stripping helpers
# ---------------------------------------------------------------------------


def count_parameters(params: Mapping[str, Any]) -> int:
    """Count total scalar parameters in a Flax parameter PyTree."""
    leaves = jax.tree_util.tree_leaves(params)
    return int(sum(int(np.asarray(x).size) for x in leaves))


def strip_aux_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of `params` with all Route G `aux_*` submodule subtrees removed.

    Guarantees `model.apply(strip_aux_params(params), graph, return_aux=False)` produces
    bit-identical Hamiltonian outputs to `model.apply(params, graph, return_aux=True)[0]`.
    """
    if "params" in params and isinstance(params["params"], Mapping):
        inner = {k: v for k, v in params["params"].items() if not str(k).startswith("aux_")}
        out = {k: v for k, v in params.items() if k != "params"}
        out["params"] = inner
        return out
    return {k: v for k, v in params.items() if not str(k).startswith("aux_")}


def _parse_route_e_spec(spec: str) -> tuple[int, int, bool]:
    """Parse Route E spec like `4x1`, `2x2`, `1x4`, `8x1`, `4x2`, `2x4`, `1x8`, or `2x2_wide`."""
    s = spec.strip().lower()
    wide = False
    if s.endswith("_wide") or s.endswith("_matched"):
        wide = True
        s = s.rsplit("_", 1)[0]
    parts = s.split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid Route E config {spec!r}; expected '<n_unique>x<n_repeats>[_wide]'")
    return int(parts[0]), int(parts[1]), wide


def _probe_param_count(cfg: HamiltonianNetConfig, geom_dim: int = 49) -> int:
    """Quickly determine exact parameter count using `jax.eval_shape` (zero GPU memory!)."""
    E, N, O, C = 2, 2, cfg.max_orb, cfg.n_comp
    dummy_graph = {
        "atom_z": jnp.zeros((N,), dtype=jnp.int32),
        "node_shell_feats": jnp.zeros((N, 5), dtype=jnp.float32),
        "node_mask": jnp.ones((N,), dtype=jnp.float32),
        "orb_mask": jnp.ones((N, O), dtype=jnp.float32),
        "orb_l": jnp.zeros((N, O), dtype=jnp.int32),
        "src_idx": jnp.zeros((E,), dtype=jnp.int32),
        "dst_idx": jnp.zeros((E,), dtype=jnp.int32),
        "rev_edge_idx": jnp.zeros((E,), dtype=jnp.int32),
        "edge_geom_feats": jnp.zeros((E, geom_dim), dtype=jnp.float32),
        "edge_s_summary": jnp.zeros((E, 6), dtype=jnp.float32),
        "edge_mask": jnp.ones((E,), dtype=jnp.float32),
        "is_self_edge": jnp.zeros((E,), dtype=jnp.float32),
        "block_mask": jnp.ones((E, O, O), dtype=jnp.float32),
        "S_blocks": jnp.zeros((E, O, O, C), dtype=jnp.float32),
    }
    model = HamiltonianNet(cfg)
    shapes = jax.eval_shape(
        lambda k: model.init(k, dummy_graph, return_aux=(cfg.aux_mode != "none")),
        jax.random.PRNGKey(0),
    )
    return int(sum(int(math.prod(leaf.shape)) for leaf in jax.tree_util.tree_leaves(shapes)))


def match_hidden_dim_for_params(
    target_params: int,
    base_cfg: HamiltonianNetConfig,
    *,
    geom_dim: int = 49,
    step: int = 4,
    min_dim: int = 16,
    max_dim: int = 1024,
) -> tuple[int, int]:
    """Binary-search `hidden_dim` (with `edge_dim = hidden_dim`) to match `target_params`."""
    lo, hi = int(min_dim), int(max_dim)
    best_dim = base_cfg.hidden_dim
    best_count = _probe_param_count(base_cfg, geom_dim=geom_dim)
    best_err = abs(best_count - target_params)

    # Coarse binary search on multiples of `step`
    lo_s, hi_s = max(1, lo // step), max(1, hi // step)
    while lo_s <= hi_s:
        mid_s = (lo_s + hi_s) // 2
        d = mid_s * step
        c_try = replace(base_cfg, hidden_dim=d, edge_dim=d)
        cnt = _probe_param_count(c_try, geom_dim=geom_dim)
        err = abs(cnt - target_params)
        if err < best_err:
            best_err = err
            best_dim = d
            best_count = cnt
        if cnt < target_params:
            lo_s = mid_s + 1
        elif cnt > target_params:
            hi_s = mid_s - 1
        else:
            break
    return best_dim, best_count


def make_route_e_config(
    spec: str,
    *,
    base_hidden_dim: int = 192,
    max_orb: int = 24,
    n_comp: int = 1,
    mode: str = "direct",
    match_params: bool = False,
    geom_dim: int = 49,
    **kwargs: Any,
) -> HamiltonianNetConfig:
    """Build Route E weight-sharing config (`4x1`, `2x2`, `1x4`, `8x1`, `4x2`, `2x4`, `1x8`).

    If `match_params=True` (or `spec` ends with `_wide`), widens `(hidden_dim, edge_dim)`
    so parameter count matches the unshared `Dx1` baseline at `base_hidden_dim`!
    """
    n_unique, n_repeats, wide_flag = _parse_route_e_spec(spec)
    total_depth = n_unique * n_repeats
    do_match = bool(match_params or wide_flag)

    cfg = HamiltonianNetConfig(
        hidden_dim=base_hidden_dim,
        edge_dim=base_hidden_dim,
        n_unique_blocks=n_unique,
        n_repeats=n_repeats,
        max_orb=max_orb,
        n_comp=n_comp,
        mode=mode,
        **kwargs,
    )
    if do_match and n_repeats > 1:
        unshared_ref = replace(cfg, n_unique_blocks=total_depth, n_repeats=1)
        target_params = _probe_param_count(unshared_ref, geom_dim=geom_dim)
        matched_dim, _ = match_hidden_dim_for_params(target_params, cfg, geom_dim=geom_dim)
        cfg = replace(cfg, hidden_dim=matched_dim, edge_dim=matched_dim)
    return cfg


# ---------------------------------------------------------------------------
# Exact HIVE-style Explicit Euler Inference (Independent K & Fixed-Grid Prefix)
# ---------------------------------------------------------------------------


def _masked_divergence_dm(
    q_steps: Sequence[jnp.ndarray],
    block_mask: jnp.ndarray,
    edge_mask: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute mean field `q_bar` and exact HIVE divergence `D_M` ([R1] Eq. 6-7).

    For K = 1, `q_steps[0] - q_bar == 0` identically, so `D_M == 0.0` strictly.
    """
    K = len(q_steps)
    stacked = jnp.stack(list(q_steps), axis=0)  # (K, E, O, O, C)
    q_bar = jnp.mean(stacked, axis=0)
    if K == 1:
        return q_bar, jnp.asarray(0.0, dtype=jnp.float32)

    mask = block_mask[..., None] * edge_mask[:, None, None, None]  # (E, O, O, 1)
    denom = jnp.maximum(jnp.sum(mask) * stacked.shape[-1], 1.0)
    diff = stacked - q_bar[None, ...]
    per_step_sq = jnp.sum((diff * diff) * mask[None, ...], axis=(-4, -3, -2, -1)) / denom
    dm_sq = jnp.mean(per_step_sq)
    return q_bar, jnp.sqrt(jnp.maximum(dm_sq, 0.0))


def hive_euler_inference(
    apply_fn: Callable[..., Any],
    params: Mapping[str, Any],
    graph: Mapping[str, jnp.ndarray],
    *,
    K: int,
    sigma_H: float = 2.0,
    q0_cached: jnp.ndarray | None = None,
) -> dict[str, Any]:
    """Independent K-step explicit Euler inference on grid t_j = j / K ([R1] Eq. 5-7).

    X_0 = 0;  q_j = f_theta(X_j, j/K);  X_{j+1} = X_j + q_j / K;  H_hat_K = sigma_H * mean(q_j).

    NOTE (§2.1): This runs an INDEPENDENT K-step trajectory reaching t=1.
    Do NOT confuse with fixed-grid prefix means (use `hive_fixed_grid_prefix_inference` for that!).
    """
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")

    block_mask = graph["block_mask"]
    edge_mask = graph["edge_mask"]
    E, O = block_mask.shape[0], block_mask.shape[1]
    C = int(graph["S_blocks"].shape[-1])

    X = jnp.zeros((E, O, O, C), dtype=jnp.float32)
    q_steps: list[jnp.ndarray] = []
    n_evals = 0

    for j in range(K):
        if j == 0 and q0_cached is not None:
            q_j = q0_cached
        else:
            t_j = jnp.asarray(float(j) / float(K), dtype=jnp.float32)
            q_j = apply_fn(params, graph, X_t=X, t=t_j, return_aux=False)
            n_evals += 1
        q_steps.append(q_j)
        X = X + q_j / float(K)

    q_bar, D_M = _masked_divergence_dm(q_steps, block_mask, edge_mask)
    H_pred = float(sigma_H) * q_bar
    return {
        "action": f"hive_K{K}",
        "K": int(K),
        "prefix_len": 0,
        "H_pred": H_pred,
        "q_mean": q_bar,
        "q0": q_steps[0],
        "q_steps": q_steps,
        "D_M": D_M,
        "n_field_evals": n_evals,
        "used_q0_cache": bool(q0_cached is not None),
    }


def hive_fixed_grid_prefix_inference(
    apply_fn: Callable[..., Any],
    params: Mapping[str, Any],
    graph: Mapping[str, jnp.ndarray],
    *,
    K_grid: int = 8,
    prefix_lens: Sequence[int] = (1, 2, 4, 8),
    sigma_H: float = 2.0,
) -> dict[int, dict[str, Any]]:
    """Fixed-grid K_grid (default 8) Euler trajectory with separate prefix-mean estimators (§2.1, §4.A).

    For prefix length `m <= K_grid`, returns:
      H_prefix_m = sigma_H * (1/m) * sum_{j=0}^{m-1} q_j
      D_M_prefix_m = sqrt( (1/m) * sum_{j=0}^{m-1} ||q_j - q_bar_{:m}||_M^2 )
    Labeled distinctly as `action = f"hive_K{K_grid}_prefix{m}"` with `prefix_len = m`.
    """
    if K_grid < 1:
        raise ValueError(f"K_grid must be >= 1, got {K_grid}")
    for m in prefix_lens:
        if not (1 <= int(m) <= K_grid):
            raise ValueError(f"prefix_len {m} must satisfy 1 <= m <= K_grid={K_grid}")

    full_res = hive_euler_inference(apply_fn, params, graph, K=K_grid, sigma_H=sigma_H)
    q_steps = full_res["q_steps"]
    block_mask = graph["block_mask"]
    edge_mask = graph["edge_mask"]

    results: dict[int, dict[str, Any]] = {}
    for m in prefix_lens:
        m_int = int(m)
        sub_steps = q_steps[:m_int]
        q_bar, D_M = _masked_divergence_dm(sub_steps, block_mask, edge_mask)
        results[m_int] = {
            "action": f"hive_K{K_grid}_prefix{m_int}",
            "K": int(K_grid),
            "prefix_len": m_int,
            "H_pred": float(sigma_H) * q_bar,
            "q_mean": q_bar,
            "D_M": D_M,
            "n_field_evals": m_int,
        }
    return results


# ---------------------------------------------------------------------------
# Route F: Smooth Mulliken Atomic Occupation & Shuffled Negative Control (§4.F)
# ---------------------------------------------------------------------------


def compute_mulliken_occupations_np(
    H_blocks: np.ndarray,
    sample: GraphSample,
    *,
    kpoints: np.ndarray | None = None,
    k_weights: np.ndarray | None = None,
    smearing_eV: float = 0.05,
) -> dict[str, Any]:
    """FP64 smooth Mulliken atomic occupation `n_a = sum_k w_k Re Tr_atom_a(D_k S_k)` (§4.F).

    Uses predicted `H_blocks`, true geometry overlap `S`, and known `sample.n_electrons`.
    Checks total electron count conservation `|sum_a n_a - n_electrons|`.
    """
    from deeph_metal.physics.spectral import (
        assemble_bloch_matrix,
        compute_overlap_inv_sqrt,
        fermi_dirac,
        generate_kmesh,
        orthogonalize_hamiltonian,
        solve_fermi_level,
    )
    from .graph_data import unpad_edge_blocks_to_H_R

    if kpoints is not None and k_weights is not None:
        kpts = np.asarray(kpoints, dtype=np.float64)
        weights = np.asarray(k_weights, dtype=np.float64).ravel()
        weights = weights / np.sum(weights)
    elif sample.spectral_cache is not None:
        kpts = np.asarray(sample.spectral_cache.kpoints, dtype=np.float64)
        weights = np.asarray(sample.spectral_cache.k_weights, dtype=np.float64).ravel()
        weights = weights / np.sum(weights)
    else:
        kpts, weights = generate_kmesh((2, 2, 2))

    H_R = unpad_edge_blocks_to_H_R(H_blocks, sample)
    S_R = unpad_edge_blocks_to_H_R(sample.S_blocks, sample)
    n_k = kpts.shape[0]
    n_ao = sample.n_ao

    S_k_list = np.empty((n_k, n_ao, n_ao), dtype=np.complex128)
    S_inv_half_list = np.empty((n_k, n_ao, n_ao), dtype=np.complex128)
    eps = np.empty((n_k, n_ao), dtype=np.float64)
    U_list = np.empty((n_k, n_ao, n_ao), dtype=np.complex128)

    for ik in range(n_k):
        S_k = assemble_bloch_matrix(S_R, kpts[ik], n_ao, enforce_hermitian=True)
        H_k = assemble_bloch_matrix(H_R, kpts[ik], n_ao, enforce_hermitian=True)
        _, S_inv_half, _ = compute_overlap_inv_sqrt(S_k)
        A_k = orthogonalize_hamiltonian(H_k, S_inv_half)
        ev, U = la.eigh(A_k)
        S_k_list[ik] = S_k
        S_inv_half_list[ik] = S_inv_half
        eps[ik] = ev
        U_list[ik] = U

    mu = solve_fermi_level(
        eps, weights, sample.n_electrons, smearing_eV=smearing_eV, spinful=sample.spinful
    )
    occ = fermi_dirac(eps - mu, smearing_eV)
    g_s = 1.0 if sample.spinful else 2.0

    orb_occ = np.zeros(n_ao, dtype=np.float64)
    for ik in range(n_k):
        C_k = S_inv_half_list[ik] @ U_list[ik]
        D_k = g_s * ((C_k * occ[ik][None, :]) @ C_k.conj().T)
        # Re[(D_k S_k)_{aa}] = Re[sum_b D_{ab} S_{ba}]
        ds_diag = np.real(np.sum(D_k * S_k_list[ik].T, axis=1))
        orb_occ += float(weights[ik]) * ds_diag

    N_pad = sample.node_mask.shape[0]
    atom_occ = np.zeros(N_pad, dtype=np.float32)
    starts = sample.ao_starts
    for a in range(sample.n_atoms):
        atom_occ[a] = float(np.sum(orb_occ[int(starts[a]) : int(starts[a + 1])]))

    total_e = float(np.sum(atom_occ[: sample.n_atoms]))
    e_residual = abs(total_e - float(sample.n_electrons))
    return {
        "atom_occ": atom_occ,
        "orbital_occ": orb_occ.astype(np.float32),
        "mu_eV": float(mu),
        "total_electrons": total_e,
        "target_electrons": float(sample.n_electrons),
        "electron_count_residual": float(e_residual),
    }


def compute_mulliken_occupations_jax(
    H_blocks: jnp.ndarray,
    sample: GraphSample,
    *,
    k_indices: jnp.ndarray | None = None,
    smearing_eV: float = 0.05,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Stop-gradient JAX Mulliken atomic occupation `Re Tr_atom(D S)` using cached S_k / S_inv_half.

    Returns `(atom_occ_padded (N_pad,), electron_count_residual)`.
    """
    if sample.spectral_cache is None:
        raise ValueError("compute_mulliken_occupations_jax requires sample.spectral_cache")
    cache = sample.spectral_cache

    H_sg = jax.lax.stop_gradient(H_blocks)
    if k_indices is not None:
        idx = jnp.asarray(k_indices, dtype=jnp.int32)
        kpts = jnp.asarray(cache.kpoints, dtype=jnp.float32)[idx]
        w = jnp.asarray(cache.k_weights, dtype=jnp.float32)[idx]
        S_k = jnp.asarray(cache.S_k, dtype=jnp.complex64)[idx]
        S_inv_half = jnp.asarray(cache.S_inv_half, dtype=jnp.complex64)[idx]
    else:
        kpts = jnp.asarray(cache.kpoints, dtype=jnp.float32)
        w = jnp.asarray(cache.k_weights, dtype=jnp.float32)
        S_k = jnp.asarray(cache.S_k, dtype=jnp.complex64)
        S_inv_half = jnp.asarray(cache.S_inv_half, dtype=jnp.complex64)

    w = w / jnp.maximum(jnp.sum(w), 1e-12)
    H_k = assemble_bloch_jax(H_sg, sample, kpts, enforce_hermitian=True)
    # Use Precision.HIGHEST on CUDA to avoid TF32 truncation of electron count conservation!
    hi = jax.lax.Precision.HIGHEST
    A_k = jnp.matmul(jnp.matmul(S_inv_half, H_k, precision=hi), S_inv_half, precision=hi)
    A_k = 0.5 * (A_k + jnp.swapaxes(jnp.conj(A_k), -1, -2))
    eps, U = jnp.linalg.eigh(A_k)
    mu = solve_fermi_level_jax(
        eps, w, sample.n_electrons, smearing_eV=smearing_eV, spinful=sample.spinful
    )
    occ = fermi_dirac_jax(eps - mu, smearing_eV)
    g_s = jnp.asarray(1.0 if sample.spinful else 2.0, dtype=jnp.float32)

    C_k = jnp.matmul(S_inv_half, U, precision=hi)  # (n_k, n_ao, n_ao)
    D_k = g_s * jnp.einsum(
        "kin,kn,kjn->kij", C_k, occ.astype(C_k.dtype), jnp.conj(C_k), precision=hi
    )
    # Re[(D_k S_k)_{aa}]
    ds_diag = jnp.real(jnp.einsum("kij,kji->ki", D_k, S_k, precision=hi))
    orb_occ = jnp.sum(w[:, None] * ds_diag, axis=0)  # (n_ao,)

    # Aggregate orbitals -> atoms
    ao_to_atom = np.zeros(sample.n_ao, dtype=np.int32)
    starts = sample.ao_starts
    for a in range(sample.n_atoms):
        ao_to_atom[int(starts[a]) : int(starts[a + 1])] = a
    N_pad = sample.node_mask.shape[0]
    atom_occ = jax.ops.segment_sum(orb_occ, jnp.asarray(ao_to_atom, dtype=jnp.int32), num_segments=N_pad)
    atom_occ = atom_occ * jnp.asarray(sample.node_mask, dtype=jnp.float32)
    e_residual = jnp.abs(jnp.sum(atom_occ) - jnp.asarray(sample.n_electrons, dtype=jnp.float32))
    return jax.lax.stop_gradient(atom_occ), jax.lax.stop_gradient(e_residual)


def shuffle_atom_occupations(
    atom_occ: jnp.ndarray,
    n_atoms: int,
    rng_key: jax.Array,
) -> jnp.ndarray:
    """Deterministically permute valid atomic occupations for Route F `shuffled_occ_control` (§4.F).

    Guaranteed non-identity permutation when `n_atoms >= 2` while conserving `sum(atom_occ)`!
    """
    N_pad = atom_occ.shape[0]
    if n_atoms < 2:
        return atom_occ
    perm = jax.random.permutation(rng_key, n_atoms)
    # If random permutation happens to equal identity, apply cyclic shift by 1
    ident = jnp.arange(n_atoms, dtype=perm.dtype)
    is_ident = jnp.all(perm == ident)
    cyclic = (ident + 1) % n_atoms
    perm = jnp.where(is_ident, cyclic, perm)
    full_idx = jnp.arange(N_pad, dtype=perm.dtype).at[:n_atoms].set(perm)
    return atom_occ[full_idx]
