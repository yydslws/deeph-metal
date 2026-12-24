"""Verified DeepH-pack inference TOML template builders (v1.4.3 and v1.2.6).

Both schemas were verified live via `deeph infer --dry-run`:
- v1.4.3 (`papp-gpu-bz`, `/small_file/home/deeph/work/muon-routing-ablation-20261213/envs/postfix/bin/deeph`):
  uses `[infer]`, `[data.dataloader]`, and `jax_memory_preallocate_percent`.
- v1.2.6 (`sczd420`, `/data/run01/sczd420/env/python_uv/deeph/bin/deeph`):
  uses `[process.infer]`, `[process.infer.dataloader]`, and boolean `jax_memory_preallocate`.

Always pass a dedicated symlinked `inputs_dir` with `storage_type = "memory"` when
running on subsets of shared datasets (e.g. MP-60k) to avoid RocksDict `.deepx-open.lock`
contention.
"""

from __future__ import annotations

import os
from pathlib import Path


def _toml_str(val: str) -> str:
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _toml_bool(val: bool) -> str:
    return "true" if val else "false"


def render_deeph_143_infer_toml(
    *,
    inputs_dir: str,
    outputs_dir: str,
    model_dir: str,
    dataset_name: str,
    note: str = "deeph_metal_infer_143",
    device: str = "gpu*1",
    float_type: str = "fp32",
    random_seed: int = 0,
    jax_memory_preallocate_percent: int = 70,
    data_dir_depth: int = 0,
    graph_type: str = "S",
    storage_type: str = "memory",
    parallel_num: int = 1,
    batch_size: int = 1,
    edge_budget: int = 15000,
    budget_structure_num: int = 16,
    multi_way_jit_num: int = 1,
    load_model_type: str = "best",
    standardize_gauge: bool = True,
    target_symmetrize: bool = True,
) -> str:
    """Render a validated DeepH-pack 1.4.3 inference TOML config."""
    return "\n".join(
        [
            "[system]",
            f"note = {_toml_str(note)}",
            f"device = {_toml_str(device)}",
            f"float_type = {_toml_str(float_type)}",
            f"random_seed = {int(random_seed)}",
            'log_level = "info"',
            f"jax_memory_preallocate_percent = {int(jax_memory_preallocate_percent)}",
            "",
            "[data]",
            f"inputs_dir = {_toml_str(inputs_dir)}",
            f"outputs_dir = {_toml_str(outputs_dir)}",
            "",
            "[data.dft]",
            f"data_dir_depth = {int(data_dir_depth)}",
            "validation_check = false",
            "",
            "[data.graph]",
            f"dataset_name = {_toml_str(dataset_name)}",
            f"graph_type = {_toml_str(graph_type)}",
            f"storage_type = {_toml_str(storage_type)}",
            f"parallel_num = {int(parallel_num)}",
            "only_save_graph = false",
            "",
            "[data.dataloader]",
            'sampler_type = "by_edge"',
            f"batch_size = {int(batch_size)}",
            f"edge_budget = {int(edge_budget)}",
            f"budget_structure_num = {int(budget_structure_num)}",
            f"multi_way_jit_num = {int(multi_way_jit_num)}",
            "num_workers = 0",
            "buffer_size = 2",
            "",
            "[model]",
            f"model_dir = {_toml_str(model_dir)}",
            f"load_model_type = {_toml_str(load_model_type)}",
            "",
            "[infer]",
            'strategy = "standard"',
            'output_into = "to_output"',
            f"standardize_gauge = {_toml_bool(standardize_gauge)}",
            f"target_symmetrize = {_toml_bool(target_symmetrize)}",
            "",
        ]
    )


def render_deeph_126_infer_toml(
    *,
    inputs_dir: str,
    outputs_dir: str,
    model_dir: str,
    dataset_name: str,
    note: str = "deeph_metal_infer_126",
    device: str = "gpu*1",
    float_type: str = "fp32",
    random_seed: int = 0,
    jax_memory_preallocate: bool = False,
    data_dir_depth: int = 0,
    graph_type: str = "S",
    storage_type: str = "memory",
    parallel_num: int = 1,
    batch_size: int = 1,
    multi_way_jit_num: int = 1,
    load_model_type: str = "best",
    standardize_gauge: bool = True,
    target_symmetrize: bool = True,
) -> str:
    """Render a validated DeepH-pack 1.2.6 inference TOML config."""
    return "\n".join(
        [
            "[system]",
            f"note = {_toml_str(note)}",
            f"device = {_toml_str(device)}",
            f"float_type = {_toml_str(float_type)}",
            f"random_seed = {int(random_seed)}",
            'log_level = "info"',
            f"jax_memory_preallocate = {_toml_bool(jax_memory_preallocate)}",
            "",
            "[data]",
            f"inputs_dir = {_toml_str(inputs_dir)}",
            f"outputs_dir = {_toml_str(outputs_dir)}",
            "",
            "[data.dft]",
            f"data_dir_depth = {int(data_dir_depth)}",
            "validation_check = false",
            "",
            "[data.graph]",
            f"dataset_name = {_toml_str(dataset_name)}",
            f"graph_type = {_toml_str(graph_type)}",
            f"storage_type = {_toml_str(storage_type)}",
            f"parallel_num = {int(parallel_num)}",
            "only_save_graph = false",
            "",
            "[model]",
            f"model_dir = {_toml_str(model_dir)}",
            f"load_model_type = {_toml_str(load_model_type)}",
            "",
            "[process.infer]",
            'output_type = "h5"',
            'output_into = "to_output"',
            f"target_symmetrize = {_toml_bool(target_symmetrize)}",
            f"multi_way_jit_num = {int(multi_way_jit_num)}",
            f"standardize_gauge = {_toml_bool(standardize_gauge)}",
            "",
            "[process.infer.dataloader]",
            f"batch_size = {int(batch_size)}",
            "",
        ]
    )


def write_infer_toml(
    out_path: str | os.PathLike[str],
    *,
    deeph_version: str,
    **kwargs: object,
) -> Path:
    """Write a DeepH-pack infer.toml matching the specified version ('1.4.3' or '1.2.6')."""
    if deeph_version.startswith("1.4"):
        content = render_deeph_143_infer_toml(**kwargs)  # type: ignore[arg-type]
    elif deeph_version.startswith("1.2") or deeph_version.startswith("1.3"):
        content = render_deeph_126_infer_toml(**kwargs)  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unsupported deeph_version={deeph_version!r}; expected '1.4.x' or '1.2.x'")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
