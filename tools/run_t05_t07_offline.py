#!/usr/bin/env python3
"""End-to-end offline inference, evaluation, and T05/T06/T07/T11 analysis driver.

Supports sharded execution across multi-host RTX 5090 (`papp-gpu-bz`, DeepH-pack 1.4.3)
and RTX 4090 (`sczd420`, DeepH-pack 1.2.6) workers via `--shard-index i --num-shards M`.

Stages (`--stage`):
  - `infer`   : Symlinks shard structures (`storage_type="memory"`), checks GPU health
                (guarding against `qdd10nb24a01g1` GPU1 `0000:27:00.0`), renders DeepH-pack
                1.4.3 / 1.2.6 TOML via `deeph_metal.data.infer_templates`, and runs `deeph infer`.
  - `eval`    : Evaluates paired `(ref_dir, pred_dir)` via `deeph_metal.physics.evaluator`
                using verified OpenMX valence electron counts from `manifest.csv` and writes
                shard `results.csv` (exact §6.3 schema) + `details.json`.
  - `analyze` : Merges shard `results.csv` files into `reports/results.csv`, runs T06
                counterexamples & mechanism regression, T07/T09 4-cell replay + exact oracle
                upper bound + fixed-mix envelope + §4.A gate, T11/Route C grouped cross-fit +
                ablation + selective risk-coverage + 2000-resample parent-grouped bootstrap,
                generates §6.3 Figures 1–6, and writes `reports/t05_t07_summary.md`.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

# Allow running directly as `python tools/run_t05_t07_offline.py` from repo root
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deeph_metal.data.infer_templates import write_infer_toml
from deeph_metal.data.manifest import load_split_ids
from deeph_metal.experiments.t06_sensitivity import extract_counterexamples, fit_mechanism_regression
from deeph_metal.experiments.t07_replay import evaluate_route_a_gate, pair_results_rows
from deeph_metal.experiments.t11_routing import (
    calibrate_selective_threshold,
    evaluate_selective_policy,
    parent_grouped_paired_bootstrap,
    run_feature_ablation,
)
from deeph_metal.physics.evaluator import (
    RESULTS_CSV_COLUMNS,
    EvaluationConfig,
    EvaluationMetadata,
    evaluate_pair,
    write_results_csv,
)

# Known faulted PCI bus ID on papp-gpu-bz qdd10nb24a01g1 GPU1 (exit 86 triggers clean transient retry)
BLACKLISTED_PCI_BUS_IDS: frozenset[str] = frozenset({"0000:27:00.0", "00000000:27:00.0"})
GPU_FAULT_EXIT_CODE = 86


def _safe_dir_name(structure_id: str) -> str:
    return structure_id.replace("/", "__").replace("\\", "__").strip()


def _load_manifest_rows(manifest_csv: Path) -> dict[str, dict[str, str]]:
    with manifest_csv.open("r", encoding="utf-8", newline="") as f:
        return {str(r["structure_id"]): dict(r) for r in csv.DictReader(f)}


def select_shard_structures(
    manifest_csv: str | Path,
    split_json: str | Path,
    *,
    splits: Sequence[str],
    shard_index: int = 0,
    num_shards: int = 1,
    limit: int | None = None,
    allow_locked_test: bool = False,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Load permitted structures for requested split(s) with strict locked_test guard and round-robin sharding."""
    m_path = Path(manifest_csv)
    s_path = Path(split_json)
    split_doc = json.loads(s_path.read_text(encoding="utf-8"))
    rows_by_id = _load_manifest_rows(m_path)

    selected_ids: list[str] = []
    seen: set[str] = set()
    dev_subgroups = split_doc.get("dev_subgroups", {})

    for sp_name in splits:
        sp = sp_name.strip()
        if not sp:
            continue
        if sp == "locked_test":
            # Enforce manifest.py's PermissionError guard strictly unless split.json itself is unlocked
            if split_doc.get("locked_test", True) or not allow_locked_test:
                load_split_ids(s_path, "locked_test", allow_locked_test=False)
                raise PermissionError(
                    "Refusing to access locked_test without unlocked split.json AND explicit --allow-locked-test flag."
                )
            ids = load_split_ids(s_path, "locked_test", allow_locked_test=True)
        elif sp in dev_subgroups:
            ids = [str(x) for x in dev_subgroups[sp]]
        else:
            ids = load_split_ids(s_path, sp, allow_locked_test=False)

        for sid in ids:
            if sid not in seen:
                seen.add(sid)
                selected_ids.append(sid)

    if limit is not None and limit > 0:
        selected_ids = selected_ids[: int(limit)]

    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"Invalid shard spec: shard_index={shard_index}, num_shards={num_shards}")

    sharded_ids = [sid for idx, sid in enumerate(selected_ids) if idx % num_shards == shard_index]
    shard_rows: list[dict[str, str]] = []
    for sid in sharded_ids:
        if sid not in rows_by_id:
            raise KeyError(f"structure_id {sid!r} in split.json missing from {m_path}")
        shard_rows.append(rows_by_id[sid])

    meta = {
        "manifest_csv": str(m_path),
        "split_json": str(s_path),
        "split_hash": split_doc.get("split_hash", ""),
        "requested_splits": list(splits),
        "total_selected": len(selected_ids),
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "shard_count": len(shard_rows),
    }
    return shard_rows, meta


def check_gpu_health() -> dict[str, Any]:
    """Query `nvidia-smi` for visible GPU UUID, PCI bus ID, and VRAM; flag faulted `a01g1` GPU1."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,pci.bus_id,name,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except FileNotFoundError:
        return {"healthy": True, "gpu_available": False, "gpu_uuid": "cpu", "reason": "nvidia-smi not found"}
    except Exception as exc:
        return {"healthy": False, "gpu_available": False, "gpu_uuid": "", "reason": f"nvidia-smi error: {exc}"}

    combined = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0 or "Unable to determine the device handle" in combined or "Unknown Error" in combined:
        return {
            "healthy": False,
            "gpu_available": False,
            "gpu_uuid": "",
            "reason": f"faulted_gpu_detected (rc={proc.returncode}): {combined.strip()[:240]}",
        }

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 6:
            continue
        pci = parts[2].lower()
        if pci in {p.lower() for p in BLACKLISTED_PCI_BUS_IDS}:
            return {
                "healthy": False,
                "gpu_available": True,
                "gpu_uuid": parts[1],
                "pci_bus_id": parts[2],
                "reason": f"blacklisted_faulty_gpu_pci={parts[2]}",
            }
        gpus.append(
            {
                "index": parts[0],
                "uuid": parts[1],
                "pci_bus_id": parts[2],
                "name": parts[3],
                "memory_used_mib": float(parts[4]),
                "memory_total_mib": float(parts[5]),
            }
        )

    if not gpus:
        return {"healthy": False, "gpu_available": False, "gpu_uuid": "", "reason": "no_visible_gpus"}
    return {
        "healthy": True,
        "gpu_available": True,
        "gpu_uuid": gpus[0]["uuid"],
        "gpus": gpus,
    }


def _create_shard_symlinks(
    shard_rows: Sequence[Mapping[str, str]],
    dft_root: Path,
    symlink_inputs_dir: Path,
) -> list[dict[str, str]]:
    """Create isolated per-shard symlinked `inputs/dft/<safe_id>` directory (zero raw copies, zero DB locks)."""
    symlink_inputs_dir.mkdir(parents=True, exist_ok=True)
    mapping: list[dict[str, str]] = []
    for row in shard_rows:
        sid = str(row["structure_id"])
        rel = str(row.get("source_relpath") or sid)
        src_dir = dft_root / rel
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Source DFT directory not found: {src_dir}")
        safe_name = _safe_dir_name(sid)
        dst_dir = symlink_inputs_dir / safe_name
        if dst_dir.is_symlink() or dst_dir.exists():
            if dst_dir.is_symlink():
                dst_dir.unlink()
        if not dst_dir.exists():
            dst_dir.symlink_to(src_dir.resolve())
        mapping.append(
            {
                "structure_id": sid,
                "safe_name": safe_name,
                "ref_dir": str(src_dir.resolve()),
                "symlink_dir": str(dst_dir),
            }
        )
    return mapping


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def run_stage_infer(args: argparse.Namespace) -> int:
    shard_rows, shard_meta = select_shard_structures(
        args.manifest_csv,
        args.split_json,
        splits=[s.strip() for s in args.splits.split(",") if s.strip()],
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        limit=args.limit,
        allow_locked_test=args.allow_locked_test,
    )
    if not shard_rows:
        print(f"Shard {args.shard_index}/{args.num_shards}: 0 structures assigned; nothing to infer.")
        return 0

    gpu_info: dict[str, Any] = {"healthy": True, "gpu_uuid": "dry-run"}
    if not args.dry_run and not args.cpu_only:
        gpu_info = check_gpu_health()
        if not gpu_info["healthy"]:
            print(f"[GPU-PRECHECK-FAIL] {gpu_info['reason']}", file=sys.stderr)
            return GPU_FAULT_EXIT_CODE

    work_dir = Path(args.work_dir)
    shard_tag = f"{args.action}_K{args.K}_s{args.seed}_shard{args.shard_index:02d}of{args.num_shards:02d}"
    shard_dir = work_dir / shard_tag
    inputs_root = shard_dir / "inputs"
    inputs_dft_dir = inputs_root / "dft"
    outputs_dir = shard_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    mapping = _create_shard_symlinks(shard_rows, Path(args.dft_root), inputs_dft_dir)
    if args.version == "1.0.6":
        # deeph-1.0.6 uses standalone `deeph-infer <toml>` without `standardize_gauge`
        toml_text = "\n".join(
            [
                "[system]",
                f'note = "deeph_metal_{shard_tag}"',
                f'device = "{"cpu*1" if args.cpu_only else "gpu*1"}"',
                'float_type = "fp32"',
                f"random_seed = {int(args.seed)}",
                'log_level = "info"',
                "jax_memory_preallocate = false",
                "",
                "[data]",
                f'inputs_dir = "{inputs_root.resolve()}"',
                f'outputs_dir = "{outputs_dir.resolve()}"',
                "",
                "[data.dft]",
                "data_dir_depth = 0",
                "validation_check = false",
                "",
                "[data.graph]",
                f'dataset_name = "dhm_{shard_tag}"',
                'graph_type = "S"',
                'storage_type = "memory"',
                "parallel_num = 1",
                "only_save_graph = false",
                "",
                "[model]",
                f'model_dir = "{Path(args.checkpoint).resolve()}"',
                f'load_model_type = "{args.load_model_type}"',
                "load_model_epoch = -1",
                "",
                "[process.infer]",
                'output_type = "h5"',
                'output_into = "to_output"',
                "target_symmetrize = true",
                "multi_way_jit_num = 1",
                "",
                "[process.infer.dataloader]",
                f"batch_size = {int(args.batch_size)}",
                "",
            ]
        )
        toml_path = shard_dir / "infer.toml"
        toml_path.write_text(toml_text, encoding="utf-8")
    else:
        toml_path = write_infer_toml(
            shard_dir / "infer.toml",
            deeph_version=args.version,
            inputs_dir=str(inputs_root.resolve()),
            outputs_dir=str(outputs_dir.resolve()),
            model_dir=str(Path(args.checkpoint).resolve()),
            dataset_name=f"dhm_{shard_tag}",
            note=f"deeph_metal_{shard_tag}",
            device="cpu*1" if args.cpu_only else "gpu*1",
            random_seed=args.seed,
            data_dir_depth=0,
            storage_type="memory",
            batch_size=args.batch_size,
            load_model_type=args.load_model_type,
            standardize_gauge=True,
            target_symmetrize=True,
        )

    cmd = [args.deeph_bin, "infer"]
    if args.version == "1.0.6" or Path(args.deeph_bin).name == "deeph-infer":
        cmd = [args.deeph_bin]
    if args.dry_run and args.version != "1.0.6":
        cmd.append("--dry-run")
    cmd.append(str(toml_path))

    t0 = time.perf_counter()
    if args.skip_exec:
        rc = 0
        stdout, stderr = "[skip-exec] TOML rendered only", ""
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        rc = int(proc.returncode)
        stdout, stderr = proc.stdout, proc.stderr
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)

    peak_gib = 0.0
    if not args.dry_run and not args.cpu_only:
        post_gpu = check_gpu_health()
        if post_gpu.get("gpus"):
            peak_gib = float(post_gpu["gpus"][0]["memory_used_mib"] / 1024.0)

    record = {
        "stage": "infer",
        "action": args.action,
        "K": int(args.K),
        "seed": int(args.seed),
        "checkpoint": str(args.checkpoint),
        "model_hash": args.model_hash or _short_hash(str(Path(args.checkpoint).resolve())),
        "deeph_version": args.version,
        "dry_run": bool(args.dry_run),
        "returncode": rc,
        "gpu_uuid": gpu_info.get("gpu_uuid", ""),
        "total_infer_ms": elapsed_ms,
        "mean_model_ms_per_structure": elapsed_ms / max(len(mapping), 1),
        "peak_GiB": peak_gib,
        "toml_path": str(toml_path),
        "outputs_dir": str(outputs_dir.resolve()),
        "shard_meta": shard_meta,
        "mapping": mapping,
    }
    meta_out = shard_dir / "infer_meta.json"
    meta_out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (shard_dir / "infer_stdout.log").write_text(stdout, encoding="utf-8")
    (shard_dir / "infer_stderr.log").write_text(stderr, encoding="utf-8")

    print(
        f"[infer] {shard_tag}: rc={rc}, n={len(mapping)}, elapsed={elapsed_ms:.1f} ms "
        f"({record['mean_model_ms_per_structure']:.1f} ms/struct), gpu={record['gpu_uuid']} -> {meta_out}"
    )
    return rc


def _locate_pred_dir_and_file(pred_root: Path, structure_id: str, safe_name: str) -> tuple[Path | None, str | None]:
    """Locate predicted DeepH directory & Hamiltonian file inside DeepH-pack infer output layout."""
    candidates_dirs = [
        pred_root / safe_name,
        pred_root / "dft" / safe_name,
        pred_root / "outputs" / safe_name,
        pred_root / "predict" / safe_name,
        pred_root / structure_id,
        pred_root / "dft" / structure_id,
    ]
    h_names = ("hamiltonian.h5", "hamiltonian_pred.h5", "hamiltonians_pred.h5", "hamiltonians.h5", "hamiltonian.npz")
    for cand in candidates_dirs:
        if cand.is_dir():
            for hn in h_names:
                if (cand / hn).is_file():
                    return cand, hn
    # Fallback recursive search by folder basename
    base = structure_id.split("/")[-1]
    for p in pred_root.rglob("hamiltonian*.h5"):
        if p.parent.name in {safe_name, base}:
            return p.parent, p.name
    return None, None


def run_stage_eval(args: argparse.Namespace) -> int:
    shard_rows, shard_meta = select_shard_structures(
        args.manifest_csv,
        args.split_json,
        splits=[s.strip() for s in args.splits.split(",") if s.strip()],
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        limit=args.limit,
        allow_locked_test=args.allow_locked_test,
    )
    dft_root = Path(args.dft_root)
    pred_root = Path(args.pred_root)

    # Optionally load infer_meta.json to propagate measured model_ms & model_hash
    infer_model_ms = float(args.model_ms)
    model_hash = args.model_hash
    if args.infer_meta and Path(args.infer_meta).is_file():
        im = json.loads(Path(args.infer_meta).read_text(encoding="utf-8"))
        if infer_model_ms <= 0.0:
            infer_model_ms = float(im.get("mean_model_ms_per_structure", 0.0))
        if not model_hash:
            model_hash = str(im.get("model_hash", ""))

    base_cfg = EvaluationConfig(
        kmesh=(int(args.kmesh[0]), int(args.kmesh[1]), int(args.kmesh[2])),
        smearing_eV=float(args.smearing),
        window_eV=float(args.window),
        tolerance_meV=float(args.tolerance_mev),
        hermitian_tol=None if args.hermitian_tol < 0 else float(args.hermitian_tol),
        symmetrize=bool(args.symmetrize),
    )

    rows_out: list[dict[str, Any]] = []
    details_out: dict[str, Any] = {}

    for mrow in shard_rows:
        sid = str(mrow["structure_id"])
        rel = str(mrow.get("source_relpath") or sid)
        ref_dir = dft_root / rel
        safe_name = _safe_dir_name(sid)

        ne_raw = str(mrow.get("n_electrons", "")).strip()
        n_elec = float(ne_raw) if ne_raw else None

        meta = EvaluationMetadata(
            structure_id=sid,
            parent_id=str(mrow.get("parent_id") or sid),
            split=str(mrow.get("split") or args.splits),
            material=str(mrow.get("material") or mrow.get("formula") or "unknown"),
            domain=str(args.domain or mrow.get("metal_class") or "unknown"),
            model_hash=model_hash,
            seed=int(args.seed),
            action=args.action,
            K=int(args.K),
            prefix_len=int(args.prefix_len),
            model_ms=infer_model_ms,
        )

        pred_dir, pred_h_file = _locate_pred_dir_and_file(pred_root, sid, safe_name)
        if pred_dir is None:
            # Never drop failed/missing structures (§6.3)
            fail_row = {col: "" for col in RESULTS_CSV_COLUMNS}
            fail_row.update(
                {
                    "structure_id": meta.structure_id,
                    "parent_id": meta.parent_id,
                    "split": meta.split,
                    "material": meta.material,
                    "domain": meta.domain,
                    "model_hash": meta.model_hash,
                    "seed": meta.seed,
                    "action": meta.action,
                    "K": meta.K,
                    "prefix_len": meta.prefix_len,
                    "n_orb": int(float(mrow.get("orbits_quantity") or 0)),
                    "kmesh": f"{base_cfg.kmesh[0]}x{base_cfg.kmesh[1]}x{base_cfg.kmesh[2]}",
                    "smearing_eV": base_cfg.smearing_eV,
                    "accept": False,
                    "fallback": True,
                    "failure_reason": f"missing_prediction_dir: not found for {sid} under {pred_root}",
                }
            )
            rows_out.append(fail_row)
            continue

        cfg = EvaluationConfig(**{**base_cfg.__dict__, "n_electrons_override": n_elec})
        # If pred_dir only contains hamiltonian*.h5 (DeepH-pack output_into="to_output"), symlink/copy POSCAR & info.json metadata view via ref_dir!
        has_struct_meta = (pred_dir / "POSCAR").is_file() or (pred_dir / "orbital_types.dat").is_file()
        if has_struct_meta:
            res = evaluate_pair(ref_dir, pred_dir, pred_h_file=pred_h_file, config=cfg, meta=meta)
        else:
            # Read ref_dir metadata with pred_h_file absolute path directly
            res = evaluate_pair(
                ref_dir,
                ref_dir,
                pred_h_file=str((pred_dir / pred_h_file).resolve()) if pred_h_file else None,
                config=cfg,
                meta=meta,
            )
        rows_out.append(res.row)
        key = f"{meta.structure_id}__{meta.action}__K{meta.K}__s{meta.seed}"
        details_out[key] = {
            "row": res.row,
            "details": res.details,
            "n_atoms": int(float(mrow.get("atoms_quantity") or 0)),
        }

    out_csv = Path(args.out_csv)
    write_results_csv(rows_out, out_csv)
    out_json = Path(args.out_json) if args.out_json else out_csv.with_suffix(".details.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"shard_meta": shard_meta, "entries": details_out}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    n_ok = sum(1 for r in rows_out if not str(r.get("failure_reason", "")).strip())
    print(f"[eval] Evaluated {len(rows_out)} structures ({n_ok} ok, {len(rows_out)-n_ok} failed) -> {out_csv}")
    return 0


def _merge_csvs(paths: Sequence[Path]) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    for p in paths:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                merged.append(dict(r))
    return merged


def _merge_details_jsons(paths: Sequence[Path]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for p in paths:
        if not p.is_file():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        entries = doc.get("entries", doc) if isinstance(doc, Mapping) else {}
        if isinstance(entries, Mapping):
            merged.update(entries)
    return merged


def _render_summary_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# T05–T07 / Route A & C Offline Evaluation Summary",
        "",
        f"- **Merged rows**: `{summary['n_rows']}` (`{summary['n_ok']}` valid, `{summary['n_failed']}` failed — zero silently dropped)",
        f"- **Primary spectral metric mode**: `{summary.get('metric_mode', 'E_W_meV')}`",
        f"- **Tolerance**: `{summary['tolerance_meV']:g} meV`",
        f"- **Merged CSV**: `{summary['merged_csv']}`",
        "",
    ]
    gapped = summary.get("gapped_summary", {})
    if isinstance(gapped, Mapping) and gapped:
        lines.extend(
            [
                "## 0. Gapped Semiconductor Band-Edge Summary (§3.3)",
                "",
                "| Action | n | Mean H-MAE aligned (meV) | Mean VBM err (meV) | Mean CBM err (meV) | Mean Band-Gap err (meV) | Mean Max-Edge err (meV) | Mean Full-Band MAE (meV) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for act_k, st in gapped.items():
            lines.append(
                f"| `{act_k}` | {st['n']} | {st['mean_H_MAE_aligned_meV']:.3f} | "
                f"{st['mean_vbm_error_meV']:.3f} | {st['mean_cbm_error_meV']:.3f} | "
                f"{st['mean_band_gap_error_meV']:.3f} | {st['mean_band_edge_max_error_meV']:.3f} | "
                f"{st['mean_full_band_mae_meV']:.3f} |"
            )
        lines.append("")
    lines.append("## 1. T06 Counterexamples & Mechanism Regression")
    ce = summary["t06_counterexamples"]
    lines.append(
        f"- Valid rows: `{ce['n_valid']}`, Low-H-MAE threshold: `{ce['low_hmae_threshold_meV']:.3f} meV`, "
        f"Spearman(H-MAE, E_W): `{ce['spearman_hmae_ew']:.3f}`"
    )
    lines.append(
        f"- Counterexamples (low H-MAE & E_W > tol): `{ce.get('n_counterexamples', 0)}` "
        f"(well-conditioned S: `{ce.get('n_well_conditioned_counterexamples', 0)}`, "
        f"ill-conditioned S: `{ce.get('n_ill_conditioned_counterexamples', 0)}`)"
    )
    reg = summary["t06_regression"]
    lines.append(f"- Mechanism OLS status: `{reg['status']}` (`n={reg['n_samples']}`, `R^2={reg.get('r2', float('nan')):.3f}`)")
    lines.append("")
    lines.append("## 2. T07 / T09 Upgrade Replay & Route A Gate (§4.A)")
    gate = summary["t07_route_a_gate"]
    fc = gate["four_cell"]
    c = fc["counts"]
    lines.append(
        f"- Paired structures (`{summary['action_a']}` -> `{summary['action_b']}`): `n={fc['n']}`"
    )
    lines.append(
        f"- 4-cell counts: **fixable={c['fixable']}**, **unfixable={c['unfixable']}**, "
        f"**harmed={c['harmed']}**, **already_ok={c['already_ok']}**"
    )
    lines.append(
        f"- `r_a={fc['r_a']:.3f}`, `r_b={fc['r_b']:.3f}`, `p_fix - p_harm={fc['net_prob_gain']:+.3f}`, "
        f"mean continuous gain `E_a - E_b = {fc['mean_continuous_gain_meV']:+.3f} meV`"
    )
    lines.append(f"- **Route A Gate**: `{'PASS' if gate['passed'] else 'FAIL'}` — `{gate['reason']}`")
    lines.append("")
    lines.append("## 3. T11 / Route C Routing, Calibration & Parent-Grouped Bootstrap (§6.2)")
    t11 = summary["t11_routing"]
    lines.append(f"- Status: `{t11['status']}`")
    if t11.get("bootstrap"):
        b = t11["bootstrap"]
        lines.append(
            f"- Paired parent-grouped bootstrap (`E_a - E_b`, 2000 resamples, `n_groups={b['n_groups']}`): "
            f"`{b['point_estimate']:+.3f} meV` (95% CI `[{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]`, "
            f"`exploratory_only={b['exploratory_only']}`)"
        )
    if t11.get("selective_calibration"):
        sc = t11["selective_calibration"]
        ev = sc["eval_metrics"]
        lines.append(
            f"- Independent calibration (`target_risk={sc['calibration']['target_risk']:.2%}`): "
            f"coverage=`{ev['coverage']:.3f}`, selective_risk=`{ev['selective_risk']:.3f}`, "
            f"one-sided 95% UB=`{ev['binomial_upper_bound']:.3f}` "
            f"(group UB=`{ev.get('group_binomial_upper_bound', float('nan')):.3f}`)"
        )
    lines.append("")
    lines.append("## 4. §6.3 Figures Manifest")
    figs = summary.get("figures", {})
    if isinstance(figs, Mapping) and "figures" in figs:
        for name, finfo in figs["figures"].items():
            lines.append(f"- `{name}`: `{finfo['status']}` ({finfo.get('reason', 'ok')})")
    else:
        lines.append(f"- Figures status: `{figs.get('status', 'not_generated')}` ({figs.get('reason', '')})")
    return "\n".join(lines) + "\n"


def run_stage_analyze(args: argparse.Namespace) -> int:
    csv_paths: list[Path] = []
    for pat in args.shard_csvs:
        matched = sorted(glob.glob(pat))
        if matched:
            csv_paths.extend(Path(m) for m in matched)
        else:
            csv_paths.append(Path(pat))

    merged_rows = _merge_csvs(csv_paths)
    # Hard guard: refuse locked_test rows unless explicitly allowed
    if not args.allow_locked_test:
        locked_rows = [r for r in merged_rows if str(r.get("split", "")).strip() == "locked_test"]
        if locked_rows:
            raise PermissionError(
                f"Refusing to analyze {len(locked_rows)} rows with split=='locked_test' without --allow-locked-test."
            )
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    merged_csv = reports_dir / "results.csv"
    write_results_csv(merged_rows, merged_csv)

    details_paths = [Path(m) for pat in (args.shard_details or []) for m in sorted(glob.glob(pat))]
    details_map = _merge_details_jsons(details_paths)
    merged_details_path = reports_dir / "results_details.json"
    if details_map:
        merged_details_path.write_text(json.dumps(details_map, indent=2, default=str) + "\n", encoding="utf-8")

    # Optional gapped semiconductor fallback metric (e.g. MoS2 where |e*|<=0.25 eV is empty, §3.3)
    metric_mode = "E_W_meV"
    analysis_rows: list[dict[str, Any]] = [dict(r) for r in merged_rows]
    n_finite_ew = sum(
        1 for r in analysis_rows
        if not str(r.get("failure_reason", "")).strip()
        and np.isfinite(float(r.get("E_W_meV") or "nan"))
    )
    gapped_summary: dict[str, Any] = {}
    if n_finite_ew == 0 and details_map:
        # Populate band-edge max(VBM, CBM) error as effective spectral metric for gapped replay (§3.3)
        metric_mode = "band_edge_max_error_meV"
        by_action_gapped: dict[str, list[dict[str, float]]] = {}
        for r in analysis_rows:
            key = f"{r.get('structure_id')}__{r.get('action')}__K{int(float(r.get('K', 1)))}__s{int(float(r.get('seed', 0)))}"
            entry = details_map.get(key)
            if not isinstance(entry, Mapping):
                continue
            nf = entry.get("details", {}).get("near_fermi", {})
            vbm_e = float(nf.get("vbm_error_meV", float("nan")))
            cbm_e = float(nf.get("cbm_error_meV", float("nan")))
            gap_e = float(nf.get("band_gap_error_meV", float("nan")))
            full_e = float(nf.get("full_band_mae_meV", float("nan")))
            edge_e = float(np.nanmax([vbm_e, cbm_e])) if (np.isfinite(vbm_e) or np.isfinite(cbm_e)) else full_e
            if np.isfinite(edge_e):
                r["E_W_meV"] = edge_e
                act_k = f"{r.get('action')}_K{int(float(r.get('K', 1)))}"
                by_action_gapped.setdefault(act_k, []).append(
                    {
                        "vbm_error_meV": vbm_e,
                        "cbm_error_meV": cbm_e,
                        "band_gap_error_meV": gap_e,
                        "band_edge_max_error_meV": edge_e,
                        "full_band_mae_meV": full_e,
                        "H_MAE_aligned_meV": float(r.get("H_MAE_aligned_meV") or float("nan")),
                    }
                )
        for act_k, lst in sorted(by_action_gapped.items()):
            gapped_summary[act_k] = {
                "n": len(lst),
                **{
                    f"mean_{m}": float(np.nanmean([x[m] for x in lst]))
                    for m in (
                        "H_MAE_aligned_meV",
                        "vbm_error_meV",
                        "cbm_error_meV",
                        "band_gap_error_meV",
                        "band_edge_max_error_meV",
                        "full_band_mae_meV",
                    )
                },
            }

    # T06 counterexamples + mechanism regression
    ce = extract_counterexamples(analysis_rows, tolerance_meV=args.tolerance_mev)
    reg_records: list[dict[str, Any]] = []
    for entry in details_map.values():
        if not isinstance(entry, Mapping):
            continue
        r = entry.get("row", {})
        d = entry.get("details", {})
        gaps = d.get("cluster_gaps", {})
        sub = d.get("subspace", {})
        dos = d.get("dos", {})
        reg_records.append(
            {
                "E_W_meV": r.get("E_W_meV", float("nan")),
                "cond_S_max": r.get("cond_S_max", float("nan")),
                "intra_gap_min_meV": gaps.get("intra_gap_min_meV", float("nan")),
                "inter_gap_min_meV": gaps.get("inter_gap_min_meV", float("nan")),
                "delta_A_norm_eV": sub.get("delta_A_norm_max_eV", float("nan")),
                "dos_at_ef": dos.get("dos_at_ef_ref", float("nan")),
                "n_atoms": entry.get("n_atoms", float("nan")),
            }
        )
    reg = fit_mechanism_regression(reg_records, target="E_W_meV")

    # T07/T09 paired upgrade replay & Route A gate
    action_a = (args.action_a, int(args.K_a))
    action_b = (args.action_b, int(args.K_b))
    paired = pair_results_rows(analysis_rows, action_a=action_a, action_b=action_b)
    gate = evaluate_route_a_gate(paired, tolerance_meV=args.tolerance_mev, cost_mode=args.cost_mode)

    # T11 / Route C (only on dev/cal rows — NEVER locked_test)
    t11_summary: dict[str, Any] = {"status": "insufficient_paired_records"}
    if len(paired) >= 4:
        ea = np.array([p.E_a for p in paired], dtype=np.float64)
        eb = np.array([p.E_b for p in paired], dtype=np.float64)
        pids = [p.parent_id for p in paired]
        boot = parent_grouped_paired_bootstrap(ea, eb, pids, n_resamples=2000, seed=0)

        # Build zero-leakage feature rows from action_a rows
        row_a_by_key = {
            (str(r.get("structure_id")), int(float(r.get("seed", 0)))): r
            for r in analysis_rows
            if (str(r.get("action")), int(float(r.get("K", 1)))) == action_a
        }
        feat_records = []
        for p in paired:
            ra = row_a_by_key.get((p.structure_id, p.seed), {})
            feat_records.append(
                {
                    "parent_id": p.parent_id,
                    "n_orb": float(ra.get("n_orb") or float("nan")),
                    "D_M": float(ra.get("D_M") or float("nan")),
                    "cond_S_max": float(ra.get("cond_S_max") or float("nan")),
                    "D_PP": float(ra.get("D_PP") or float("nan")),
                    "D_PQ": float(ra.get("D_PQ") or float("nan")),
                    "E_a": p.E_a,
                    "E_b": p.E_b,
                }
            )
        ablation = []
        if len(set(pids)) >= 2:
            ablation = run_feature_ablation(feat_records, tolerance_meV=args.tolerance_mev, n_splits=min(5, len(set(pids))))

        # Prefer explicit `split == "calibration"` vs `split == "router_dev"` when both are present (#39)
        splits_per_pair = [str(row_a_by_key.get((p.structure_id, p.seed), {}).get("split", "")).strip() for p in paired]
        cal_idx = [i for i, sp_lbl in enumerate(splits_per_pair) if sp_lbl == "calibration"]
        ev_idx = [i for i, sp_lbl in enumerate(splits_per_pair) if sp_lbl == "router_dev"]
        cal_split_source = "explicit_split_column"
        if not cal_idx or not ev_idx:
            uniq_p = sorted(set(pids))
            if len(uniq_p) >= 4:
                half = len(uniq_p) // 2
                cal_p = set(uniq_p[:half])
                cal_idx = [i for i, g in enumerate(pids) if g in cal_p]
                ev_idx = [i for i, g in enumerate(pids) if g not in cal_p]
                cal_split_source = "parent_half_fallback"

        sel_cal = None
        if cal_idx and ev_idx:
            # Use D_M if finite, else log10(cond_S_max) as a deployable zero-leakage baseline risk score
            raw_scores = np.array(
                [
                    float(row_a_by_key.get((p.structure_id, p.seed), {}).get("D_M") or float("nan"))
                    for p in paired
                ],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(raw_scores)):
                raw_scores = np.array(
                    [
                        np.log10(max(float(row_a_by_key.get((p.structure_id, p.seed), {}).get("cond_S_max") or 1.0), 1.0))
                        for p in paired
                    ],
                    dtype=np.float64,
                )
            bad = ea > float(args.tolerance_mev)
            cal_res = calibrate_selective_threshold(raw_scores[cal_idx], bad[cal_idx], target_risk=0.05, alpha=0.05)
            ev_res = evaluate_selective_policy(
                raw_scores[ev_idx],
                bad[ev_idx],
                cal_res["calibrated_threshold"],
                parent_ids=[pids[i] for i in ev_idx],
                alpha=0.05,
            )
            sel_cal = {"split_source": cal_split_source, "calibration": cal_res, "eval_metrics": ev_res}

        t11_summary = {
            "status": "ok",
            "metric_mode": metric_mode,
            "n_paired": len(paired),
            "n_groups": len(set(pids)),
            "bootstrap": boot,
            "ablation": ablation,
            "selective_calibration": sel_cal,
        }

    # Generate §6.3 Figures 1-6 (gracefully report if matplotlib missing)
    fig_dir = reports_dir / "figures"
    try:
        from deeph_metal.plotting import generate_all_figures

        fig_manifest = generate_all_figures(
            merged_csv,
            fig_dir,
            tolerance_meV=args.tolerance_mev,
            details_json=merged_details_path if merged_details_path.is_file() else None,
        )
    except ImportError as exc:
        fig_manifest = {"status": "skipped_no_matplotlib", "reason": str(exc)}

    n_ok = sum(1 for r in merged_rows if not str(r.get("failure_reason", "")).strip())
    summary = {
        "n_rows": len(merged_rows),
        "n_ok": n_ok,
        "n_failed": len(merged_rows) - n_ok,
        "metric_mode": metric_mode,
        "gapped_summary": gapped_summary,
        "tolerance_meV": float(args.tolerance_mev),
        "merged_csv": str(merged_csv),
        "action_a": f"{action_a[0]}_K{action_a[1]}",
        "action_b": f"{action_b[0]}_K{action_b[1]}",
        "t06_counterexamples": ce,
        "t06_regression": reg,
        "t07_route_a_gate": gate,
        "t11_routing": t11_summary,
        "figures": fig_manifest,
    }
    (reports_dir / "t05_t07_analysis.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    md_path = reports_dir / "t05_t07_summary.md"
    md_path.write_text(_render_summary_markdown(summary), encoding="utf-8")
    print(f"[analyze] Merged {len(merged_rows)} rows -> {merged_csv}, summary -> {md_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="End-to-end sharded offline inference, evaluation, and T05–T07/T11 analysis driver."
    )
    p.add_argument("--stage", required=True, choices=("infer", "eval", "analyze"))

    # Common manifest / sharding args
    p.add_argument("--manifest-csv", type=str, default="")
    p.add_argument("--split-json", type=str, default="")
    p.add_argument("--splits", type=str, default="router_dev", help="Comma-separated splits (never locked_test while locked)")
    p.add_argument("--dft-root", type=str, default="")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--allow-locked-test", action="store_true", help="Required alongside unlocked split.json to read locked_test")

    # Infer stage args
    p.add_argument("--action", type=str, default="direct")
    p.add_argument("--K", type=int, default=1)
    p.add_argument("--prefix-len", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--model-hash", type=str, default="")
    p.add_argument("--deeph-bin", type=str, default="deeph")
    p.add_argument("--version", type=str, default="1.4.3", choices=("1.4.3", "1.2.6", "1.0.6"))
    p.add_argument("--work-dir", type=str, default="runs/t05_t07")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--load-model-type", type=str, default="best")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-exec", action="store_true", help="Only render symlinks + infer.toml without executing deeph")
    p.add_argument("--cpu-only", action="store_true")

    # Eval stage args
    p.add_argument("--pred-root", type=str, default="")
    p.add_argument("--infer-meta", type=str, default="")
    p.add_argument("--model-ms", type=float, default=0.0)
    p.add_argument("--domain", type=str, default="")
    p.add_argument("--out-csv", type=str, default="runs/t05_t07/results_shard.csv")
    p.add_argument("--out-json", type=str, default="")
    p.add_argument("--kmesh", type=int, nargs=3, default=[6, 6, 6], metavar=("KX", "KY", "KZ"))
    p.add_argument("--smearing", type=float, default=0.05)
    p.add_argument("--window", type=float, default=0.25)
    p.add_argument("--tolerance-mev", type=float, default=10.0)
    p.add_argument("--hermitian-tol", type=float, default=1e-4)
    p.add_argument("--symmetrize", action="store_true")

    # Analyze stage args
    p.add_argument("--shard-csvs", nargs="+", default=[], help="List or globs of shard results.csv files")
    p.add_argument("--shard-details", nargs="*", default=[], help="Optional list/globs of shard details.json files")
    p.add_argument("--reports-dir", type=str, default="reports")
    p.add_argument("--action-a", type=str, default="direct_small")
    p.add_argument("--K-a", type=int, default=1)
    p.add_argument("--action-b", type=str, default="direct_large")
    p.add_argument("--K-b", type=int, default=1)
    p.add_argument("--cost-mode", type=str, default="sequential", choices=("sequential", "incremental"))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "infer":
        return run_stage_infer(args)
    if args.stage == "eval":
        return run_stage_eval(args)
    if args.stage == "analyze":
        return run_stage_analyze(args)
    raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
