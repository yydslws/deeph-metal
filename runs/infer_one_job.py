#!/usr/bin/env python3
"""Single-GPU DeepH-pack 1.4.3 inference runner for T05-T07 on papp-gpu-bz."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/share/lws/projects/deeph-metal/src")
from deeph_metal.data.manifest import load_split_ids
from deeph_metal.data.infer_templates import write_infer_toml

BLACKLIST_PCI = {"0000:27:00.0", "00000000:27:00.0"}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--action", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--env-dir", required=True)
    ap.add_argument("--dft-root", default="/small_file/home/deeph/data/MP-60k/dft")
    args = ap.parse_args()

    try:
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,pci.bus_id,name,memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:
        print(f"[GPU-PRECHECK-FAIL] nvidia-smi error: {exc}", file=sys.stderr)
        return 86

    if "Unknown Error" in gpu_out or "Unable to determine" in gpu_out or not gpu_out:
        print(f"[GPU-PRECHECK-FAIL] bad nvidia-smi: {gpu_out}", file=sys.stderr)
        return 86
    parts = [x.strip() for x in gpu_out.splitlines()[0].split(",")]
    if len(parts) < 5 or parts[1].lower() in BLACKLIST_PCI:
        print(f"[GPU-PRECHECK-FAIL] blacklisted GPU: {parts}", file=sys.stderr)
        return 86
    gpu_uuid, pci_id, gpu_name = parts[0], parts[1], parts[2]
    print(f"[GPU-OK] host={os.uname().nodename} job={os.environ.get('SLURM_JOB_ID')} uuid={gpu_uuid} pci={pci_id} name={gpu_name}", flush=True)

    manifest_dir = Path(args.manifest_dir)
    manifest_csv = manifest_dir / "manifest.csv"
    split_json = manifest_dir / "split.json"
    dft_root = Path(args.dft_root)

    # STRICT locked_test guard: ONLY router_dev + calibration
    ids = (
        load_split_ids(split_json, "router_dev", allow_locked_test=False)
        + load_split_ids(split_json, "calibration", allow_locked_test=False)
    )
    with manifest_csv.open(encoding="utf-8") as f:
        rows = {r["structure_id"]: r for r in csv.DictReader(f)}

    run_dir = Path(args.work_dir) / f"{args.action}_K1_s0"
    in_root = run_dir / "inputs"
    in_dft = in_root / "dft"
    out_root = run_dir / "outputs"
    in_dft.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    mapping = []
    for sid in ids:
        row = rows[sid]
        src = (dft_root / (row.get("source_relpath") or sid)).resolve()
        safe = sid.replace("/", "__")
        dst = in_dft / safe
        if dst.is_symlink():
            dst.unlink()
        if not dst.exists():
            dst.symlink_to(src)
        mapping.append({"structure_id": sid, "safe_name": safe, "ref_dir": str(src)})

    toml_p = write_infer_toml(
        run_dir / "infer.toml",
        deeph_version="1.4.3",
        inputs_dir=str(in_root),
        outputs_dir=str(out_root),
        model_dir=args.checkpoint,
        dataset_name=f"dhm_{args.domain}_{args.action}",
        note=f"dhm_{args.domain}_{args.action}",
        device="gpu*1",
        float_type="tf32",
        storage_type="memory",
        parallel_num=4,
        batch_size=1,
        edge_budget=15000,
        budget_structure_num=32,
        multi_way_jit_num=1,
        standardize_gauge=True,
        target_symmetrize=True,
    )

    env_dir = Path(args.env_dir)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["VIRTUAL_ENV"] = str(env_dir)
    nvcc_bin = env_dir / "lib/python3.12/site-packages/nvidia/cuda_nvcc/bin"
    env["PATH"] = f"{env_dir / 'bin'}:{nvcc_bin}:{env.get('PATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["JAX_PLATFORMS"] = "cuda,cpu"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["XLA_FLAGS"] = "--xla_gpu_enable_command_buffer= --xla_gpu_autotune_level=0"
    jit_dir = Path(args.work_dir) / f"jit_{args.action}"
    jit_dir.mkdir(parents=True, exist_ok=True)
    env["JAX_COMPILATION_CACHE_DIR"] = str(jit_dir)

    deeph_bin = str(env_dir / "bin/deeph")
    t0 = time.perf_counter()
    proc = subprocess.run([deeph_bin, "infer", str(toml_p)], env=env)
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)

    peak_gib = 0.0
    try:
        mem_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        ).strip()
        peak_gib = float(mem_out.splitlines()[0]) / 1024.0
    except Exception:
        pass

    meta = {
        "domain": args.domain,
        "action": args.action,
        "K": 1,
        "seed": 0,
        "checkpoint": args.checkpoint,
        "env_dir": str(env_dir),
        "returncode": proc.returncode,
        "gpu_uuid": gpu_uuid,
        "pci_bus_id": pci_id,
        "n_structures": len(mapping),
        "total_infer_ms": elapsed_ms,
        "mean_model_ms_per_structure": elapsed_ms / max(len(mapping), 1),
        "peak_GiB": peak_gib,
        "outputs_dir": str(out_root),
        "mapping": mapping,
    }
    (run_dir / "infer_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] {args.domain}/{args.action}: rc={proc.returncode} n={len(mapping)} "
        f"elapsed={elapsed_ms/1000:.1f}s ({meta['mean_model_ms_per_structure']:.1f} ms/struct) gpu={gpu_uuid}",
        flush=True,
    )
    return int(proc.returncode)

if __name__ == "__main__":
    raise SystemExit(main())
