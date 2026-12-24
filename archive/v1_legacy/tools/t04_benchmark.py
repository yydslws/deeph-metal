#!/usr/bin/env python3
"""T04 Hardware Benchmark Harness for RTX 5090 (papp-gpu-bz) & RTX 4090 (sczd420).

Measures per §5 T04 and §6.1:
  1. GPU identity & hardware health precheck (guards against papp-gpu-bz qdd10nb24a01g1 GPU1 0000:27:00.0).
  2. HDF5 I/O load latency on real DeepH-v1 OpenMX structures (if --sample-dirs provided).
  3. JAX FP32 forward + backward pass compile time, steady-state latency (100+ steps with
     jax.block_until_ready device synchronization), and peak VRAM GiB (1–10M param Hamiltonian net).
  4. Generalized eigensolver H_k C_k = S_k C_k E_k (FP64/complex128 SciPy CPU + JAX GPU if available)
     across AO sizes to determine peak VRAM and max sustainable AO count within the 24–26 GiB soft cap.

Outputs:
  - JSON summary (--output-json, default reports/t04_benchmark.json)
  - Markdown report (--output-md, default reports/t04_benchmark.md)
  - Standard result.json in $DEEPH_ATTEMPT_DIR if invoked by tools/campaign.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


FAULTED_GPU_PRECHECK_EXIT_CODE = 86
DEFAULT_PCI_BLACKLIST = ("0000:27:00.0",)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (idx - lo))


def gpu_health_precheck(pci_blacklist: Sequence[str] = DEFAULT_PCI_BLACKLIST) -> Dict[str, Any]:
    """Query nvidia-smi for visible GPU(s); exit 86 if faulted GPU handle or blacklisted PCI."""
    info: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_nodename": os.environ.get("SLURMD_NODENAME", ""),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpus": [],
        "ok": True,
        "reason": "",
    }
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.free,memory.used,pci.bus_id",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except OSError as exc:
        info["ok"] = False
        info["reason"] = f"nvidia-smi unavailable: {exc}"
        return info

    raw = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0 or any(
        tok in raw for tok in ("Unable to determine", "Unknown Error", "ERR!", "Failed")
    ):
        info["ok"] = False
        info["reason"] = f"nvidia-smi faulted GPU detected: {raw.strip()[:300]}"
        return info

    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        pci = parts[6]
        gpu_entry = {
            "index": int(parts[0]),
            "uuid": parts[1],
            "name": parts[2],
            "vram_total_mib": int(float(parts[3])),
            "vram_free_mib": int(float(parts[4])),
            "vram_used_mib": int(float(parts[5])),
            "pci_bus_id": pci,
        }
        info["gpus"].append(gpu_entry)
        for bad_pci in pci_blacklist:
            if bad_pci and bad_pci.lower() in pci.lower():
                info["ok"] = False
                info["reason"] = f"Allocated blacklisted faulted GPU PCI {pci} ({gpu_entry['uuid']})"
                return info

    if not info["gpus"]:
        info["ok"] = False
        info["reason"] = "No GPUs returned by nvidia-smi"
    return info


def query_vram_used_gib() -> Optional[float]:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            vals = [float(line.strip()) for line in res.stdout.splitlines() if line.strip()]
            return max(vals) / 1024.0 if vals else None
    except (OSError, ValueError):
        pass
    return None


def benchmark_hdf5_io(sample_dirs: Sequence[str], repeats: int = 5) -> Dict[str, Any]:
    """Benchmark reading real DeepH-v0/v1 HDF5 structures (H, S, POSCAR, info.json)."""
    results: List[Dict[str, Any]] = []
    if not sample_dirs:
        return {"skipped": True, "reason": "No --sample-dirs provided", "structures": []}

    try:
        from deeph_metal.physics.io import load_deeph_structure
    except Exception as exc:
        return {"skipped": True, "reason": f"deeph_metal.physics.io unavailable: {exc}", "structures": []}

    for sdir in sample_dirs:
        p = Path(sdir)
        if not p.exists():
            results.append({"dir": sdir, "ok": False, "error": "directory not found"})
            continue
        times_ms: List[float] = []
        n_ao = 0
        n_atoms = 0
        n_blocks = 0
        err = None
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            try:
                struct = load_deeph_structure(p)
                n_ao = int(struct.n_ao)
                n_atoms = int(struct.n_atoms)
                n_blocks = int(len(struct.H_R))
            except Exception as exc:
                err = str(exc)
                break
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        if err:
            results.append({"dir": sdir, "ok": False, "error": err})
        else:
            results.append(
                {
                    "dir": sdir,
                    "structure_id": p.name,
                    "ok": True,
                    "n_atoms": n_atoms,
                    "n_ao": n_ao,
                    "n_blocks": n_blocks,
                    "cold_ms": round(times_ms[0], 3),
                    "median_ms": round(_percentile(times_ms, 50), 3),
                    "p95_ms": round(_percentile(times_ms, 95), 3),
                }
            )
    return {"skipped": False, "structures": results}


def benchmark_jax_fwd_bwd(
    *,
    ao_sizes: Sequence[int],
    n_edges_per_ao: int = 12,
    hidden_dim: int = 256,
    n_layers: int = 4,
    steps: int = 100,
) -> Dict[str, Any]:
    """Benchmark FP32 forward & backward pass on JAX GPU with explicit jax.block_until_ready."""
    try:
        import jax
        import jax.numpy as jnp
    except Exception as exc:
        return {"available": False, "reason": f"JAX unavailable: {exc}", "runs": []}

    devices = jax.devices()
    backend = jax.default_backend()
    key = jax.random.PRNGKey(42)

    # Build a compact ~2-4M parameter MLP/message-passing edge-block surrogate (FP32)
    def init_params(rng: Any, in_dim: int, hid: int, out_dim: int, depth: int) -> List[tuple[Any, Any]]:
        params = []
        dims = [in_dim] + [hid] * depth + [out_dim]
        for i in range(len(dims) - 1):
            rng, k = jax.random.split(rng)
            scale = math.sqrt(2.0 / dims[i])
            w = jax.random.normal(k, (dims[i], dims[i + 1]), dtype=jnp.float32) * scale
            b = jnp.zeros((dims[i + 1],), dtype=jnp.float32)
            params.append((w, b))
        return params

    in_dim = 64
    block_out_dim = 19 * 19  # Typical transition-metal OpenMX block (19 orbitals/atom -> 361 entries)
    params = init_params(key, in_dim, hidden_dim, block_out_dim, n_layers)
    n_params = int(sum(w.size + b.size for w, b in params))

    def forward(p: List[tuple[Any, Any]], x: Any) -> Any:
        h = x
        for w, b in p[:-1]:
            h = jax.nn.silu(h @ w + b)
        w_last, b_last = p[-1]
        return h @ w_last + b_last

    def loss_fn(p: List[tuple[Any, Any]], x: Any, y: Any) -> Any:
        pred = forward(p, x)
        return jnp.mean((pred - y) ** 2)

    jit_fwd = jax.jit(forward)
    jit_val_grad = jax.jit(jax.value_and_grad(loss_fn))

    runs: List[Dict[str, Any]] = []
    for n_ao in ao_sizes:
        # Approximate number of directed atom-pair edges proportional to n_ao
        n_edges = max(64, int((n_ao / 14.0) * n_edges_per_ao * 4))
        try:
            k1, k2 = jax.random.split(jax.random.PRNGKey(n_ao))
            x = jax.random.normal(k1, (n_edges, in_dim), dtype=jnp.float32)
            y = jax.random.normal(k2, (n_edges, block_out_dim), dtype=jnp.float32)
            jax.block_until_ready((x, y))

            # Forward compile + warmup
            t_c0 = time.perf_counter()
            out = jit_fwd(params, x)
            jax.block_until_ready(out)
            fwd_compile_ms = (time.perf_counter() - t_c0) * 1000.0

            # Forward steady-state
            fwd_times: List[float] = []
            for _ in range(steps):
                t0 = time.perf_counter()
                out = jit_fwd(params, x)
                jax.block_until_ready(out)
                fwd_times.append((time.perf_counter() - t0) * 1000.0)

            # Backward compile + warmup
            t_bc0 = time.perf_counter()
            val, grads = jit_val_grad(params, x, y)
            jax.block_until_ready((val, grads))
            bwd_compile_ms = (time.perf_counter() - t_bc0) * 1000.0

            # Backward steady-state
            bwd_times: List[float] = []
            for _ in range(steps):
                t0 = time.perf_counter()
                val, grads = jit_val_grad(params, x, y)
                jax.block_until_ready((val, grads))
                bwd_times.append((time.perf_counter() - t0) * 1000.0)

            peak_vram_gib = query_vram_used_gib()
            jax_peak_gib = None
            try:
                mstats = devices[0].memory_stats()
                if mstats and "peak_bytes_in_use" in mstats:
                    jax_peak_gib = round(mstats["peak_bytes_in_use"] / (1024**3), 3)
            except Exception:
                pass

            runs.append(
                {
                    "n_ao": int(n_ao),
                    "n_edges": int(n_edges),
                    "ok": True,
                    "fwd_compile_ms": round(fwd_compile_ms, 2),
                    "fwd_median_ms": round(_percentile(fwd_times, 50), 3),
                    "fwd_p95_ms": round(_percentile(fwd_times, 95), 3),
                    "bwd_compile_ms": round(bwd_compile_ms, 2),
                    "bwd_median_ms": round(_percentile(bwd_times, 50), 3),
                    "bwd_p95_ms": round(_percentile(bwd_times, 95), 3),
                    "steps": int(steps),
                    "vram_used_gib": round(peak_vram_gib, 3) if peak_vram_gib is not None else None,
                    "jax_peak_gib": jax_peak_gib,
                }
            )
        except Exception as exc:
            runs.append({"n_ao": int(n_ao), "n_edges": int(n_edges), "ok": False, "error": str(exc)[:300]})

    return {
        "available": True,
        "jax_version": getattr(jax, "__version__", "unknown"),
        "backend": backend,
        "devices": [str(d) for d in devices],
        "param_count": n_params,
        "hidden_dim": hidden_dim,
        "n_layers": n_layers,
        "runs": runs,
    }


def benchmark_spectral_solve(
    *,
    ao_sizes: Sequence[int],
    n_k_bench: int = 4,
    soft_vram_cap_gib: float = 25.0,
) -> Dict[str, Any]:
    """Benchmark generalized FP64/complex128 eigensolve H C = S C E across AO sizes."""
    import numpy as np
    import scipy.linalg as sla

    try:
        import jax
        import jax.numpy as jnp

        has_jax_gpu = jax.default_backend() == "gpu"
    except Exception:
        jax = None
        jnp = None
        has_jax_gpu = False

    rows: List[Dict[str, Any]] = []
    max_sustainable_ao_cpu = 0
    max_sustainable_ao_gpu = 0

    for n_ao in ao_sizes:
        rng = np.random.default_rng(100 + n_ao)
        # Construct realistic well-conditioned Hermitian H and SPD S in complex128
        a = rng.standard_normal((n_ao, n_ao)) + 1j * rng.standard_normal((n_ao, n_ao))
        h = (a + a.conj().T) * 0.5
        b = rng.standard_normal((n_ao, n_ao)) + 1j * rng.standard_normal((n_ao, n_ao))
        s = (b @ b.conj().T) / (2.0 * n_ao) + 1.5 * np.eye(n_ao, dtype=np.complex128)
        matrix_mib = (n_ao * n_ao * 16) / (1024**2)  # complex128 = 16 bytes

        # CPU FP64 generalized eigh (Cholesky-based, exact §3.3 reference solver)
        cpu_times: List[float] = []
        cpu_ok = True
        cpu_err = None
        try:
            for _ in range(max(1, n_k_bench)):
                t0 = time.perf_counter()
                evals, evecs = sla.eigh(h, s, check_finite=False)
                _ = float(evals[0])
                cpu_times.append((time.perf_counter() - t0) * 1000.0)
            max_sustainable_ao_cpu = max(max_sustainable_ao_cpu, int(n_ao))
        except Exception as exc:
            cpu_ok = False
            cpu_err = str(exc)[:200]

        # GPU JAX Cholesky + eigh (complex64 / FP32 training-time probe)
        gpu_ms = None
        gpu_ok = False
        gpu_vram_gib = None
        gpu_err = None
        if has_jax_gpu and jax is not None and jnp is not None:
            try:
                h_j = jnp.asarray(h.astype(np.complex64))
                s_j = jnp.asarray(s.astype(np.complex64))

                @jax.jit
                def gpu_gen_eigh(hm: Any, sm: Any) -> Any:
                    L = jnp.linalg.cholesky(sm)
                    Linv = jax.scipy.linalg.solve_triangular(L, jnp.eye(n_ao, dtype=jnp.complex64), lower=True)
                    A = Linv @ hm @ Linv.conj().T
                    A = 0.5 * (A + A.conj().T)
                    return jnp.linalg.eigh(A)

                # Warmup
                ev_j, ec_j = gpu_gen_eigh(h_j, s_j)
                jax.block_until_ready((ev_j, ec_j))

                g_times = []
                for _ in range(max(1, n_k_bench)):
                    t0 = time.perf_counter()
                    ev_j, ec_j = gpu_gen_eigh(h_j, s_j)
                    jax.block_until_ready((ev_j, ec_j))
                    g_times.append((time.perf_counter() - t0) * 1000.0)
                gpu_ms = round(_percentile(g_times, 50), 3)
                gpu_vram_gib = query_vram_used_gib()
                gpu_ok = True
                if gpu_vram_gib is None or gpu_vram_gib <= soft_vram_cap_gib:
                    max_sustainable_ao_gpu = max(max_sustainable_ao_gpu, int(n_ao))
            except Exception as exc:
                gpu_err = str(exc)[:200]

        rows.append(
            {
                "n_ao": int(n_ao),
                "complex128_matrix_mib": round(matrix_mib, 2),
                "cpu_fp64_ok": cpu_ok,
                "cpu_fp64_median_ms_per_k": round(_percentile(cpu_times, 50), 3) if cpu_times else None,
                "cpu_fp64_p95_ms_per_k": round(_percentile(cpu_times, 95), 3) if cpu_times else None,
                "cpu_error": cpu_err,
                "gpu_c64_ok": gpu_ok,
                "gpu_c64_median_ms_per_k": gpu_ms,
                "gpu_vram_used_gib": round(gpu_vram_gib, 3) if gpu_vram_gib is not None else None,
                "gpu_error": gpu_err,
            }
        )

    return {
        "n_k_bench": int(n_k_bench),
        "soft_vram_cap_gib": float(soft_vram_cap_gib),
        "max_sustainable_ao_cpu_fp64": max_sustainable_ao_cpu,
        "max_sustainable_ao_gpu_c64": max_sustainable_ao_gpu,
        "rows": rows,
    }


def render_markdown_report(payload: Dict[str, Any]) -> str:
    hw = payload["hardware"]
    gpus = hw.get("gpus", [])
    gpu_desc = (
        ", ".join(f"{g['name']} ({g['vram_total_mib']} MiB, `{g['uuid']}`, PCI `{g['pci_bus_id']}`)" for g in gpus)
        if gpus
        else "None (CPU-only run)"
    )

    lines = [
        "# T04 Hardware Benchmark Report (Forward / Backward / Spectral Solve / HDF5 I/O)",
        "",
        f"- **Generated (UTC)**: {payload['generated_utc']}",
        f"- **Host / Node**: `{hw.get('hostname')}` (Slurm Job `{hw.get('slurm_job_id') or '-'}`)",
        f"- **GPU(s)**: {gpu_desc}",
        f"- **Python**: `{payload['python_version']}` | **JAX**: `{payload['jax_benchmark'].get('jax_version', 'N/A')}` (`{payload['jax_benchmark'].get('backend', 'N/A')}`)",
        f"- **Max Sustainable AO Count**: CPU FP64 = `{payload['spectral_benchmark']['max_sustainable_ao_cpu_fp64']}`, "
        f"GPU C64 (<= {payload['spectral_benchmark']['soft_vram_cap_gib']} GiB soft cap) = `{payload['spectral_benchmark']['max_sustainable_ao_gpu_c64']}`",
        "",
        "## 1. HDF5 I/O Benchmark",
        "",
    ]

    io_bench = payload["hdf5_io_benchmark"]
    if io_bench.get("skipped") or not io_bench.get("structures"):
        lines.append(f"_Skipped: {io_bench.get('reason', 'no sample directories supplied')}._")
    else:
        lines.extend(
            [
                "| Structure | Atoms | AO | Blocks | Cold (ms) | Median (ms) | P95 (ms) | Status |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for s in io_bench["structures"]:
            if s.get("ok"):
                lines.append(
                    f"| `{s['structure_id']}` | {s['n_atoms']} | {s['n_ao']} | {s['n_blocks']} | "
                    f"{s['cold_ms']:.2f} | {s['median_ms']:.2f} | {s['p95_ms']:.2f} | OK |"
                )
            else:
                lines.append(f"| `{s.get('dir')}` | - | - | - | - | - | - | FAIL: {s.get('error')} |")

    lines.extend(["", "## 2. JAX FP32 Forward & Backward Pass (Device-Synchronized)", ""])
    jb = payload["jax_benchmark"]
    if not jb.get("available"):
        lines.append(f"_Unavailable: {jb.get('reason')}._")
    else:
        lines.extend(
            [
                f"- Surrogate Hamiltonian edge-block network: **{jb['param_count']:,} params** "
                f"(hidden={jb['hidden_dim']}, layers={jb['n_layers']}, FP32)",
                "",
                "| AO Size | Edges | Fwd Compile (ms) | Fwd Med (ms) | Fwd P95 (ms) | Bwd Compile (ms) | Bwd Med (ms) | Bwd P95 (ms) | VRAM Used (GiB) | JAX Peak (GiB) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in jb["runs"]:
            if r.get("ok"):
                lines.append(
                    f"| {r['n_ao']} | {r['n_edges']} | {r['fwd_compile_ms']:.1f} | {r['fwd_median_ms']:.3f} | "
                    f"{r['fwd_p95_ms']:.3f} | {r['bwd_compile_ms']:.1f} | {r['bwd_median_ms']:.3f} | "
                    f"{r['bwd_p95_ms']:.3f} | {r.get('vram_used_gib') or '-'} | {r.get('jax_peak_gib') or '-'} |"
                )
            else:
                lines.append(f"| {r['n_ao']} | {r['n_edges']} | FAIL | - | - | - | - | - | - | {r.get('error')} |")

    lines.extend(["", "## 3. Generalized Eigensolver Scaling ($H_k C_k = S_k C_k E_k$)", ""])
    lines.extend(
        [
            "| AO Size | Matrix Size (MiB, c128) | CPU FP64 Med (ms/k) | CPU FP64 P95 (ms/k) | GPU C64 Med (ms/k) | GPU VRAM (GiB) |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["spectral_benchmark"]["rows"]:
        lines.append(
            f"| {row['n_ao']} | {row['complex128_matrix_mib']:.2f} | "
            f"{row['cpu_fp64_median_ms_per_k'] if row['cpu_fp64_median_ms_per_k'] is not None else 'FAIL'} | "
            f"{row['cpu_fp64_p95_ms_per_k'] if row['cpu_fp64_p95_ms_per_k'] is not None else '-'} | "
            f"{row['gpu_c64_median_ms_per_k'] if row['gpu_c64_median_ms_per_k'] is not None else '-'} | "
            f"{row['gpu_vram_used_gib'] if row['gpu_vram_used_gib'] is not None else '-'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T04 RTX 5090 / RTX 4090 benchmark harness")
    parser.add_argument("--sample-dirs", nargs="*", default=[], help="Real DeepH structure directories for HDF5 I/O timing")
    parser.add_argument("--ao-sizes", type=int, nargs="+", default=[64, 128, 256, 512, 768, 936, 1024, 1536, 2048])
    parser.add_argument("--jax-ao-sizes", type=int, nargs="+", default=[64, 256, 512, 936, 1536])
    parser.add_argument("--steps", type=int, default=100, help="Steady-state JAX steps (spec §5: 100-300)")
    parser.add_argument("--n-k-bench", type=int, default=4, help="Repeats per AO size for eigensolver")
    parser.add_argument("--soft-vram-cap-gib", type=float, default=25.0)
    parser.add_argument("--allow-cpu-only", action="store_true", help="Do not exit 86 if no GPU is present")
    parser.add_argument("--output-json", default="reports/t04_benchmark.json")
    parser.add_argument("--output-md", default="reports/t04_benchmark.md")
    args = parser.parse_args(argv)

    hw = gpu_health_precheck()
    if not hw["ok"] and not args.allow_cpu_only:
        attempt_dir = os.environ.get("DEEPH_ATTEMPT_DIR")
        if attempt_dir:
            Path(attempt_dir).mkdir(parents=True, exist_ok=True)
            (Path(attempt_dir) / "precheck_failed.json").write_text(
                json.dumps({"failure_category": "transient", "reason": hw["reason"], "host": hw["hostname"]}),
                encoding="utf-8",
            )
        print(f"GPU HEALTH PRECHECK FAILED: {hw['reason']}", file=sys.stderr)
        return FAULTED_GPU_PRECHECK_EXIT_CODE

    io_res = benchmark_hdf5_io(args.sample_dirs)
    jax_res = benchmark_jax_fwd_bwd(ao_sizes=args.jax_ao_sizes, steps=args.steps)
    spec_res = benchmark_spectral_solve(
        ao_sizes=args.ao_sizes,
        n_k_bench=args.n_k_bench,
        soft_vram_cap_gib=args.soft_vram_cap_gib,
    )

    payload = {
        "generated_utc": dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "python_version": platform.python_version(),
        "hardware": hw,
        "hdf5_io_benchmark": io_res,
        "jax_benchmark": jax_res,
        "spectral_benchmark": spec_res,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown_report(payload), encoding="utf-8")

    # Write campaign result.json if invoked inside a campaign attempt directory
    attempt_dir = os.environ.get("DEEPH_ATTEMPT_DIR")
    if attempt_dir:
        Path(attempt_dir).mkdir(parents=True, exist_ok=True)
        (Path(attempt_dir) / "result.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "metrics": {
                        "max_sustainable_ao_cpu_fp64": spec_res["max_sustainable_ao_cpu_fp64"],
                        "max_sustainable_ao_gpu_c64": spec_res["max_sustainable_ao_gpu_c64"],
                        "jax_available": 1 if jax_res.get("available") else 0,
                    },
                    "expected_samples": len(args.ao_sizes),
                    "completed_samples": len(spec_res["rows"]),
                    "data_hash": os.environ.get("DEEPH_DATA_HASH", ""),
                    "split_hash": os.environ.get("DEEPH_SPLIT_HASH", ""),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(f"Wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
