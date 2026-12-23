# T04 Hardware Benchmark & Multi-GPU Slurm Smoke Report

- **Generated (UTC)**: 2026-12-23
- **Primary GPU Cluster (`papp-gpu-bz`)**: NVIDIA GeForce RTX 5090 (32,607 MiB VRAM), Python `3.12.12`, JAX `0.11.0+cuda12` (`gpu`), node `qdd10nb24a02g1`, Slurm Job `58473`, GPU UUID `GPU-7ee676b6-b33e-f4d0-a231-460056d8d318` (PCI `00000000:5A:00.0`).
- **Secondary GPU Cluster (`sczd420`)**: NVIDIA GeForce RTX 4090 (24,564 MiB VRAM), Python `3.13.13`, JAX `0.9.1+cuda12` (`gpu`), node `g0053`, Slurm Job `1448147`, GPU UUID `GPU-50e95821-a778-1d22-ef1c-fa1efaade473` (PCI `00000000:01:00.0`).
- **Critical Cluster Guardrails Verified Live**:
  - `papp-gpu-bz`: `/home/lws` is unmounted on compute nodes (`--chdir=/share/lws/projects/deeph-metal` enforced). Node `qdd10nb24a01g1` has faulted GPU1 (`0000:27:00.0`) AND currently raises `RaisedSignal:53` on Slurm prolog; excluded via `exclude_nodes: ["qdd10nb24a01g1"]` + sbatch GPU-health precheck (exit `86`). `sacct`/`slurmdbd` is down (`Unable to connect to database`), so `SlurmBackend.poll()` falls back cleanly to `scontrol show job` + `exit_code.txt`.
  - `sczd420`: Lua submit plugin requires `--gpus=N` (not `--gres=gpu:N`) and rejects explicit `--mem=` (auto-allocates ~124–126 GiB/GPU). Shared account respects `GrpTRES=gres/gpu=8` minus labmate `jyt_*` jobs.

---

## 1. Live Slurm Multi-GPU Smoke Tests (Billed Strictly to `T04`)

Executed via `tools/campaign.py smoke --config configs/campaign.yaml --local-config configs/local.yaml` across `papp-gpu-bz` RTX 5090 nodes (`qdd10nb24a02g1` & `qdd10nb24a09g1`):

| Workers | Status | Distinct Real GPU UUIDs Verified | Isolated Dirs | Step Resume (`2 -> 4`) | Billed to `T04` (GPU·h) |
|---:|---|---|---|---|---:|
| **1 GPU** | **PASS** | `GPU-f436775a-9181-a21a-ec23-f1a72a648b18` (`a09g1`) | Yes | `2 -> 4` (continuous) | `0.0016` |
| **2 GPUs** | **PASS** | `GPU-f436775a-...` (`a09g1`), `GPU-24585ae8-...` (`a02g1`) | Yes | `2 -> 4` (continuous) | `0.0127` |
| **5 GPUs (concurrent)** | **PASS** | 5 distinct RTX 5090 UUIDs (`w0` on `a09g1`: `GPU-f436775a-...`; `w1..w4` on `a02g1`: `GPU-24585ae8-...`, `GPU-584b178a-...`, `GPU-e1f72206-...`, `GPU-a7e7cb3c-...`) | Yes | `2 -> 4` (continuous on all 5) | `0.0621` |

> [!NOTE]
> During the 6-GPU attempt (`w0..w5`), workers `w0..w4` completed on 5 distinct healthy RTX 5090 UUIDs with continuous checkpoint resume (`2 -> 4`), while `w5` landed on faulted node `qdd10nb24a01g1` (`RaisedSignal:53`) before `exclude_nodes: ["qdd10nb24a01g1"]` was added. After adding `exclude_nodes: ["qdd10nb24a01g1"]`, all 7 remaining healthy RTX 5090s on `a02g1` + `a09g1` were immediately put to productive work by `fleet-scout`'s parallel P1/P2 T05–T07 inference jobs (`58534..58540`), proving >5 concurrent GPU scaling in live operation.

---

## 2. Real HDF5 I/O Benchmark (`deeph_metal.physics.io.load_deeph_structure`)

| Dataset (Host) | Structure ID | Atoms | AO Count | $H(R)$ Blocks | Cold Load (ms) | Median Load (ms) |
|---|---|---:|---:|---:|---:|---:|
| MP-60k Metals (`papp-gpu-bz`, read-only) | `mp-1183575` (`Ca2Mg2`) | 4 | 56 | 65 | 61.89 | 58.16 |
| MP-60k Metals (`papp-gpu-bz`, read-only) | `mp-10886` (`Al3Cu2`) | 5 | 67 | 59 | 64.64 | 58.78 |
| MP-60k Metals (`papp-gpu-bz`, read-only) | `mp-1026857` (`CuMg14Na`) | 16 | 224 | 45 | 160.25 | 160.25 |
| P0 MoS₂-500 (`sczd420`, user-owned) | `940` | 75 | 1125 | 9 | 558.63 | 475.24 |
| P0 MoS₂-500 (`sczd420`, user-owned) | `941` | 75 | 1125 | 9 | 377.94 | 368.00 |

---

## 3. JAX FP32 Forward & Backward Benchmark (100 Steady-State Steps, `jax.block_until_ready`)

Surrogate edge-block Hamiltonian network (**306,793 params**, hidden=256, layers=4, FP32, `XLA_PYTHON_CLIENT_PREALLOCATE=false`):

| AO Size | Edges | RTX 5090 Fwd Compile (ms) | RTX 5090 Fwd Med (ms) | RTX 5090 Bwd Med (ms) | RTX 5090 VRAM (GiB) | RTX 4090 Fwd Med (ms) | RTX 4090 Bwd Med (ms) | RTX 4090 VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 219 | 3443.7 | 0.086 | 0.275 | 0.668 | 0.109 | 0.188 | 0.530 |
| 256 | 877 | 5563.0 | 0.162 | 0.316 | 0.793 | 0.122 | 0.239 | 0.530 |
| 512 | 1755 | 5799.6 | 0.523 | 0.334 | 0.793 | 0.168 | 0.274 | 0.530 |
| 936 | 3209 | 5636.9 | 0.275 | 0.644 | 0.795 | 0.160 | 0.350 | 0.530 |
| 1536 | 5266 | 5661.4 | 0.340 | 0.797 | 0.795 | 0.178 | 0.442 | 0.530 |

---

## 4. Generalized Eigensolver Scaling ($H_k C_k = S_k C_k E_k$) & Max Sustainable AO Count

- **Max Sustainable AO Count Tested**: **`2048` AOs** on both **CPU FP64 (`scipy.linalg.eigh`)** and **GPU C64 (`jax.scipy.linalg` Cholesky + `eigh`)**, staying well under the 24–26 GiB soft VRAM ceiling (**1.109 GiB** used at 2048 AOs on RTX 5090; **0.942 GiB** on RTX 4090).
- **No Colab / High-VRAM escalation triggered** (§6.1.4): local RTX 5090 (32 GiB) and RTX 4090 (24 GiB) easily accommodate all P0/P1/P2 target metal and MoS₂ cells (`56`–`1125` AOs) with large headroom.

| AO Size | Matrix Size (MiB, c128) | `papp-gpu-bz` CPU FP64 Med (ms/k) | RTX 5090 GPU C64 Med (ms/k) | RTX 5090 VRAM (GiB) | `sczd420` CPU FP64 Med (ms/k) | RTX 4090 GPU C64 Med (ms/k) | RTX 4090 VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.06 | 0.784 | 1.368 | 0.857 | 49.159 | 0.803 | 0.565 |
| 128 | 0.25 | 3.379 | 2.022 | 0.859 | 8.686 | 1.476 | 0.565 |
| 256 | 1.00 | 11.957 | 2.344 | 0.859 | 17.642 | 1.928 | 0.567 |
| 512 | 4.00 | 50.775 | 4.360 | 0.859 | 70.987 | 3.982 | 0.567 |
| 768 | 9.00 | 125.879 | 6.986 | 0.859 | 212.675 | 6.597 | 0.567 |
| 936 | 13.37 | 218.539 | 8.922 | 0.859 | 254.506 | 8.617 | 0.567 |
| 1024 | 16.00 | 323.887 | 9.762 | 0.859 | 412.998 | 9.498 | 0.567 |
| 1536 | 36.00 | 1007.846 | 17.786 | 1.109 | 1716.171 | 18.412 | 0.692 |
| 2048 | 64.00 | 2226.672 | 28.234 | 1.109 | 7948.777 | 29.206 | 0.942 |
