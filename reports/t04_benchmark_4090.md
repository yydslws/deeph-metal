# T04 Hardware Benchmark Report (Forward / Backward / Spectral Solve / HDF5 I/O)

- **Generated (UTC)**: 2026-12-23 08:05:33Z
- **Host / Node**: `g0053` (Slurm Job `1448147`)
- **GPU(s)**: NVIDIA GeForce RTX 4090 (24564 MiB, `GPU-50e95821-a778-1d22-ef1c-fa1efaade473`, PCI `00000000:01:00.0`)
- **Python**: `3.13.13` | **JAX**: `0.9.1` (`gpu`)
- **Max Sustainable AO Count**: CPU FP64 = `2048`, GPU C64 (<= 20.0 GiB soft cap) = `2048`

## 1. HDF5 I/O Benchmark

| Structure | Atoms | AO | Blocks | Cold (ms) | Median (ms) | P95 (ms) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `/data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft/940` | - | - | - | - | - | - | FAIL: load_deeph_structure() got an unexpected keyword argument 'read_hamiltonian' |
| `/data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft/941` | - | - | - | - | - | - | FAIL: load_deeph_structure() got an unexpected keyword argument 'read_hamiltonian' |

## 2. JAX FP32 Forward & Backward Pass (Device-Synchronized)

- Surrogate Hamiltonian edge-block network: **306,793 params** (hidden=256, layers=4, FP32)

| AO Size | Edges | Fwd Compile (ms) | Fwd Med (ms) | Fwd P95 (ms) | Bwd Compile (ms) | Bwd Med (ms) | Bwd P95 (ms) | VRAM Used (GiB) | JAX Peak (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 219 | 1628.6 | 0.109 | 0.121 | 2011.9 | 0.188 | 0.228 | 0.53 | 0.08 |
| 256 | 877 | 1446.5 | 0.122 | 0.152 | 2111.8 | 0.239 | 0.260 | 0.53 | 0.082 |
| 512 | 1755 | 935.7 | 0.168 | 0.183 | 2433.4 | 0.274 | 0.302 | 0.53 | 0.082 |
| 936 | 3209 | 1336.4 | 0.160 | 0.188 | 3190.2 | 0.350 | 0.388 | 0.53 | 0.085 |
| 1536 | 5266 | 1279.0 | 0.178 | 0.231 | 3579.1 | 0.442 | 0.464 | 0.53 | 0.095 |

## 3. Generalized Eigensolver Scaling ($H_k C_k = S_k C_k E_k$)

| AO Size | Matrix Size (MiB, c128) | CPU FP64 Med (ms/k) | CPU FP64 P95 (ms/k) | GPU C64 Med (ms/k) | GPU VRAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.06 | 49.159 | 357.966 | 0.803 | 0.565 |
| 128 | 0.25 | 8.686 | 270.77 | 1.476 | 0.565 |
| 256 | 1.00 | 17.642 | 333.158 | 1.928 | 0.567 |
| 512 | 4.00 | 70.987 | 207.11 | 3.982 | 0.567 |
| 768 | 9.00 | 212.675 | 808.207 | 6.597 | 0.567 |
| 936 | 13.37 | 254.506 | 1961.14 | 8.617 | 0.567 |
| 1024 | 16.00 | 412.998 | 4179.769 | 9.498 | 0.567 |
| 1536 | 36.00 | 1716.171 | 2208.587 | 18.412 | 0.692 |
| 2048 | 64.00 | 7948.777 | 10016.98 | 29.206 | 0.942 |
