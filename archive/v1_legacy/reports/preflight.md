# T01 Preflight Report — DeepH Metal Electronic Structure Campaign

**Date:** 2026-12-23  
**Scope:** Strictly read-only hardware, scheduler, software, dataset, and checkpoint audit across local Mac workspace and all configured SSH hosts (`~/.ssh/config`).  
**Policy:** Zero processes killed, zero drivers/files modified, zero group-internal raw data or checkpoints copied/exported off `papp-gpu-bz`. All available authorized GPUs across clusters may be pooled (>5 GPUs per user directive).

---

## 1. Compute Fleet & GPU Inventory

### 1.1 Reachable Hosts (`ssh -o BatchMode=yes -o ConnectTimeout=8`)

| SSH Alias | Host / User | Role & Scheduler | GPU Hardware & Live Availability | CPU / RAM / Disk |
|---|---|---|---|---|
| `papp-gpu-bz` | `qdd10nbj06c04` (`lws`) | **Primary GPU Cluster** — Slurm (`gpu*`, `MaxTime=UNLIMITED`, `DefCpuPerGPU=8`, `DefMemPerCPU=15500M`, `SelectType=select/cons_tres`) | **NVIDIA GeForce RTX 5090 (32607 MiB)**: 3 UP nodes (`a01g1`, `a02g1`, `a09g1`; 7 DOWN+NOT_RESPONDING), **13 healthy idle RTX 5090s now** (`a01g1`: 7 healthy + 1 faulted; `a02g1`: 5 free; `a09g1`: 1 free) | Login: 64C AMD EPYC 7452, 251 GiB RAM; Compute: 128C, 1031 GiB RAM/node; `/share` JuiceFS **1.5 TiB free**, `/small_file` 498 GiB free, `/data` 409 GiB free |
| `sczd420` | `ln01` (`sczd420@BSCC-N16R4`) | **Secondary GPU Cluster** — Slurm (`gpu` 448 total; user cap `GrpTRES=gres/gpu=8`; `vip_gpu_s*` cap 2) | **NVIDIA GeForce RTX 4090 (24564 MiB)**: **3–5 idle GPUs now** (shared lab account currently has 2 PD jobs `jyt_s19_*` from labmate — do not disturb) | Login: 80C, 251 GiB RAM; Compute: 64C, 1000 GiB RAM/node; `/data/run01/sczd420` **171 GiB free** (`/data/home` 954 MiB) |
| `cmt` / `w003` (`w003-1..4`) | `w003` (`dftcourse3`) | **CPU / DFT Cluster** — PBS (`cmt` queue, 24C/node) | **0 GPUs** | `/home/public` **15 TiB free**, `/home/public1` **36 TiB free**; OpenMX 3.9, VASP 6.4.0, VASPKIT |
| `202.112.116.48` | `Planck` (`phyuser`) | CPU workstation, no scheduler | **0 GPUs** (Matrox MGA G200EH) | 62 GiB RAM, `/home` 102 GiB free; no DeepH code/data |

### 1.2 Unreachable Hosts under Non-Interactive `BatchMode=yes`

| SSH Alias | Failure Mode |
|---|---|
| `10.20.5.100` (`aiphys`) | `Permission denied (publickey,password)` |
| `10.20.1.13` (`tli`) | `Permission denied (publickey,password)` (also requires legacy `ssh-rsa` host key) |
| `pasp-hpc` (`sh82@hpc.chinahpc.com:1014`) | `Permission denied (publickey)` |
| `planck-middle` / `dirac-compute` | Configured `PubkeyAuthentication no` (password-only); no active ControlMaster socket |

### 1.3 Verified GPU UUIDs & Operational Guardrails

- **`papp-gpu-bz` (`qdd10nb24a01g1`, IDLE — 7 healthy + 1 faulted):**
  - Healthy 0% util (`31593 MiB` free):
    - `GPU 0`: `GPU-c04c5976-bf6c-586b-08d4-205986a53ca5`
    - `GPU 2`: `GPU-6f09176c-1268-e1b2-140a-65699133130d`
    - `GPU 3`: `GPU-dd0dceeb-20a9-9101-acb4-a70b74ec5a6f`
    - `GPU 4`: `GPU-a4366df4-43b5-1e2e-a037-f832707736d6`
    - `GPU 5`: `GPU-101f9867-421c-5a09-43fc-fe822bf13364`
    - `GPU 6`: `GPU-57eeb3c8-a09f-b070-4e90-41a1e4e08407`
    - `GPU 7`: `GPU-39e68cd2-c919-4756-1a5f-76f1ff7a8a16`
  - **CRITICAL HARDWARE FAULT:** `qdd10nb24a01g1` **`GPU 1` (`0000:27:00.0`)** throws `Unable to determine the device handle for GPU1: Unknown Error`, yet Slurm still accounts `gres/gpu=8`. Every Slurm job wrapper on `papp-gpu-bz` MUST run an `nvidia-smi` health precheck before training/inference and cleanly trigger a transient retry if assigned the faulted card.
- **`papp-gpu-bz` (`qdd10nb24a02g1` 5 free, `qdd10nb24a09g1` 1 free):**
  - Sampled idle RTX 5090s: `GPU-7ee676b6-b33e-f4d0-a231-460056d8d318` (`a02g1`) and `GPU-f436775a-9181-a21a-ec23-f1a72a648b18` (`a09g1`), both `32109 MiB` free, 0% util, zero compute processes.
- **`papp-gpu-bz` CRITICAL MOUNT RULE:** `/home/lws` is **NOT mounted on compute nodes** (`slurmstepd: error: couldn't chdir to '/home/lws'`). All code, venvs, and Slurm `--chdir` working directories MUST reside under `/share/lws/` (e.g. `/share/lws/projects/deeph-metal`).
- **`sczd420`:** Sampled `GPU-15353abc-c6ed-25eb-9970-215ee16d2fc0` (RTX 4090, `24081 MiB` free, 0% util). Respect shared account `GrpTRES=gres/gpu=8` minus active jobs from other group members (`jyt_*`).

---

## 2. Software, DeepH Entrypoints & Critical PyArmor Constraint

| Host | Environment Path | Key Packages & CLI | Notes |
|---|---|---|---|
| `papp-gpu-bz` (user) | `/share/lws/environments/deeph` | Python 3.12.12, `deepx-pack 1.3.2`, JAX 0.11.0+cuda12, Flax 0.12.7, Optax 0.2.8, Orbax 0.12.1, `irrepx 0.5.4`, SciPy 1.18.1, h5py 3.16.0 | `deeph` CLI (`train`, `infer`, `graph`, `basis`, `model`, `jit`, `profile`) verified |
| `papp-gpu-bz` (group-readable) | `/small_file/home/deeph/work/muon-routing-ablation-20261213/envs/postfix` (also `oldjax`, `postfix2`, `precheck`, `prefix`) | Python 3.12, **`deepx-pack 1.4.3`** | Verified runnable by `lws` (`deepx, version 1.4.3`) — required for MP-12k 1.4.3 checkpoints! (`physmuon` env fails with `PermissionError` on `yaml/__init__.py` — do NOT use.) |
| `papp-gpu-bz` (DFT) | `/share/lws/environments/openmx-3.9-overlap/openmx3.9/source/openmx` | Compiled OpenMX 3.9 + `DFT_DATA19/VPS` (214 PBE19 VPS files) | Ready for generating custom Al/Cu perturbed DFT trajectories if needed |
| `sczd420` | `/data/run01/sczd420/env/python_uv/deeph` | Python 3.13.13, `deepx-pack 1.2.6`, JAX 0.9.1+cuda12, **`e3nn_jax 0.20.8`**, Flax 0.12.4, Optax 0.2.6, SciPy 1.17.1, h5py 3.16.0 | Verified `deeph infer --help`; `deeph_dock` venv adds ASE 3.28.0; `/data/run01/sczd420/software/DeepH-dock` present |
| Local Mac | `/Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python` | NumPy 2.5.5, SciPy 1.18.1, h5py 3.16.0, pytest 9.2.0 | System `python3` has NumPy/SciPy/PyYAML/PyTorch/Matplotlib/sklearn/pytest (no h5py) |

> **CRITICAL ARCHITECTURAL FINDING (PyArmor):** Installed `deepx-pack` (`1.2.6`, `1.3.2`, `1.4.3`) is **PyArmor-obfuscated** (`deepx/pyarmor_runtime_*`).
> - Standard `deeph infer` / `deeph train` works out-of-the-box for offline evaluation, T05–T07 multi-checkpoint upgrade replay, and Route C.
> - Custom research losses and iterative architectures (Route A/E HIVE-style Euler loop, Route B Fermi-window response loss, Route F occupancy feedback, Route G multi-task auxiliary heads) **cannot patch `deepx-pack` internals** and should be built on a clean open-source JAX/Flax/`e3nn_jax` (1–10M param) backbone reading the exact same HDF5 data contract.

---

## 3. Verified Datasets & Pretrained Checkpoints

### 3.1 P0 Public/Control Domain — MoS₂-500 (`sczd420`, user-owned)
- **Dataset:** `/data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft/` (501 structures, 75 atoms / 1125 orbitals each, `hamiltonian.h5`, `overlap.h5`, `POSCAR`, `info.json` with explicit `"occupation": 650` and `fermi_energy_eV`).
- **Fixed split:** `/data/run01/sczd420/work/LiWensheng/nas_deeph_hamiltonian/configs/mos2/dataset_split_mos2_v1.json` (300 train / 100 val / 100 test).
- **Pretrained 4-tier checkpoint ladder (`deepx-pack 1.2.6`, `sparrow`, identical split):**
  - `/data/run01/sczd420/work/Dingwx/MoS2_train/outputs_underfit/2026-08-14_22-49-28/model` (`12x0e+...`, 2 blocks, Test H-MAE **2.43 meV**)
  - `.../outputs_balanced/2026-08-14_22-50-20/model` (`24x0e+...`, 4 blocks, Test H-MAE **0.59 meV**)
  - `.../outputs_E/2026-08-16_02-58-07/model` (`48x0e+...`, 5 blocks, Test H-MAE **0.18 meV**)
  - `.../outputs_G/2026-08-16_02-58-07/model` (`48x0e+...`, 7 blocks, Test H-MAE **0.13 meV**)
  - *(Ready immediately for P0 T03/T05/T07 end-to-end validation.)*

### 3.2 P1 Metal Domain — MP-60k / MP-12k (`papp-gpu-bz`, group-internal READ-ONLY)
- **Ownership & Authorization Boundary:** `/small_file/home/deeph/` is owned by `deeph:deeph` (`rwxrwxr-x`, readable by `lws`). Strictly group-internal: **never copy raw data or checkpoints outside `papp-gpu-bz` or upload to public/cloud storage**.
- **Dataset:** `/small_file/home/deeph/data/MP-60k/` (~1.2 TB, **59,320 OpenMX DFT structures across 63 elements**; each structure has `hamiltonian.h5`, `overlap.h5`, `POSCAR`, `info.json` with `fermi_energy_eV` and `elements_orbital_map`).
  - *Concurrency warning:* RocksDict `*.db` graph caches can throw `os error 17` on concurrent multi-process opens — read raw `dft/` HDF5 directly or copy/shard graph caches per job.
- **MP-12k Split & Metal Coverage** (`dataset_split.json`: 6,639 train / 2,227 validate / **2,210 locked test** [targets unread]):
  - **`validate` contains 153 all-metal/intermetallic structures:**
    - **98 simple (s/p-block) metals** across 37 unique element-sets (e.g., Li, Ca, Mg, K, Al-Mg, Ga-Mg, Be-Li, Al-Li, Li-Mg, Ga-Li, Be-K, Ca-Li; many compact 1–8 atom cells with 9–60 orbitals).
    - **55 d-band metals & intermetallics** across 25 unique element-sets (e.g., elemental Cu `mp-998890` / `mp-1059259`, Al-Cu, Cu-Na, Ca-Zn, Cu-Li, Al-Cu-Li, K-Zn, Cu-Mg, Mg-Zn, Be-Cu, Cu-Ga, Al-Cu-Mg, Cu-Zn, Zn).
- **Pretrained DeepH-pack 1.4.3 Checkpoints on MP-12k** (runnable via `.../muon-routing-ablation-20261213/envs/postfix/bin/deeph`):
  - **Weaker / smaller-width Action $a$ candidates:**
    - `/small_file/home/deeph/work/muon-routing-ablation-20261213/outputs/mp12k-AdamW/2026-12-14_20-45-39/model` (`dim=256`, AdamW, Test H-MAE **1.130 meV**)
    - `/small_file/home/deeph/work/mp12k-layer-20261217/outputs/mp12k-b095-s138/2026-12-18_12-23-31/model` (`dim=256`, seed 138, Test H-MAE **0.919 meV**)
    - `/small_file/home/deeph/work/muon-routing-ablation-20261213/dim128/outputs/mp12k-A-prefix-routing-d128/2026-12-14_08-32-43/model` (`dim=128`, Test H-MAE **0.819 meV**)
  - **Stronger Action $b$ & independent-seed ensemble candidates:**
    - `/small_file/home/deeph/work/muon-routing-ablation-20261213/outputs/mp12k-A-prefix-routing/2026-12-13_21-21-59/model` (`dim=256`, Test H-MAE **0.794 meV**)
    - `/small_file/home/deeph/work/muon-routing-ablation-20261213/outputs/mp12k-C-postfix-norouting/2026-12-13_21-21-58/model` (`dim=256`, Test H-MAE **0.800 meV**)
    - `/small_file/home/deeph/work/mp12k-layer-20261217/outputs/L-base-mp12k/2026-12-17_00-08-26/model` (`dim=256`, seed 137, Test H-MAE **0.804 meV**)
    - `/small_file/home/deeph/work/mp12k-layer-20261217/outputs/mp12k-b099-s138/2026-12-18_12-23-30/model` (`dim=256`, seed 138, Test H-MAE **0.809 meV**)

### 3.3 Other Relevant Assets
- `papp-gpu-bz`: `/share/lws/projects/xdeeph/` (`CrI3`/`NiBr2` magnetic 2D insulators, keep pristine per `/share/lws/AGENTS.md`).
- `sczd420`: `/data/run01/sczd420/work/LiWensheng/nas_deeph_hamiltonian` (reusable `openmx_hdf5_blocks.py`, `band_structure.py`, `spectral_metrics.py`), `H2O` (5000), `SACADA` (428).
- `w003`: `/home/public/dftcourse3/liwensheng/autowannier-data/blind-1210/NiAl/preprocessed/` and OpenMX 3.9 / VASP 6.4.0.

---

## 4. OpenMX Valence Electron Mapping & Missing Gaps vs T01/T02

1. **MP-60k `info.json` lacks explicit `occupation`:** Resolved via `deeph_metal.data.manifest.OPENMX_PBE19_VALENCE_ELECTRONS`, extracted directly from all 63 elements' `*_PBE19*.vps` files in OpenMX 3.9 `DFT_DATA19/VPS` with H/S semicore disambiguation from `elements_orbital_map` (e.g., `Cu` 3s-semicore `[0,0,0,1,1,2]` → 19e primary / 11e alt; `Al` → 3e; `MoS2` formula reproduces `occupation=650` exactly). T03 will cross-verify `n_electrons` against `fermi_energy_eV` to `< 1 meV`.
2. **MP-12k d-band composition & MP-60k P2 open-d metal discovery (§3.1):** The 55 all-metal d-band structures in MP-12k `validate` are primarily Cu/Zn-based (filled 3d shells below $E_F$ in pure Cu/Zn). Crucially, `L-base-mp12k/model/variables.json` (`params_size = 46,161,783`) covers all **63 elements** including every open-d transition metal, and scanning MP-60k outside MP-12k `train`+`test` reveals **92 open-d elemental metals** (`Ti`: 9, `W`: 8, `Mo`: 8, `Sc`: 8, `Ta`: 8, `Zr`: 6, `Re`: 5, `Cr`: 5, `Nb`: 5, `Hf`: 4, `Rh`: 4, `Os`: 4, `Tc`: 3, `Pt`: 3, `V`: 3, `Ir`: 2, `Mn`: 2, `Ru`: 2, `Fe`: 1, `Pd`: 1, `Y`: 1) plus **5,141 open-d all-metal intermetallics/alloys** (`Be-Ni`, `Be-Ti`, `Al-V`, `Al-Ti`, `Be-Pd`, `Al-Co`, `Al-Ni`, `Li-Pt`, etc.). This provides an immediate, leakage-free **P2 open-d metal dev domain**, and can be further supplemented with 20–40 OpenMX 3.9 perturbed Al + Ni/Pd/Ti snapshots.
3. **Verified `deeph infer --dry-run` contracts (both clusters):**
   - `papp-gpu-bz` (`deepx-pack 1.4.3`, `.../muon-routing-ablation-20261213/envs/postfix/bin/deeph`): requires `[infer]` (rejects legacy `[process.infer]` and `augment_*`), `[data.dataloader]`, and `jax_memory_preallocate_percent`. Verified `[done] Configuration is valid` on symlinked `mp-998890` (Cu) with `storage_type = "memory"` (avoids RocksDict `.deepx-open.lock` contention).
   - `sczd420` (`deepx-pack 1.2.6`, `/data/run01/sczd420/env/python_uv/deeph/bin/deeph`): requires `[process.infer]` and `[process.infer.dataloader]`. Verified `✓ Configuration is valid` for both `outputs_underfit` and `outputs_G` on MoS₂ validate structure `940`.
3. **Missing P0 monolayer graphene dataset:** MoS₂-500 is ready on `sczd420`; public monolayer graphene from DeepH-E3/Zenodo can be fetched later if desired.
4. **No pretrained HIVE/Loop checkpoint exists:** T05–T07 run immediately via existing MP-12k (1.4.3) and MoS₂ (1.2.6) checkpoint ladders; T08 will train a compact JAX/Flax/`e3nn_jax` HIVE-style model + matched direct baseline.
5. **Group authorization confirmation:** Confirm with group that read-only inference on `/small_file/home/deeph/{data/MP-60k,work/mp12k-layer-20261217,work/muon-routing-ablation-20261213}` is authorized for this internal study.

---

## 5. Recommended Primary Execution Architecture (>5 GPUs)

- **Primary workspace:** `papp-gpu-bz:/share/lws/projects/deeph-metal` (synced from local git repo; never `/home/lws`).
- **Pooled GPU fleet (16–18 GPUs immediately, up to ~21 GPUs):**
  - **Pool A (`papp-gpu-bz`, Slurm, 13 healthy free RTX 5090s):** Primary MP-12k inference (T05–T07), T04 5090 profiling, and parallel single-GPU JAX training runs (`T08`, `T10`, `T18`, `T21`, `T24`) with GPU-health precheck guarding against `a01g1` GPU1.
  - **Pool B (`sczd420`, Slurm, 3–5 free RTX 4090s, cap 8 minus labmate jobs):** P0 MoS₂-500 inference/eval (`outputs_underfit`..`outputs_G`) and parallel seeds/ablations (`e3nn_jax` preinstalled).
  - **Pool C (`w003`, PBS CPU, 15 TiB free):** Optional OpenMX 3.9 DFT generation for Al/d-metal strain & MD trajectories + dense k-mesh FP64 validation.
