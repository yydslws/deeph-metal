# `deeph-metal` — DeepH Metal Electronic Structure Research Campaign

Multi-host GPU campaign orchestrator, offline spectral physics evaluator, and parent-grouped data contract for evaluating and improving DeepH predictions on periodic metals.

## Repository Layout

```text
configs/
  local.example.yaml     # Committed cluster/path template (copy to gitignored configs/local.yaml)
  campaign.yaml          # Concrete T01–T26 DAG, 3-tier GPU·h caps (1440 total), gates & policies
src/deeph_metal/
  campaign/              # SQLite leases, multi-backend pooling (mock / local_nvidia / slurm),
                         # orphan recovery, OOM reconfig, 3-tier billing, reporting & CLI
  data/                  # T02 parent-grouped manifest.csv & split.json contract
  physics/               # T03 offline non-orthogonal eigensolver, near-Fermi metrics & plots
tools/
  campaign.py            # Unified CLI entrypoint (§6.1.3)
tests/
  test_campaign.py       # Offline scheduler, lease, fault-injection & Slurm guardrail tests
  test_data_manifest.py  # Split leakage & electron-count verification tests
  test_physics_eval.py   # Gauge invariance, degeneracy rotation & two-level analytical tests
reports/
  preflight.md           # T01 inventory & cluster readiness
  status.md              # Auto-generated queue, lease & 3-tier budget ledger
  decision.md            # Auto-generated stage gate & route decision record
```

## Multi-Host GPU Pooling (>5 GPUs)

`max_workers: auto` dynamically discovers all authorized healthy idle GPUs across configured backends (not capped at 5):

- **`papp-gpu-bz` (Primary, RTX 5090 32 GB, Slurm)**:
  - All Slurm jobs enforce `--chdir=/share/lws/projects/deeph-metal` (because `/home/lws` is not mounted on compute nodes).
  - Every sbatch script runs a GPU-health precheck guarding against faulted `qdd10nb24a01g1` GPU1 (`0000:27:00.0`), exiting with code `86` for clean transient retry without poisoning runs.
- **`sczd420` (Secondary, RTX 4090 24 GB, Slurm)**:
  - Strictly honors `GrpTRES=gres/gpu=8` minus active/pending jobs from labmates (`jyt_*`).
  - Never touches or cancels any Slurm job not launched by this scheduler (`dhm_` prefix + SQLite ownership).
- **`local_nvidia` / `mock`**: bare-metal `nvidia-smi` UUID pinning and deterministic virtual slots for testing.

## Quickstart Commands (§6.1.3)

```bash
# Run offline scheduler & fault-injection test suite
python3 -m pytest -q tests/test_campaign.py

# Preflight & dry-run plan validation (T01–T26, 1440 GPU·h 3-tier caps)
python3 tools/campaign.py preflight --config configs/campaign.yaml
python3 tools/campaign.py plan --config configs/campaign.yaml --dry-run

# Smoke tests (billed strictly to T04; supports 1, 2, 5, or >5 GPUs)
python3 tools/campaign.py smoke --config configs/campaign.yaml --workers 1
python3 tools/campaign.py smoke --config configs/campaign.yaml --workers 2

# Run multi-host scheduler (auto uses all healthy idle GPUs)
python3 tools/campaign.py run --config configs/campaign.yaml --workers auto --resume

# Live monitoring & control from another terminal
python3 tools/campaign.py status --config configs/campaign.yaml
python3 tools/campaign.py report --config configs/campaign.yaml
python3 tools/campaign.py drain --config configs/campaign.yaml
python3 tools/campaign.py pause --config configs/campaign.yaml --run-id <RUN_ID>
python3 tools/campaign.py resume --config configs/campaign.yaml --run-id <RUN_ID>
python3 tools/campaign.py retry --config configs/campaign.yaml --run-id <RUN_ID>
python3 tools/campaign.py unlock-test --config configs/campaign.yaml --reason "Frozen after T16/T17"
```

## Guardrails & Data Protection

- **Group-internal datasets (`/small_file/home/deeph/`)** on `papp-gpu-bz` are strictly read-only and never exported off-cluster (`allow_cloud: false`, `allow_export: false`).
- **Locked test split (`test_locked: true`)**: `T15` remains blocked and test-split reads raise `PermissionError` until model, seeds, thresholds, `T16`, and `T17` are frozen and `unlock-test` is explicitly invoked.
- **3-tier budget ledger**: `P0: 38`, `P1: 196` (including `T18/T21/T24 <= 30` each), `P2: 270`, `P3: 360` (`max_p3_directions: 2`), `P4: 576`, Total `1440 GPU·h`. All compute, compile, eval, retry, failure, and smoke time is billed monotonically.
