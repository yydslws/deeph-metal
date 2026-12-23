# Campaign Status — `deeph_metal_multi_gpu`

- **Generated (UTC)**: 2026-12-23 12:05:18Z
- **Test split locked (`test_locked`)**: `True`
- **Drain requested**: `False`
- **Allow cloud**: `False`
- **Dispatch health pause**: `none`
- **Run counts**: none registered

## 1. 3-Tier Budget Ledger (GPU·h)

| Tier | Spent (GPU·h) | Reserved (GPU·h) | Cap (GPU·h) | Remaining (GPU·h) | Utilized % |
|---|---:|---:|---:|---:|---:|
| Stage `P0` | 0.1658 | 0.0000 | 38.00 | 37.8342 | 0.4% |
| Stage `P1` | 0.0000 | 0.0000 | 196.00 | 196.0000 | 0.0% |
| Stage `P2` | 0.0000 | 0.0000 | 270.00 | 270.0000 | 0.0% |
| Stage `P3` | 0.0000 | 0.0000 | 360.00 | 360.0000 | 0.0% |
| Stage `P4` | 0.0000 | 0.0000 | 576.00 | 576.0000 | 0.0% |
| **TOTAL** | **0.1658** | **0.0000** | **1440.00** | **1439.8342** | **0.0%** |

## 2. Active GPU Leases

_No active GPU leases._

## 4. Queue & Run History (Failures Preserved)

| Task | Stage | Run ID | Seed | State | Parent Run | Spent (GPU·h) | Retries | OOM Reconf | Failure Category | Failure Reason |
|---|---|---|---:|---|---|---:|---:|---:|---|---|

## 5. Next Commands

```bash
python3 tools/campaign.py status --config configs/campaign.yaml
python3 tools/campaign.py run --config configs/campaign.yaml --workers auto --resume
python3 tools/campaign.py report --config configs/campaign.yaml
python3 tools/campaign.py drain --config configs/campaign.yaml
```
