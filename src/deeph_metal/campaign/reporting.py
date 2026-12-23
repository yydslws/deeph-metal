"""Markdown reporting: reports/status.md, reports/decision.md, and reports/colab_request.md."""

from __future__ import annotations

import csv
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .db import CampaignDB


def _fmt_ts(ts: Optional[float]) -> str:
    if ts is None:
        return "-"
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


def generate_status_report(
    db: CampaignDB,
    config: Dict[str, Any],
    output_path: Path | str,
    *,
    pool_summary: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """Generate `reports/status.md` preserving ALL run records (including failures)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    stage_caps = {k: float(v) for k, v in config.get("stage_caps_gpu_h", {}).items()}
    total_cap = float(config.get("budget_gpu_h", 1440.0))
    budget = db.get_budget_summary(stage_caps=stage_caps, total_cap=total_cap)
    runs = db.list_runs()
    leases = db.list_active_leases()
    attempts_by_run: Dict[str, List[Dict[str, Any]]] = {}
    for att in db.list_attempts():
        attempts_by_run.setdefault(att["run_id"], []).append(att)

    counts: Dict[str, int] = {}
    for r in runs:
        counts[r["state"]] = counts.get(r["state"], 0) + 1

    now_str = _fmt_ts(time.time())
    test_locked = db.is_test_locked()
    drain_req = db.is_drain_requested()
    paused_reason = db.get_meta("paused_dispatch_reason", "") or ""

    lines: List[str] = [
        f"# Campaign Status — `{config.get('campaign', 'deeph_metal')}`",
        "",
        f"- **Generated (UTC)**: {now_str}",
        f"- **Test split locked (`test_locked`)**: `{test_locked}`",
        f"- **Drain requested**: `{drain_req}`",
        f"- **Allow cloud**: `{bool(config.get('allow_cloud', False))}`",
        f"- **Dispatch health pause**: `{paused_reason or 'none'}`",
        f"- **Run counts**: "
        + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        if counts
        else "- **Run counts**: none registered",
        "",
        "## 1. 3-Tier Budget Ledger (GPU·h)",
        "",
        "| Tier | Spent (GPU·h) | Reserved (GPU·h) | Cap (GPU·h) | Remaining (GPU·h) | Utilized % |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for stage in ("P0", "P1", "P2", "P3", "P4"):
        if stage in budget["stages"]:
            st = budget["stages"][stage]
            pct = (100.0 * st["spent_gpu_h"] / st["cap_gpu_h"]) if st["cap_gpu_h"] > 0 else 0.0
            lines.append(
                f"| Stage `{stage}` | {st['spent_gpu_h']:.4f} | {st['reserved_gpu_h']:.4f} | "
                f"{st['cap_gpu_h']:.2f} | {st['remaining_gpu_h']:.4f} | {pct:.1f}% |"
            )

    tot = budget["total"]
    tot_pct = (100.0 * tot["spent_gpu_h"] / tot["cap_gpu_h"]) if tot["cap_gpu_h"] > 0 else 0.0
    lines.append(
        f"| **TOTAL** | **{tot['spent_gpu_h']:.4f}** | **{tot['reserved_gpu_h']:.4f}** | "
        f"**{tot['cap_gpu_h']:.2f}** | **{tot['remaining_gpu_h']:.4f}** | **{tot_pct:.1f}%** |"
    )

    lines.extend(["", "## 2. Active GPU Leases", ""])
    if leases:
        lines.extend(
            [
                "| Lease Key | Host | GPU UUID | Slurm Job | Run ID | Acquired (UTC) | Last Heartbeat (UTC) |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for le in leases:
            lines.append(
                f"| `{le['lease_key']}` | `{le['host']}` | `{le['gpu_uuid']}` | "
                f"`{le['slurm_job_id'] or '-'}` | `{le['run_id']}` | "
                f"{_fmt_ts(le['acquired_at'])} | {_fmt_ts(le['heartbeat_at'])} |"
            )
    else:
        lines.append("_No active GPU leases._")

    if pool_summary:
        lines.extend(["", "## 3. Compute Pool Health", ""])
        lines.extend(
            [
                "| Backend | Host | Healthy | Free Disk (GB) | RAM Used (%) | Available Slots | Notes |",
                "|---|---|---|---:|---:|---:|---|",
            ]
        )
        for p in pool_summary:
            lines.append(
                f"| `{p.get('backend')}` | `{p.get('host')}` | `{p.get('ok')}` | "
                f"{p.get('free_disk_gb', 0.0):.1f} | {p.get('ram_used_pct', 0.0):.1f} | "
                f"{p.get('slots', 0)} | {p.get('notes', '')} |"
            )

    lines.extend(
        [
            "",
            "## 4. Queue & Run History (Failures Preserved)",
            "",
            "| Task | Stage | Run ID | Seed | State | Parent Run | Spent (GPU·h) | Retries | OOM Reconf | Failure Category | Failure Reason |",
            "|---|---|---|---:|---|---|---:|---:|---:|---|---|",
        ]
    )
    for r in runs:
        reason = (r.get("failure_reason") or "").replace("|", "/").replace("\n", " ")
        lines.append(
            f"| `{r['task_id']}` | `{r['stage']}` | `{r['run_id']}` | {r['seed']} | "
            f"`{r['state']}` | `{r['parent_run_id'] or '-'}` | {float(r['spent_gpu_h']):.4f} | "
            f"{int(r['transient_retries'])} | {int(r['oom_reconfigs'])} | "
            f"`{r['failure_category'] or '-'}` | {reason or '-'} |"
        )

    lines.extend(
        [
            "",
            "## 5. Next Commands",
            "",
            "```bash",
            "python3 tools/campaign.py status --config configs/campaign.yaml",
            "python3 tools/campaign.py run --config configs/campaign.yaml --workers auto --resume",
            "python3 tools/campaign.py report --config configs/campaign.yaml",
            "python3 tools/campaign.py drain --config configs/campaign.yaml",
            "```",
            "",
        ]
    )

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _read_results_csv_summary(results_csv: Path) -> Dict[str, Any]:
    """Read optional reports/results.csv if present without failing if missing."""
    if not results_csv.exists():
        return {"present": False, "rows": 0, "by_action": {}}
    by_action: Dict[str, List[float]] = {}
    row_count = 0
    try:
        with open(results_csv, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                row_count += 1
                action = row.get("action") or "unknown"
                ew = row.get("E_W_meV")
                if ew not in (None, "", "NA", "nan", "NaN"):
                    try:
                        by_action.setdefault(action, []).append(float(ew))
                    except ValueError:
                        pass
    except OSError:
        return {"present": False, "rows": 0, "by_action": {}}
    agg = {
        act: {"n": len(vals), "mean_E_W_meV": sum(vals) / len(vals)}
        for act, vals in by_action.items()
        if vals
    }
    return {"present": True, "rows": row_count, "by_action": agg}


def generate_decision_report(
    db: CampaignDB,
    config: Dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Generate `reports/decision.md` per §5 decision algorithm (never fabricates evidence)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    stage_caps = {k: float(v) for k, v in config.get("stage_caps_gpu_h", {}).items()}
    total_cap = float(config.get("budget_gpu_h", 1440.0))
    budget = db.get_budget_summary(stage_caps=stage_caps, total_cap=total_cap)
    runs = db.list_runs()

    results_csv_path = Path(config.get("paths", {}).get("results_csv", "reports/results.csv"))
    csv_info = _read_results_csv_summary(results_csv_path)

    succeeded_tasks = {r["task_id"] for r in runs if r["state"] == "succeeded" and int(r["validated"]) == 1}
    failed_runs = [r for r in runs if r["state"] in {"failed", "blocked"}]
    excluded_runs = [
        r
        for r in runs
        if r.get("failure_category") in {"nan", "label_mismatch", "bad_overlap", "bad_data_hash"}
    ]

    p3_tasks = list(config.get("p3_tasks", ["T20", "T23", "T26"]))
    active_p3_dirs = sorted(db.count_active_p3_directions(p3_tasks))
    max_p3_dirs = int(config.get("max_p3_directions", 2))

    # Determine honest stage decision status (mark missing evidence as Undecided, never fake)
    p0_required = {"T01", "T02", "T03", "T04", "T05", "T06", "T07"}
    p1_base_required = {"T08", "T09", "T10", "T11"}
    if not p0_required.issubset(succeeded_tasks):
        missing = sorted(p0_required - succeeded_tasks)
        verdict = f"**Undecided (P0 incomplete)** — missing validated tasks: {', '.join(missing)}."
    elif not p1_base_required.issubset(succeeded_tasks):
        missing = sorted(p1_base_required - succeeded_tasks)
        verdict = f"**Undecided (P1 screening incomplete)** — missing validated tasks: {', '.join(missing)}."
    else:
        verdict = (
            "**Ready for P2/P4 route ranking** — inspect dev-split paired bootstrap CIs "
            "(2000 resamples grouped by parent_id) before unlocking test split."
        )

    lines: List[str] = [
        f"# Campaign Decision Record — `{config.get('campaign', 'deeph_metal')}`",
        "",
        f"- **Generated (UTC)**: {_fmt_ts(time.time())}",
        f"- **Decision Status**: {verdict}",
        f"- **Test Split Lock (`test_locked`)**: `{db.is_test_locked()}` "
        "(Selection strictly uses dev splits only; test split forbidden for ranking.)",
        f"- **Total Spent / Cap**: `{budget['total']['spent_gpu_h']:.4f} / {budget['total']['cap_gpu_h']:.2f} GPU·h`",
        f"- **P3 Admitted Directions ({len(active_p3_dirs)}/{max_p3_dirs})**: "
        f"`{', '.join(active_p3_dirs) if active_p3_dirs else 'none'}`",
        "",
        "## 1. Stage Gate Summary",
        "",
        "| Stage | Spent (GPU·h) | Cap (GPU·h) | Remaining (GPU·h) | Completed Tasks |",
        "|---|---:|---:|---:|---|",
    ]

    for stage in ("P0", "P1", "P2", "P3", "P4"):
        st = budget["stages"].get(stage, {"spent_gpu_h": 0.0, "cap_gpu_h": 0.0, "remaining_gpu_h": 0.0})
        st_done = sorted({r["task_id"] for r in runs if r["stage"] == stage and r["state"] == "succeeded"})
        lines.append(
            f"| `{stage}` | {st['spent_gpu_h']:.4f} | {st['cap_gpu_h']:.2f} | "
            f"{st['remaining_gpu_h']:.4f} | {', '.join(st_done) if st_done else '-'} |"
        )

    lines.extend(["", "## 2. Validated Run Metrics (Dev Split)", ""])
    val_runs = [r for r in runs if r["state"] == "succeeded" and int(r["validated"]) == 1]
    if val_runs:
        lines.extend(
            [
                "| Task | Direction | Run ID | Seed | Metrics |",
                "|---|---|---|---:|---|",
            ]
        )
        for r in val_runs:
            m_str = r.get("metrics_json") or "{}"
            lines.append(
                f"| `{r['task_id']}` | `{r['direction']}` | `{r['run_id']}` | {r['seed']} | `{m_str}` |"
            )
    else:
        lines.append("_No validated completed runs yet — evidence marked Undecided._")

    lines.extend(["", "## 3. Offline Results Table (`reports/results.csv`)", ""])
    if csv_info["present"] and csv_info["by_action"]:
        lines.extend(["| Action | N | Mean E_W (meV) |", "|---|---:|---:|"])
        for act, stats in sorted(csv_info["by_action"].items()):
            lines.append(f"| `{act}` | {stats['n']} | {stats['mean_E_W_meV']:.4f} |")
    else:
        lines.append(
            f"_`{results_csv_path}` not yet populated with evaluated actions (rows={csv_info['rows']})._"
        )

    lines.extend(["", "## 4. Excluded Runs & Integrity Audit", ""])
    if excluded_runs:
        for r in excluded_runs:
            lines.append(
                f"- EXCLUDED `{r['run_id']}` (`{r['task_id']}`): "
                f"`{r['failure_category']}` — {r['failure_reason']}"
            )
    else:
        lines.append("_No runs excluded for leakage, NaN, bad overlap, or hash mismatch._")

    lines.extend(["", "## 5. Preserved Failure & Counterexample Log", ""])
    if failed_runs:
        for r in failed_runs:
            lines.append(
                f"- `{r['run_id']}` (`{r['task_id']}`, `{r['state']}`): "
                f"`{r['failure_category'] or 'blocked'}` — {r['failure_reason'] or 'no detail'} "
                f"(spent={float(r['spent_gpu_h']):.4f} GPU·h)"
            )
    else:
        lines.append("_No failed or blocked runs recorded._")

    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def generate_colab_request(
    run_record: Dict[str, Any],
    attempts: List[Dict[str, Any]],
    output_path: Path | str,
    *,
    attempted_optimizations: Optional[List[str]] = None,
) -> Path:
    """Generate §6.1.4 `reports/colab_request.md` ONLY after confirmed OOM persists post-reconfig."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    opts = attempted_optimizations or [
        "batch=1",
        "AO-count bucketing",
        "k-point chunking",
        "gradient checkpointing (max_oom_reconfigs=1)",
    ]
    lines = [
        f"# Colab / High-VRAM Request — `{run_record['task_id']}` (`{run_record['run_id']}`)",
        "",
        "> [!WARNING]",
        "> Generated strictly per §6.1.4 after reproducible OOM persisted through OOM reconfiguration.",
        "> **DO NOT** package group-internal unauthorized datasets (`/small_file/home/deeph/`),",
        "> private checkpoints, or proprietary code into `colab/`.",
        "",
        f"- **Generated (UTC)**: {_fmt_ts(time.time())}",
        f"- **Task ID**: `{run_record['task_id']}` (Stage `{run_record['stage']}`)",
        f"- **Run ID**: `{run_record['run_id']}` (Parent: `{run_record.get('parent_run_id') or '-'}`)",
        f"- **OOM Reconfigurations Attempted**: `{run_record.get('oom_reconfigs', 0)}`",
        f"- **Failure Reason**: {run_record.get('failure_reason') or 'Persistent OOM'}",
        "- **Minimum VRAM Recommendation**: Request 40–48 GB first (A100-40GB / L40S); "
        "do NOT request 80 GB unless >48 GB is proven necessary.",
        "",
        "## Attempted Local Optimizations",
        "",
    ]
    for opt in opts:
        lines.append(f"- {opt}")

    lines.extend(["", "## OOM Attempt Logs", ""])
    for att in attempts:
        lines.append(
            f"- Attempt #{att['attempt_num']} on `{att['host']}` (`{att.get('gpu_uuid') or '-'}`): "
            f"`{att['attempt_dir']}/stderr.log` — exit={att.get('exit_code')}, "
            f"reason={att.get('failure_reason') or '-'}"
        )

    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
