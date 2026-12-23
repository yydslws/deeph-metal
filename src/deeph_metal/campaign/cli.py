"""Unified CLI entrypoint for `tools/campaign.py` matching §6.1.3 contract."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .db import CampaignDB
from .reporting import generate_decision_report, generate_status_report
from .scheduler import (
    STAGE_ORDER,
    CampaignScheduler,
    build_backend_pool_from_config,
    load_campaign_config,
)


def _cmd_preflight(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(cfg, backend_override=args.backend)
    health_cfg = cfg.get("health", {})
    health = pool.check_all_health(
        min_free_disk_gb=float(health_cfg.get("min_free_disk_gb", 20.0)),
        max_ram_percent=float(health_cfg.get("max_ram_percent", 92.0)),
    )
    slots = pool.discover_all_slots()

    # Check local git status
    repo_root = Path(cfg.get("_repo_root", "."))
    git_res = subprocess.run(
        ["git", "status", "--short"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    usage = shutil.disk_usage(repo_root)
    payload = {
        "campaign": cfg.get("campaign"),
        "python": platform.python_version(),
        "repo_root": str(repo_root),
        "git_dirty_lines": len([l for l in git_res.stdout.splitlines() if l.strip()]) if git_res.returncode == 0 else -1,
        "local_free_disk_gb": round(usage.free / (1024**3), 2),
        "allow_cloud": bool(cfg.get("allow_cloud", False)),
        "test_locked": bool(cfg.get("test_locked", True)),
        "backends": {
            name: {
                "host": h.host,
                "ok": h.ok,
                "free_disk_gb": round(h.free_disk_gb, 2),
                "ram_used_pct": round(h.ram_used_pct, 1),
                "driver_ok": h.driver_ok,
                "reasons": h.reasons,
            }
            for name, h in health.items()
        },
        "discovered_idle_slots": len(slots),
        "slots": [
            {
                "host": s.host,
                "backend": s.backend_name,
                "gpu_uuid": s.gpu_uuid,
                "model": s.model_name,
                "vram_gb": round(s.vram_total_gb, 1),
            }
            for s in slots
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== Preflight: {payload['campaign']} ===")
        print(f"Repo: {payload['repo_root']} | Python: {payload['python']} | Local disk free: {payload['local_free_disk_gb']} GB")
        print(f"allow_cloud={payload['allow_cloud']} | test_locked={payload['test_locked']}")
        for name, info in payload["backends"].items():
            status = "OK" if info["ok"] else f"DEGRADED ({'; '.join(info['reasons'])})"
            print(f"  Backend `{name}` ({info['host']}): {status} | disk={info['free_disk_gb']} GB | ram={info['ram_used_pct']}%")
        print(f"Discovered healthy idle GPU slots: {payload['discovered_idle_slots']}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(cfg, backend_override="mock")
    db = CampaignDB(":memory:") if args.dry_run else None
    sched = CampaignScheduler(cfg, db=db, pool=pool)
    specs = sched.build_run_specs()

    if not args.dry_run:
        sync_info = sched.sync_plan_to_db()
    else:
        sync_info = {"dry_run": True, "total_specs": len(specs)}

    stage_caps = cfg.get("stage_caps_gpu_h", {})
    payload = {
        "campaign": cfg.get("campaign"),
        "dry_run": bool(args.dry_run),
        "max_workers": cfg.get("max_workers"),
        "budget_gpu_h": cfg.get("budget_gpu_h"),
        "stage_caps_gpu_h": stage_caps,
        "probe_tasks": cfg.get("probe_tasks"),
        "probe_cap_each_gpu_h": cfg.get("probe_cap_each_gpu_h"),
        "max_p3_directions": cfg.get("max_p3_directions"),
        "test_locked": bool(cfg.get("test_locked", True)),
        "allow_cloud": bool(cfg.get("allow_cloud", False)),
        "task_count": len(cfg.get("tasks", [])),
        "expanded_runs": len(specs),
        "sync": sync_info,
        "runs": [
            {
                "task_id": s["task_id"],
                "stage": s["stage"],
                "seed": s["seed"],
                "run_id": s["run_id"],
                "budget_cap_gpu_h": s["budget_cap_gpu_h"],
                "deps": s["deps"],
                "uses_test_split": s["uses_test_split"],
            }
            for s in specs
        ],
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== Campaign Plan ({'DRY-RUN' if args.dry_run else 'SYNCED'}): {payload['campaign']} ===")
        print(
            f"Tasks: {payload['task_count']} | Expanded runs: {payload['expanded_runs']} | "
            f"max_workers={payload['max_workers']} | budget={payload['budget_gpu_h']} GPU·h | "
            f"test_locked={payload['test_locked']} | allow_cloud={payload['allow_cloud']}"
        )
        print("Stage caps (GPU·h): " + ", ".join(f"{k}={v}" for k, v in sorted(stage_caps.items(), key=lambda x: STAGE_ORDER.get(x[0], 99))))
        print(f"{'Task':<6} {'Stage':<5} {'Seed':<4} {'Cap(h)':>7} {'Test':<5} {'Deps':<16} {'Run ID'}")
        print("-" * 78)
        for s in specs:
            deps_str = ",".join(s["deps"]) if s["deps"] else "-"
            test_str = "LOCK" if s["uses_test_split"] else "-"
            print(
                f"{s['task_id']:<6} {s['stage']:<5} {s['seed']:<4} "
                f"{s['budget_cap_gpu_h']:>7.1f} {test_str:<5} {deps_str:<16} {s['run_id']}"
            )
    sched.db.close()
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(
        cfg,
        backend_override=args.backend,
        mock_slots=max(args.workers, 5),
    )
    sched = CampaignScheduler(cfg, pool=pool)
    res = sched.run_smoke(workers=args.workers)
    sched.db.close()
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    workers: int | str = args.workers
    mock_slots = int(workers) if str(workers).isdigit() else 5
    pool = build_backend_pool_from_config(cfg, backend_override=args.backend, mock_slots=mock_slots)
    sched = CampaignScheduler(cfg, pool=pool)
    res = sched.run_loop(
        workers=workers,
        resume=args.resume,
        poll_interval_seconds=args.poll_interval,
    )
    sched.db.close()
    print(
        json.dumps(
            {
                "cycles": res["cycles"],
                "orphans": res["orphans"],
                "budget_total": res["budget"]["total"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(cfg, backend_override="mock")
    sched = CampaignScheduler(cfg, pool=pool)
    budget = sched.db.get_budget_summary(sched.stage_caps, sched.total_cap)
    runs = sched.db.list_runs()
    leases = sched.db.list_active_leases()
    counts: Dict[str, int] = {}
    for r in runs:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    payload = {
        "campaign": cfg.get("campaign"),
        "test_locked": sched.db.is_test_locked(),
        "drain_requested": sched.db.is_drain_requested(),
        "counts": counts,
        "active_leases": len(leases),
        "budget": budget,
    }
    sched.db.close()
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Campaign: {payload['campaign']} | test_locked={payload['test_locked']} | drain={payload['drain_requested']}")
        print(f"Runs: {counts} | Active GPU leases: {len(leases)}")
        tot = budget["total"]
        print(
            f"Total budget: spent={tot['spent_gpu_h']:.4f}, reserved={tot['reserved_gpu_h']:.4f}, "
            f"cap={tot['cap_gpu_h']:.2f}, remaining={tot['remaining_gpu_h']:.4f} GPU·h"
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(cfg, backend_override="mock")
    sched = CampaignScheduler(cfg, pool=pool)
    status_p = generate_status_report(sched.db, cfg, sched.reports_dir / "status.md")
    decision_p = generate_decision_report(sched.db, cfg, sched.reports_dir / "decision.md")
    sched.db.close()
    print(f"Wrote {status_p}")
    print(f"Wrote {decision_p}")
    return 0


def _cmd_drain(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(cfg, backend_override="mock")
    sched = CampaignScheduler(cfg, pool=pool)
    sched.db.set_drain_requested(True)
    sched.db.close()
    print("Drain requested: scheduler will stop dispatching new runs and exit once in-flight runs save and finish.")
    return 0


def _cmd_pause(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(cfg, backend_override="mock")
    sched = CampaignScheduler(cfg, pool=pool)
    ok = sched.db.pause_run(args.run_id)
    sched.db.close()
    if not ok:
        print(f"Run not found: {args.run_id}", file=sys.stderr)
        return 1
    print(f"Paused run {args.run_id}")
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(cfg, backend_override="mock")
    sched = CampaignScheduler(cfg, pool=pool)
    if args.run_id:
        ok = sched.db.resume_run(args.run_id)
        sched.db.close()
        if not ok:
            print(f"Run not found: {args.run_id}", file=sys.stderr)
            return 1
        print(f"Resumed run {args.run_id}")
    else:
        sched.db.set_drain_requested(False)
        sched.db.close()
        print("Cleared campaign drain flag.")
    return 0


def _cmd_retry(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(cfg, backend_override="mock")
    sched = CampaignScheduler(cfg, pool=pool)
    ok = sched.db.retry_run(args.run_id)
    sched.db.close()
    if not ok:
        print(f"Cannot retry run `{args.run_id}` (not found or not failed/blocked/cancelled)", file=sys.stderr)
        return 1
    print(f"Re-queued run {args.run_id} (prior attempt & billing history preserved).")
    return 0


def _cmd_unlock_test(args: argparse.Namespace) -> int:
    cfg = load_campaign_config(args.config, args.local_config)
    pool = build_backend_pool_from_config(cfg, backend_override="mock")
    sched = CampaignScheduler(cfg, pool=pool)
    try:
        sched.unlock_test(reason=args.reason, force=args.force)
    except RuntimeError as exc:
        sched.db.close()
        print(str(exc), file=sys.stderr)
        return 1
    sched.db.close()
    print(f"Unlocked test split (reason={args.reason!r}).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tools/campaign.py",
        description="DeepH Metal Research Campaign Scheduler & Multi-Host GPU Orchestrator",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default="configs/campaign.yaml", help="Path to campaign.yaml")
        p.add_argument("--local-config", default=None, help="Optional path to local.yaml")

    p_pre = sub.add_parser("preflight", help="Inspect git, disk, backends, and idle GPUs")
    add_common(p_pre)
    p_pre.add_argument("--backend", default=None, choices=["mock", "auto"])
    p_pre.add_argument("--json", action="store_true")
    p_pre.set_defaults(func=_cmd_preflight)

    p_plan = sub.add_parser("plan", help="Validate DAG, budgets, and print/sync expanded runs")
    add_common(p_plan)
    p_plan.add_argument("--dry-run", action="store_true", help="Validate without modifying SQLite")
    p_plan.add_argument("--json", action="store_true")
    p_plan.set_defaults(func=_cmd_plan)

    p_smoke = sub.add_parser("smoke", help="Run N-GPU isolated smoke test billed to T04")
    add_common(p_smoke)
    p_smoke.add_argument("--workers", type=int, default=1, help="Number of concurrent GPUs")
    p_smoke.add_argument("--backend", default=None, choices=["mock", "auto"])
    p_smoke.set_defaults(func=_cmd_smoke)

    p_run = sub.add_parser("run", help="Run single-supervisor campaign scheduler loop")
    add_common(p_run)
    p_run.add_argument("--workers", default="auto", help="Max concurrent GPU workers (integer or 'auto')")
    p_run.add_argument("--resume", action="store_true", help="Adopt live orphans and skip verified succeeded runs")
    p_run.add_argument("--backend", default=None, choices=["mock", "auto"])
    p_run.add_argument("--poll-interval", type=float, default=5.0)
    p_run.set_defaults(func=_cmd_run)

    p_status = sub.add_parser("status", help="Show queue, leases, and 3-tier budget status")
    add_common(p_status)
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_status)

    p_rep = sub.add_parser("report", help="Generate reports/status.md and reports/decision.md")
    add_common(p_rep)
    p_rep.set_defaults(func=_cmd_report)

    p_drain = sub.add_parser("drain", help="Stop dispatching new jobs and wait for in-flight jobs")
    add_common(p_drain)
    p_drain.set_defaults(func=_cmd_drain)

    p_pause = sub.add_parser("pause", help="Pause a specific run_id")
    add_common(p_pause)
    p_pause.add_argument("--run-id", required=True)
    p_pause.set_defaults(func=_cmd_pause)

    p_res = sub.add_parser("resume", help="Resume a specific run_id (or clear drain flag if omitted)")
    add_common(p_res)
    p_res.add_argument("--run-id", default=None)
    p_res.set_defaults(func=_cmd_resume)

    p_ret = sub.add_parser("retry", help="Retry a specific failed/blocked run_id keeping history")
    add_common(p_ret)
    p_ret.add_argument("--run-id", required=True)
    p_ret.set_defaults(func=_cmd_retry)

    p_unl = sub.add_parser("unlock-test", help="Explicitly unlock frozen test split for T15")
    add_common(p_unl)
    p_unl.add_argument("--reason", required=True, help="Audit reason documenting frozen model/seeds/thresholds")
    p_unl.add_argument("--force", action="store_true", help="Override T14/T16/T17 prerequisite check")
    p_unl.set_defaults(func=_cmd_unlock_test)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
