"""Deterministic offline test suite for the DeepH metal campaign scheduler & multi-host pool."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from deeph_metal.campaign.backends import (
    FAULTED_GPU_PRECHECK_EXIT_CODE,
    BackendPool,
    HostHealth,
    JobHandle,
    LaunchSpec,
    LocalNvidiaBackend,
    MockBackend,
    SlurmBackend,
)
from deeph_metal.campaign.db import (
    CampaignDB,
    SupervisorLock,
    SupervisorLockError,
    assert_test_split_readable,
)
from deeph_metal.campaign.monitor import save_checkpoint_atomic, write_heartbeat_atomic
from deeph_metal.campaign.reporting import generate_decision_report, generate_status_report
from deeph_metal.campaign.scheduler import (
    CampaignScheduler,
    PlanValidationError,
    compute_run_id,
    load_campaign_config,
    validate_campaign_plan,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
CAMPAIGN_YAML = REPO_ROOT / "configs" / "campaign.yaml"
LOCAL_EXAMPLE_YAML = REPO_ROOT / "configs" / "local.example.yaml"
CLI_SCRIPT = REPO_ROOT / "tools" / "campaign.py"


def _write_worker_script(tmp_path: Path) -> Path:
    """Create a versatile synthetic Python worker for deterministic fault-injection tests."""
    script = tmp_path / "synthetic_worker.py"
    script.write_text(
        textwrap.dedent(
            """
            import json, os, sys, time
            from pathlib import Path

            mode = sys.argv[1]
            duration = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
            events_file = Path(sys.argv[3]) if len(sys.argv) > 3 else None

            adir = Path(os.environ["DEEPH_ATTEMPT_DIR"])
            adir.mkdir(parents=True, exist_ok=True)
            run_id = os.environ["DEEPH_RUN_ID"]
            task_id = os.environ["DEEPH_TASK_ID"]
            attempt_num = int(os.environ.get("DEEPH_ATTEMPT_NUM", "1"))
            reconfig_round = int(os.environ.get("DEEPH_OOM_RECONFIG_ROUND", "0"))
            gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("DEEPH_MOCK_GPU_UUID", "CPU")
            data_hash = os.environ.get("DEEPH_DATA_HASH", "")
            split_hash = os.environ.get("DEEPH_SPLIT_HASH", "")

            t0 = time.time()
            (adir / "heartbeat.json").write_text(json.dumps({
                "timestamp": t0, "step": 1, "loss": 0.5, "gpu_uuid": gpu_uuid, "phase": "train"
            }))

            if events_file is not None:
                with open(events_file, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "event": "start", "ts": t0, "run_id": run_id, "task_id": task_id,
                        "gpu_uuid": gpu_uuid, "attempt": attempt_num, "reconfig": reconfig_round
                    }) + "\\n")

            if duration > 0:
                time.sleep(duration)

            t1 = time.time()
            if events_file is not None:
                with open(events_file, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "event": "end", "ts": t1, "run_id": run_id, "task_id": task_id,
                        "gpu_uuid": gpu_uuid, "attempt": attempt_num, "reconfig": reconfig_round
                    }) + "\\n")

            if mode == "ok":
                (adir / "best.ckpt").write_text(json.dumps({"global_step": 10, "ok": True}))
                (adir / "result.json").write_text(json.dumps({
                    "status": "ok",
                    "metrics": {"E_W_meV": 4.2, "H_MAE_raw_meV": 0.8},
                    "expected_samples": 10,
                    "completed_samples": 10,
                    "data_hash": data_hash,
                    "split_hash": split_hash,
                    "checkpoint_path": "best.ckpt",
                }))
                sys.exit(0)

            elif mode == "fail_hard":
                sys.stderr.write("Fatal physics assertion failed\\n")
                sys.exit(2)

            elif mode == "nan_metric":
                (adir / "result.json").write_text(json.dumps({
                    "status": "ok",
                    "metrics": {"E_W_meV": "NaN"},
                    "expected_samples": 10,
                    "completed_samples": 10,
                    "data_hash": data_hash,
                    "split_hash": split_hash,
                }))
                sys.exit(0)

            elif mode == "bad_hash":
                (adir / "result.json").write_text(json.dumps({
                    "status": "ok",
                    "metrics": {"E_W_meV": 3.0},
                    "expected_samples": 10,
                    "completed_samples": 10,
                    "data_hash": "WRONG_DATA_HASH",
                    "split_hash": "WRONG_SPLIT_HASH",
                }))
                sys.exit(0)

            elif mode == "incomplete_samples":
                (adir / "result.json").write_text(json.dumps({
                    "status": "ok",
                    "metrics": {"E_W_meV": 3.0},
                    "expected_samples": 20,
                    "completed_samples": 12,
                    "data_hash": data_hash,
                    "split_hash": split_hash,
                }))
                sys.exit(0)

            elif mode == "missing_ckpt":
                (adir / "result.json").write_text(json.dumps({
                    "status": "ok",
                    "metrics": {"E_W_meV": 3.0},
                    "expected_samples": 10,
                    "completed_samples": 10,
                    "data_hash": data_hash,
                    "split_hash": split_hash,
                }))
                sys.exit(0)

            elif mode == "transient_once":
                if attempt_num == 1:
                    (adir / "precheck_failed.json").write_text(json.dumps({
                        "failure_category": "transient",
                        "reason": "blacklisted_faulted_gpu",
                        "node": "qdd10nb24a01g1",
                        "pci": "0000:27:00.0",
                    }))
                    sys.exit(86)
                (adir / "result.json").write_text(json.dumps({
                    "status": "ok",
                    "metrics": {"E_W_meV": 5.1},
                    "expected_samples": 10,
                    "completed_samples": 10,
                    "data_hash": data_hash,
                    "split_hash": split_hash,
                }))
                sys.exit(0)

            elif mode == "transient_always":
                sys.stderr.write("Input/output error: stale NFS handle\\n")
                sys.exit(1)

            elif mode == "oom_once":
                if reconfig_round == 0:
                    sys.stderr.write("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\\n")
                    sys.exit(1)
                (adir / "best.ckpt").write_text(json.dumps({"global_step": 5, "reconfig": reconfig_round}))
                (adir / "result.json").write_text(json.dumps({
                    "status": "ok",
                    "metrics": {"E_W_meV": 4.9},
                    "expected_samples": 10,
                    "completed_samples": 10,
                    "data_hash": data_hash,
                    "split_hash": split_hash,
                    "checkpoint_path": "best.ckpt",
                }))
                sys.exit(0)

            elif mode == "oom_always":
                sys.stderr.write("RESOURCE_EXHAUSTED: Out of memory while trying to allocate\\n")
                sys.exit(1)

            elif mode == "sleep_then_ok":
                (adir / "pid_ready.txt").write_text(str(os.getpid()))
                time.sleep(duration)
                (adir / "result.json").write_text(json.dumps({
                    "status": "ok",
                    "metrics": {"E_W_meV": 2.5},
                    "expected_samples": 5,
                    "completed_samples": 5,
                    "data_hash": data_hash,
                    "split_hash": split_hash,
                }))
                (adir / "exit_code.txt").write_text("0")
                sys.exit(0)

            else:
                sys.exit(3)
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    return script


def _base_test_config(tmp_path: Path, tasks: List[Dict[str, Any]], **overrides: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "campaign": "test_campaign",
        "max_workers": "auto",
        "gpus_per_run": 1,
        "gpu_scope": "allocated_idle",
        "allow_cloud": False,
        "budget_gpu_h": 1440.0,
        "stage_caps_gpu_h": {"P0": 38.0, "P1": 196.0, "P2": 270.0, "P3": 360.0, "P4": 576.0},
        "probe_tasks": ["T18", "T21", "T24"],
        "probe_cap_each_gpu_h": 30.0,
        "p3_tasks": ["T20", "T23", "T26"],
        "max_p3_directions": 2,
        "window_eV": 0.25,
        "tolerance_meV": 10,
        "monitor_seconds": 60,
        "checkpoint_minutes": 20,
        "status_refresh_minutes": 30,
        "max_transient_retries": 1,
        "max_oom_reconfigs": 1,
        "test_locked": True,
        "health": {"min_free_disk_gb": 0.01, "max_ram_percent": 99.9},
        "paths": {
            "state_db": str(tmp_path / "runs" / "state.sqlite"),
            "runs_dir": str(tmp_path / "runs"),
            "reports_dir": str(tmp_path / "reports"),
            "results_csv": str(tmp_path / "reports" / "results.csv"),
        },
        "tasks": tasks,
    }
    cfg.update(overrides)
    return cfg


# ======================================================================
# 1. Config & Plan Validation (Real configs/campaign.yaml + Error Cases)
# ======================================================================
def test_real_campaign_yaml_contract_and_cli_dry_run() -> None:
    cfg = load_campaign_config(CAMPAIGN_YAML, LOCAL_EXAMPLE_YAML)
    topo = validate_campaign_plan(cfg)

    expected_ids = {f"T{i:02d}" for i in range(1, 27)}
    assert set(topo) == expected_ids
    assert len(topo) == 26
    assert cfg["stage_caps_gpu_h"] == {"P0": 38, "P1": 196, "P2": 270, "P3": 360, "P4": 576}
    assert cfg["budget_gpu_h"] == 1440
    assert cfg["probe_cap_each_gpu_h"] == 30
    assert cfg["max_p3_directions"] == 2
    assert cfg["test_locked"] is True
    assert cfg["allow_cloud"] is False
    assert cfg["max_workers"] == "auto"

    # CLI dry-run check
    res = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), "plan", "--config", str(CAMPAIGN_YAML), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "Tasks: 26" in res.stdout
    assert "T01" in res.stdout and "T26" in res.stdout and "LOCK" in res.stdout


def test_plan_validation_rejects_bad_configs(tmp_path: Path) -> None:
    # Cyclic DAG
    cyclic = _base_test_config(
        tmp_path,
        [
            {"task_id": "T01", "stage": "P0", "budget_gpu_h": 1, "timeout_minutes": 10, "deps": ["T02"], "command": ["echo", "1"]},
            {"task_id": "T02", "stage": "P0", "budget_gpu_h": 1, "timeout_minutes": 10, "deps": ["T01"], "command": ["echo", "2"]},
        ],
    )
    with pytest.raises(PlanValidationError, match="Cyclic"):
        validate_campaign_plan(cyclic)

    # Unexpanded template
    tmpl = _base_test_config(
        tmp_path,
        [{"task_id": "T18-T26", "stage": "P1", "budget_gpu_h": 10, "timeout_minutes": 10, "deps": [], "command": ["echo", "x"]}],
    )
    with pytest.raises(PlanValidationError, match="unexpanded"):
        validate_campaign_plan(tmpl)

    # Cloud forbidden while allow_cloud=False
    cloud = _base_test_config(
        tmp_path,
        [{"task_id": "T01", "stage": "P0", "budget_gpu_h": 1, "timeout_minutes": 10, "deps": [], "command": ["echo", "1"]}],
        backends=[{"name": "colab_a100", "type": "colab", "enabled": True}],
        allow_cloud=False,
    )
    with pytest.raises(PlanValidationError, match="Cloud backend"):
        validate_campaign_plan(cloud)

    # Probe cap exceeded
    probe_over = _base_test_config(
        tmp_path,
        [{"task_id": "T18", "stage": "P1", "budget_gpu_h": 35, "timeout_minutes": 10, "deps": [], "command": ["echo", "1"]}],
    )
    with pytest.raises(PlanValidationError, match="probe_cap_each_gpu_h"):
        validate_campaign_plan(probe_over)


# ======================================================================
# 2. Synthetic DAG x 5 and >5 (e.g., 8) Virtual Slots: Concurrency, Blocking, Skip
# ======================================================================
@pytest.mark.parametrize("num_slots,workers_arg", [(5, 5), (8, "auto")])
def test_7_jobs_virtual_slots_no_oversubscription_blocking_and_idempotent_skip(
    tmp_path: Path, num_slots: int, workers_arg: Any
) -> None:
    worker = _write_worker_script(tmp_path)
    events_log = tmp_path / f"events_{num_slots}.jsonl"

    # 7 synthetic jobs:
    # J1..J5 independent roots (J5 fails hard!)
    # J6 depends on J1 -> should succeed
    # J7 depends on J5 -> MUST be blocked!
    tasks = [
        {"task_id": f"J{i}", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "ok", "0.12", str(events_log)]}
        for i in range(1, 5)
    ] + [
        {"task_id": "J5", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "fail_hard", "0.08", str(events_log)]},
        {"task_id": "J6", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": ["J1"], "command": [sys.executable, str(worker), "ok", "0.08", str(events_log)]},
        {"task_id": "J7", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": ["J5"], "command": [sys.executable, str(worker), "ok", "0.08", str(events_log)]},
    ]

    cfg = _base_test_config(tmp_path, tasks)
    pool = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=num_slots)])
    sched = CampaignScheduler(cfg, pool=pool, repo_root=tmp_path, git_fingerprint=("abc123", "0000"))

    sched.run_loop(workers=workers_arg, resume=True, poll_interval_seconds=0.03)

    by_task = {r["task_id"]: r for r in sched.db.list_runs()}
    for tid in ("J1", "J2", "J3", "J4", "J6"):
        assert by_task[tid]["state"] == "succeeded"
        assert int(by_task[tid]["validated"]) == 1
    assert by_task["J5"]["state"] == "failed"
    assert by_task["J7"]["state"] == "blocked"
    assert "J5" in (by_task["J7"]["failure_reason"] or "")

    # Verify zero oversubscription and zero same-GPU concurrency
    events = [json.loads(line) for line in events_log.read_text().splitlines() if line.strip()]
    intervals_by_gpu: Dict[str, List[tuple[float, float, str]]] = {}
    starts: Dict[str, tuple[float, str]] = {}
    for ev in events:
        if ev["event"] == "start":
            starts[ev["run_id"]] = (ev["ts"], ev["gpu_uuid"])
        elif ev["event"] == "end" and ev["run_id"] in starts:
            t0, gpu = starts[ev["run_id"]]
            intervals_by_gpu.setdefault(gpu, []).append((t0, ev["ts"], ev["run_id"]))

    # Check no two intervals overlap on the same GPU
    for gpu, ivs in intervals_by_gpu.items():
        ivs.sort()
        for idx in range(1, len(ivs)):
            prev_end = ivs[idx - 1][1]
            curr_start = ivs[idx][0]
            assert curr_start >= prev_end - 1e-4, f"Same-GPU overlap detected on {gpu}: {ivs}"

    # Check global concurrency <= num_slots
    timeline: List[tuple[float, int]] = []
    for ivs in intervals_by_gpu.values():
        for t0, t1, _ in ivs:
            timeline.append((t0, +1))
            timeline.append((t1, -1))
    timeline.sort(key=lambda x: (x[0], x[1]))
    cur, peak = 0, 0
    for _, delta in timeline:
        cur += delta
        peak = max(peak, cur)
    assert peak <= num_slots

    # Repeat run MUST skip all verified succeeded runs (no duplicate attempts!)
    attempts_before = {tid: len(sched.db.list_attempts(run_id=by_task[tid]["run_id"])) for tid in ("J1", "J2", "J3", "J4", "J6")}
    sched2 = CampaignScheduler(cfg, pool=pool, repo_root=tmp_path, git_fingerprint=("abc123", "0000"))
    sched2.run_loop(workers=workers_arg, resume=True, poll_interval_seconds=0.03)
    for tid in ("J1", "J2", "J3", "J4", "J6"):
        assert len(sched2.db.list_attempts(run_id=by_task[tid]["run_id"])) == attempts_before[tid] == 1

    # Verify status.md and decision.md preserve failed/blocked records
    status_md = (tmp_path / "reports" / "status.md").read_text()
    decision_md = (tmp_path / "reports" / "decision.md").read_text()
    assert "J5" in status_md and "failed" in status_md
    assert "J7" in status_md and "blocked" in status_md
    assert "J5" in decision_md

    sched.db.close()
    sched2.db.close()


# ======================================================================
# 3. Fault Injection: Safe Orphan Recovery (Alive Adopt & Dead Retry)
# ======================================================================
def test_orphan_recovery_adopts_live_process_without_killing(tmp_path: Path) -> None:
    worker = _write_worker_script(tmp_path)
    tasks = [
        {
            "task_id": "T03",
            "stage": "P0",
            "budget_gpu_h": 2.0,
            "timeout_minutes": 5,
            "deps": [],
            "command": [sys.executable, str(worker), "sleep_then_ok", "0.4"],
        }
    ]
    cfg = _base_test_config(tmp_path, tasks)
    pool1 = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=2)])
    sched1 = CampaignScheduler(cfg, pool=pool1, repo_root=tmp_path, git_fingerprint=("abc", "000"))
    # Run 1 cycle so T03 is launched, then simulate scheduler crash (stop without waiting)
    sched1.run_loop(workers=1, resume=True, poll_interval_seconds=0.02, max_cycles=1)

    running_atts = sched1.db.list_attempts(state="running")
    assert len(running_atts) == 1
    orig_pid = running_atts[0]["pid"]
    assert orig_pid is not None

    # Force a stale heartbeat timestamp (e.g. 2 hours old) to prove we NEVER blindly kill on stale heartbeat!
    sched1.db.update_attempt_heartbeat(running_atts[0]["attempt_id"], heartbeat_wall=time.time() - 7200)
    sched1.db.close()

    # Restart brand new scheduler instance with resume=True
    pool2 = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=2)])
    sched2 = CampaignScheduler(cfg, pool=pool2, repo_root=tmp_path, git_fingerprint=("abc", "000"))
    res = sched2.run_loop(workers=1, resume=True, poll_interval_seconds=0.05)

    assert res["orphans"]["adopted"] == 1
    runs = sched2.db.list_runs()
    assert len(runs) == 1 and runs[0]["state"] == "succeeded"
    # Only ONE attempt ever existed — process was adopted, NOT killed/restarted!
    atts = sched2.db.list_attempts(run_id=runs[0]["run_id"])
    assert len(atts) == 1
    assert atts[0]["pid"] == orig_pid
    sched2.db.close()


def test_orphan_recovery_detects_killed_process_and_retries_once(tmp_path: Path) -> None:
    worker = _write_worker_script(tmp_path)
    tasks = [
        {
            "task_id": "T03",
            "stage": "P0",
            "budget_gpu_h": 2.0,
            "timeout_minutes": 5,
            "deps": [],
            "command": [sys.executable, str(worker), "sleep_then_ok", "0.35"],
        }
    ]
    cfg = _base_test_config(tmp_path, tasks)
    pool1 = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=2)])
    sched1 = CampaignScheduler(cfg, pool=pool1, repo_root=tmp_path, git_fingerprint=("abc", "000"))
    sched1.run_loop(workers=1, resume=True, poll_interval_seconds=0.02, max_cycles=1)

    att = sched1.db.list_attempts(state="running")[0]
    os.kill(att["pid"], signal.SIGKILL)
    time.sleep(0.05)
    sched1.db.close()

    pool2 = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=2)])
    sched2 = CampaignScheduler(cfg, pool=pool2, repo_root=tmp_path, git_fingerprint=("abc", "000"))
    res = sched2.run_loop(workers=1, resume=True, poll_interval_seconds=0.05)

    assert res["orphans"]["finalized_dead"] == 1
    r = sched2.db.list_runs()[0]
    assert r["state"] == "succeeded"
    assert int(r["transient_retries"]) == 1
    atts = sched2.db.list_attempts(run_id=r["run_id"])
    assert len(atts) == 2
    assert atts[0]["state"] == "failed" and atts[1]["state"] == "succeeded"
    sched2.db.close()


# ======================================================================
# 4. Fault Injection: Transient Retry (GPU Precheck 86), OOM Reconfig, Colab Trigger
# ======================================================================
def test_transient_faulted_gpu_precheck_retry_and_limit(tmp_path: Path) -> None:
    worker = _write_worker_script(tmp_path)
    tasks = [
        {
            "task_id": "T05",
            "stage": "P0",
            "budget_gpu_h": 2.0,
            "timeout_minutes": 5,
            "deps": [],
            "command": [sys.executable, str(worker), "transient_once", "0.02"],
        },
        {
            "task_id": "T06",
            "stage": "P0",
            "budget_gpu_h": 2.0,
            "timeout_minutes": 5,
            "deps": [],
            "command": [sys.executable, str(worker), "transient_always", "0.02"],
        },
        {
            "task_id": "T07",
            "stage": "P0",
            "budget_gpu_h": 2.0,
            "timeout_minutes": 5,
            "deps": ["T06"],
            "command": [sys.executable, str(worker), "ok", "0.02"],
        },
    ]
    cfg = _base_test_config(tmp_path, tasks)
    pool = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=3)])
    sched = CampaignScheduler(cfg, pool=pool, repo_root=tmp_path, git_fingerprint=("abc", "000"))
    sched.run_loop(workers=3, resume=True, poll_interval_seconds=0.03)

    by_task = {r["task_id"]: r for r in sched.db.list_runs()}
    assert by_task["T05"]["state"] == "succeeded"
    assert int(by_task["T05"]["transient_retries"]) == 1
    assert len(sched.db.list_attempts(run_id=by_task["T05"]["run_id"])) == 2

    # T06 exhausts max_transient_retries=1 (2 total attempts), stays failed, blocks T07
    assert by_task["T06"]["state"] == "failed"
    assert int(by_task["T06"]["transient_retries"]) == 1
    assert len(sched.db.list_attempts(run_id=by_task["T06"]["run_id"])) == 2
    assert by_task["T07"]["state"] == "blocked"
    sched.db.close()


def test_oom_reconfig_spawns_linked_run_id_and_persistent_oom_triggers_colab(tmp_path: Path) -> None:
    worker = _write_worker_script(tmp_path)
    tasks = [
        {
            "task_id": "T08",
            "stage": "P1",
            "budget_gpu_h": 10.0,
            "timeout_minutes": 5,
            "deps": [],
            "requires_checkpoint": True,
            "oom_reconfig_overrides": {"k_chunk_size": 2, "grad_checkpoint": True},
            "command": [sys.executable, str(worker), "oom_once", "0.02"],
        },
        {
            "task_id": "T09",
            "stage": "P1",
            "budget_gpu_h": 5.0,
            "timeout_minutes": 5,
            "deps": ["T08"],
            "command": [sys.executable, str(worker), "ok", "0.02"],
        },
        {
            "task_id": "T10",
            "stage": "P1",
            "budget_gpu_h": 10.0,
            "timeout_minutes": 5,
            "deps": [],
            "command": [sys.executable, str(worker), "oom_always", "0.02"],
        },
    ]
    cfg = _base_test_config(tmp_path, tasks)
    pool = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=3)])
    sched = CampaignScheduler(cfg, pool=pool, repo_root=tmp_path, git_fingerprint=("abc", "000"))
    sched.run_loop(workers=3, resume=True, poll_interval_seconds=0.03)

    runs = sched.db.list_runs()
    t08_runs = [r for r in runs if r["task_id"] == "T08"]
    assert len(t08_runs) == 2
    orig = [r for r in t08_runs if r["parent_run_id"] is None][0]
    child = [r for r in t08_runs if r["parent_run_id"] is not None][0]
    assert orig["state"] == "failed" and orig["failure_category"] == "oom"
    assert child["parent_run_id"] == orig["run_id"]
    assert child["run_id"] != orig["run_id"]
    assert child["state"] == "succeeded" and int(child["oom_reconfigs"]) == 1

    # Downstream T09 unblocks & succeeds once OOM-reconfigured T08 succeeds!
    t09 = [r for r in runs if r["task_id"] == "T09"][0]
    assert t09["state"] == "succeeded"

    # Persistent OOM (T10) stops after max_oom_reconfigs=1 (2 total runs) and generates colab_request.md
    t10_runs = [r for r in runs if r["task_id"] == "T10"]
    assert len(t10_runs) == 2
    assert all(r["state"] == "failed" for r in t10_runs)
    colab_req = tmp_path / "reports" / "colab_request.md"
    assert colab_req.exists()
    assert "T10" in colab_req.read_text()
    sched.db.close()


# ======================================================================
# 5. Fault Injection: NaN, Bad Hash, Incomplete Samples, Missing Ckpt
# ======================================================================
def test_nan_bad_hash_and_post_exit_validation_hard_block_dependents(tmp_path: Path) -> None:
    worker = _write_worker_script(tmp_path)
    tasks = [
        {"task_id": "N1", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "nan_metric", "0.01"]},
        {"task_id": "N2", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": ["N1"], "command": [sys.executable, str(worker), "ok", "0.01"]},
        {"task_id": "H1", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "bad_hash", "0.01"]},
        {"task_id": "H2", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": ["H1"], "command": [sys.executable, str(worker), "ok", "0.01"]},
        {"task_id": "S1", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "incomplete_samples", "0.01"]},
        {"task_id": "C1", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": [], "requires_checkpoint": True, "command": [sys.executable, str(worker), "missing_ckpt", "0.01"]},
    ]
    cfg = _base_test_config(tmp_path, tasks)
    pool = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=6)])
    sched = CampaignScheduler(
        cfg,
        pool=pool,
        repo_root=tmp_path,
        git_fingerprint=("abc", "000"),
        data_hash="GOOD_DATA_SHA",
        split_hash="GOOD_SPLIT_SHA",
    )
    sched.run_loop(workers=6, resume=True, poll_interval_seconds=0.03)

    by_task = {r["task_id"]: r for r in sched.db.list_runs()}
    # NaN: 0 retries, failed, blocks N2
    assert by_task["N1"]["state"] == "failed" and by_task["N1"]["failure_category"] == "nan"
    assert len(sched.db.list_attempts(run_id=by_task["N1"]["run_id"])) == 1
    assert by_task["N2"]["state"] == "blocked"

    # Bad hash: rc==0 rejected by post-exit validation, blocks H2
    assert by_task["H1"]["state"] == "failed" and by_task["H1"]["failure_category"] == "bad_data_hash"
    assert by_task["H2"]["state"] == "blocked"

    # Incomplete samples & missing ckpt rejected despite rc==0
    assert by_task["S1"]["state"] == "failed" and "Incomplete samples" in (by_task["S1"]["failure_reason"] or "")
    assert by_task["C1"]["state"] == "failed" and "Checkpoint" in (by_task["C1"]["failure_reason"] or "")
    sched.db.close()


# ======================================================================
# 6. Budget Caps, P3 Max-2 Directions, Test Lock, Supervisor Lock, Controls
# ======================================================================
def test_tight_budget_cap_stops_dispatch_and_bills_accurately(tmp_path: Path) -> None:
    worker = _write_worker_script(tmp_path)
    # Stage P0 cap = 5.0 GPU·h; three tasks each requesting 3.0 GPU·h -> at most ONE can run at a time
    # and once total spent exceeds 2.0 (leaving < 3.0), remaining tasks CANNOT reserve 3.0!
    tasks = [
        {"task_id": "B1", "stage": "P0", "priority": 1, "budget_gpu_h": 3.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "ok", "0.05"]},
        {"task_id": "B2", "stage": "P0", "priority": 2, "budget_gpu_h": 3.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "ok", "0.05"]},
    ]
    cfg = _base_test_config(
        tmp_path,
        tasks,
        budget_gpu_h=6.0,
        stage_caps_gpu_h={"P0": 6.0},
    )
    pool = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=2)])
    sched = CampaignScheduler(cfg, pool=pool, repo_root=tmp_path, git_fingerprint=("abc", "000"))

    # Pre-spend 4.0 GPU·h on P0 so remaining stage headroom is only 2.0 < 3.0 needed to reserve B1/B2!
    sched.db.record_direct_billing(
        run_id="prior_run",
        task_id="T04",
        stage="P0",
        gpus=1,
        delta_seconds=4.0 * 3600.0,
        category="compute",
    )
    sched.run_loop(workers=2, resume=True, poll_interval_seconds=0.02)

    by_task = {r["task_id"]: r for r in sched.db.list_runs()}
    # Neither B1 nor B2 could reserve 3.0 GPU·h under 2.0 remaining headroom!
    assert by_task["B1"]["state"] == "ready"
    assert by_task["B2"]["state"] == "ready"
    assert len(sched.db.list_attempts()) == 0
    summary = sched.db.get_budget_summary({"P0": 6.0}, 6.0)
    assert summary["total"]["spent_gpu_h"] == pytest.approx(4.0, abs=1e-6)
    sched.db.close()


def test_p3_max_2_directions_prunes_third(tmp_path: Path) -> None:
    worker = _write_worker_script(tmp_path)
    tasks = [
        {"task_id": "T20", "stage": "P3", "direction": "E", "priority": 1, "budget_gpu_h": 180.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "ok", "0.03"]},
        {"task_id": "T23", "stage": "P3", "direction": "F", "priority": 2, "budget_gpu_h": 180.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "ok", "0.03"]},
        {"task_id": "T26", "stage": "P3", "direction": "G", "priority": 3, "budget_gpu_h": 180.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "ok", "0.03"]},
    ]
    cfg = _base_test_config(tmp_path, tasks)
    pool = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=3)])
    sched = CampaignScheduler(cfg, pool=pool, repo_root=tmp_path, git_fingerprint=("abc", "000"))
    sched.run_loop(workers=3, resume=True, poll_interval_seconds=0.03)

    by_task = {r["task_id"]: r for r in sched.db.list_runs()}
    assert by_task["T20"]["state"] == "succeeded"
    assert by_task["T23"]["state"] == "succeeded"
    assert by_task["T26"]["state"] == "pruned"
    assert len(sched.db.list_attempts(run_id=by_task["T26"]["run_id"])) == 0
    sched.db.close()


def test_locked_test_split_unreadable_pre_freeze_and_unlocks_cleanly(tmp_path: Path) -> None:
    worker = _write_worker_script(tmp_path)
    tasks = [
        {"task_id": "T14", "stage": "P4", "budget_gpu_h": 10.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "ok", "0.01"]},
        {"task_id": "T16", "stage": "P4", "budget_gpu_h": 10.0, "timeout_minutes": 5, "deps": ["T14"], "command": [sys.executable, str(worker), "ok", "0.01"]},
        {"task_id": "T17", "stage": "P4", "budget_gpu_h": 10.0, "timeout_minutes": 5, "deps": ["T16"], "command": [sys.executable, str(worker), "ok", "0.01"]},
        {"task_id": "T15", "stage": "P4", "budget_gpu_h": 10.0, "timeout_minutes": 5, "deps": ["T14", "T16", "T17"], "uses_test_split": True, "command": [sys.executable, str(worker), "ok", "0.01"]},
    ]
    cfg = _base_test_config(tmp_path, tasks, test_locked=True)
    pool = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=2)])
    sched = CampaignScheduler(cfg, pool=pool, repo_root=tmp_path, git_fingerprint=("abc", "000"))

    # Direct read guard raises PermissionError while test_locked=True
    with pytest.raises(PermissionError, match="Locked test split"):
        assert_test_split_readable(sched.db, "test")
    # Dev split is always readable
    assert_test_split_readable(sched.db, "dev")

    # Unlock before prereqs complete MUST fail
    sched.sync_plan_to_db()
    with pytest.raises(RuntimeError, match="dev prerequisites"):
        sched.unlock_test(reason="too early")

    # Run dev tasks -> T14/T16/T17 succeed, T15 MUST remain blocked!
    sched.run_loop(workers=2, resume=True, poll_interval_seconds=0.02)
    by_task = {r["task_id"]: r for r in sched.db.list_runs()}
    assert by_task["T14"]["state"] == "succeeded"
    assert by_task["T16"]["state"] == "succeeded"
    assert by_task["T17"]["state"] == "succeeded"
    assert by_task["T15"]["state"] == "blocked"
    assert by_task["T15"]["failure_category"] == "test_locked"

    # Explicit unlock now succeeds and allows T15 to execute
    sched.unlock_test(reason="Model, seeds, thresholds, T16, T17 frozen")
    assert_test_split_readable(sched.db, "test")
    sched.run_loop(workers=2, resume=True, poll_interval_seconds=0.02)
    by_task2 = {r["task_id"]: r for r in sched.db.list_runs()}
    assert by_task2["T15"]["state"] == "succeeded"
    sched.db.close()


def test_single_supervisor_lock_and_drain_pause_resume_retry_health(tmp_path: Path) -> None:
    lock_path = tmp_path / "runs" / "supervisor.lock"
    lock1 = SupervisorLock(lock_path)
    lock2 = SupervisorLock(lock_path)
    lock1.acquire()
    try:
        with pytest.raises(SupervisorLockError):
            lock2.acquire()
    finally:
        lock1.release()
    # Re-acquirable after release
    lock2.acquire()
    lock2.release()

    worker = _write_worker_script(tmp_path)
    tasks = [
        {"task_id": "D1", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "ok", "0.02"]},
        {"task_id": "D2", "stage": "P0", "budget_gpu_h": 2.0, "timeout_minutes": 5, "deps": [], "command": [sys.executable, str(worker), "fail_hard", "0.02"]},
    ]
    cfg = _base_test_config(tmp_path, tasks)
    mock = MockBackend(name="mock", host="mock-h", num_slots=2)
    sched = CampaignScheduler(cfg, pool=BackendPool([mock]), repo_root=tmp_path, git_fingerprint=("abc", "000"))
    sched.sync_plan_to_db()
    by_task = {r["task_id"]: r for r in sched.db.list_runs()}

    # Pause D1, drain requested -> nothing dispatches
    sched.db.pause_run(by_task["D1"]["run_id"])
    sched.db.set_drain_requested(True)
    sched.run_loop(workers=2, resume=True, poll_interval_seconds=0.02)
    assert sched.db.get_run(by_task["D1"]["run_id"])["state"] == "ready"
    assert sched.db.get_run(by_task["D2"]["run_id"])["state"] == "ready"

    # Unhealthy host pauses dispatches and logs reason
    sched.db.set_drain_requested(False)
    mock.set_health_override(HostHealth(host="mock-h", backend_name="mock", ok=False, reasons=["Low disk: 2 GB"]))
    sched.run_loop(workers=2, resume=True, poll_interval_seconds=0.02)
    assert "Low disk" in (sched.db.get_meta("paused_dispatch_reason") or "")
    assert sched.db.get_run(by_task["D2"]["run_id"])["state"] == "ready"

    # Restore health -> D2 fails while D1 stays paused; then resume D1 & retry D2 keeping history
    mock.set_health_override(None)
    sched.run_loop(workers=2, resume=True, poll_interval_seconds=0.02)
    assert sched.db.get_run(by_task["D1"]["run_id"])["state"] == "ready"
    assert sched.db.get_run(by_task["D2"]["run_id"])["state"] == "failed"

    sched.db.resume_run(by_task["D1"]["run_id"])
    assert sched.db.retry_run(by_task["D2"]["run_id"]) is True
    sched.run_loop(workers=2, resume=True, poll_interval_seconds=0.02)
    assert sched.db.get_run(by_task["D1"]["run_id"])["state"] == "succeeded"
    # D2 ran twice and kept both failed attempt records
    assert len(sched.db.list_attempts(run_id=by_task["D2"]["run_id"])) == 2
    sched.db.close()


# ======================================================================
# 7. Smoke Test (1 -> 2 -> 8 Virtual GPUs, Billed to T04, Step Continuity)
# ======================================================================
@pytest.mark.parametrize("workers", [1, 2, 8])
def test_smoke_isolated_uuids_resume_continuity_and_t04_billing(tmp_path: Path, workers: int) -> None:
    cfg = _base_test_config(
        tmp_path,
        [{"task_id": "T04", "stage": "P0", "budget_gpu_h": 4.0, "timeout_minutes": 10, "deps": [], "command": ["echo", "smoke"]}],
    )
    pool = BackendPool([MockBackend(name="mock", host="mock-h", num_slots=max(workers, 8))])
    sched = CampaignScheduler(cfg, pool=pool, repo_root=tmp_path, git_fingerprint=("abc", "000"))

    res = sched.run_smoke(workers=workers, steps_phase1=2, steps_phase2=5)
    assert res["ok"] is True
    assert res["distinct_uuids"] is True
    assert res["isolated_dirs"] is True
    assert res["step_continuous"] is True
    assert res["billed_to_task"] == "T04"
    assert res["billed_gpu_h"] > 0.0

    budget = sched.db.get_budget_summary({"P0": 38.0}, 1440.0)
    assert budget["tasks"]["T04"]["spent_gpu_h"] == pytest.approx(res["billed_gpu_h"], rel=1e-6)

    # Exhaust T04 cap and verify smoke pauses cleanly
    sched.db.record_direct_billing(run_id="burn_t04", task_id="T04", stage="P0", gpus=1, delta_seconds=4.0 * 3600.0)
    res_paused = sched.run_smoke(workers=1)
    assert res_paused["ok"] is False and res_paused["paused"] is True
    sched.db.close()


# ======================================================================
# 8. Real-Cluster Slurm & LocalNvidia Guardrails (papp-gpu-bz + sczd420)
# ======================================================================
def test_papp_gpu_bz_slurm_guardrails_chdir_and_gpu1_precheck(tmp_path: Path) -> None:
    # Rejects /home/lws chdir!
    with pytest.raises(ValueError, match="papp-gpu-bz guardrail"):
        SlurmBackend(
            name="papp-gpu-bz",
            host="papp-gpu-bz",
            config={"ssh_alias": "papp-gpu-bz", "chdir": "/home/lws/deeph-metal"},
        )

    recorded_cmds: List[List[str]] = []

    def fake_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        joined = " ".join(cmd)
        if "sinfo" in joined:
            # 3 UP nodes: a01g1 (8 GPUs, 1 faulted -> 7 healthy), a02g1 (8), a09g1 (8)
            out = (
                "qdd10nb24a01g1|idle|gpu:rtx5090:8\n"
                "qdd10nb24a02g1|mix|gpu:rtx5090:8\n"
                "qdd10nb24a09g1|mix|gpu:rtx5090:8\n"
                "qdd10nb24a03g1|down|gpu:rtx5090:8\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if "squeue -p gpu" in joined:
            # 3 busy on a02g1, 7 busy on a09g1 -> 7 + 5 + 1 = 13 healthy free!
            out = (
                "101|other|job1|RUNNING|qdd10nb24a02g1|gres/gpu=3\n"
                "102|other|job2|RUNNING|qdd10nb24a09g1|gres/gpu=7\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if "squeue --me" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "sbatch" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="998877\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    papp = SlurmBackend(
        name="papp-gpu-bz",
        host="papp-gpu-bz",
        config={
            "ssh_alias": "papp-gpu-bz",
            "partition": "gpu",
            "chdir": "/share/lws/projects/deeph-metal",
            "workdir": "/share/lws/projects/deeph-metal",
            "gpu_model": "RTX 5090",
            "vram_gb": 32,
            "faulty_gpu_pci_blacklist": ["0000:27:00.0"],
            "faulty_node_gpu_pairs": ["qdd10nb24a01g1:1"],
            "max_concurrent_gpus": "auto",
        },
        cmd_runner=fake_run,
    )

    slots = papp.discover_slots()
    # 7 (a01g1 healthy) + 5 (a02g1 free) + 1 (a09g1 free) = 13 healthy idle RTX 5090s (>5!)
    assert len(slots) == 13

    spec = LaunchSpec(
        run_id="T05_s0_deadbeef",
        attempt_num=1,
        task_id="T05",
        attempt_dir=Path("/share/lws/projects/deeph-metal/runs/T05_s0_deadbeef/attempt_1"),
        command=["python3", "-m", "deeph_metal.physics.eval_runner"],
        env={"OMP_NUM_THREADS": "4"},
        workdir="/share/lws/projects/deeph-metal",
        gpus=1,
        slot=slots[0],
    )
    script = papp.build_sbatch_script(spec)
    assert "#SBATCH --chdir=/share/lws/projects/deeph-metal" in script
    assert "0000:27:00.0" in script
    assert f"exit {FAULTED_GPU_PRECHECK_EXIT_CODE}" in script
    assert "Unable to determine" in script

    handle = papp.launch(spec)
    assert handle.slurm_job_id == "998877"
    assert any("--chdir=/share/lws/projects/deeph-metal" in " ".join(c) for c in recorded_cmds)


def test_sczd420_quota_and_labmate_jyt_protection_plus_multi_host_pool() -> None:
    scancel_calls: List[List[str]] = []

    def fake_sczd(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        joined = " ".join(cmd)
        if "scancel" in joined:
            scancel_calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "sinfo" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="node01|idle|gpu:4090:8\nnode02|idle|gpu:4090:8\n", stderr="")
        if "squeue -p gpu" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "squeue --me" in joined:
            # Labmate has 3 GPUs pending/running under shared sczd420 account!
            out = (
                "501|jyt_s19_a|PENDING|node01|gres/gpu=2\n"
                "502|jyt_s19_b|RUNNING|node01|gres/gpu=1\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if "squeue -j 501" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="jyt_s19_a\n", stderr="")
        if "squeue -j 777" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="dhm_T05_s0\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    sczd = SlurmBackend(
        name="sczd420",
        host="sczd420",
        config={
            "ssh_alias": "sczd420",
            "partition": "gpu",
            "chdir": "/data/run01/sczd420/work/LiWensheng/deeph-metal",
            "gpu_model": "RTX 4090",
            "vram_gb": 24,
            "user_gpu_quota": 8,
            "job_name_prefix": "dhm_",
            "protected_job_prefixes": ["jyt_"],
            "max_concurrent_gpus": "auto",
        },
        cmd_runner=fake_sczd,
    )

    # 8 quota - 3 labmate jyt_* GPUs = 5 available slots!
    slots = sczd.discover_slots()
    assert len(slots) == 5

    # MUST refuse to cancel labmate job 501 (jyt_s19_a) even if passed!
    foreign_handle = JobHandle(
        backend_name="sczd420",
        backend_type="slurm",
        host="sczd420",
        lease_key="sczd420::slurm-501",
        attempt_dir="/tmp",
        slurm_job_id="501",
    )
    assert sczd.cancel(foreign_handle, owned_job_ids={"777"}) is False
    assert sczd.cancel(foreign_handle, owned_job_ids=None) is False
    assert len(scancel_calls) == 0

    # Allowed to cancel our own dhm_* job 777
    own_handle = JobHandle(
        backend_name="sczd420",
        backend_type="slurm",
        host="sczd420",
        lease_key="sczd420::slurm-777",
        attempt_dir="/tmp",
        slurm_job_id="777",
    )
    assert sczd.cancel(own_handle, owned_job_ids={"777"}) is True
    assert len(scancel_calls) == 1

    # Multi-host pool combining papp-gpu-bz (13 slots) + sczd420 (5 slots) = 18 slots (>5 GPUs!)
    mock_papp = MockBackend(name="papp-gpu-bz", host="papp-gpu-bz", num_slots=13, vram_mb=32607)
    pool = BackendPool([mock_papp, sczd])
    all_slots = pool.discover_all_slots()
    assert len(all_slots) == 18
    assert len({s.lease_key for s in all_slots}) == 18


def test_local_nvidia_backend_filters_busy_and_blacklisted_gpus() -> None:
    def fake_nvsmi(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        joined = " ".join(cmd)
        if "query-gpu" in joined:
            out = (
                "0, GPU-aaa, NVIDIA RTX 5090, 32607, 32000, 0, 0000:11:00.0\n"
                "1, GPU-bad, NVIDIA RTX 5090, 32607, 32000, 0, 0000:27:00.0\n"
                "2, GPU-busy, NVIDIA RTX 5090, 32607, 10000, 85, 0000:33:00.0\n"
                "3, GPU-bbb, NVIDIA RTX 5090, 32607, 31900, 2, 0000:44:00.0\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if "query-compute-apps" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="GPU-busy, 12345\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    backend = LocalNvidiaBackend(
        name="local",
        host="node1",
        config={"faulty_gpu_pci_blacklist": ["0000:27:00.0"]},
        cmd_runner=fake_nvsmi,
    )
    slots = backend.discover_slots()
    uuids = [s.gpu_uuid for s in slots]
    assert uuids == ["GPU-aaa", "GPU-bbb"]


# ======================================================================
# 9. Regression Tests for #24 Review Findings
# ======================================================================
def test_slurm_discover_slots_no_double_subtraction_with_active_dhm_leases() -> None:
    """Active dhm_* jobs already seen in squeue MUST NOT be double-subtracted by leased_keys."""

    def fake_sczd(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        joined = " ".join(cmd)
        if "sinfo" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="node01|idle|gpu:4090:8\nnode02|idle|gpu:4090:8\n", stderr="")
        if "squeue -p gpu" in joined:
            # 2 dhm_* jobs RUNNING on node01
            out = (
                "701|sczd420|dhm_T05|RUNNING|node01|gres/gpu=1\n"
                "702|sczd420|dhm_T06|RUNNING|node01|gres/gpu=1\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if "squeue --me" in joined:
            # 2 labmate jyt_* + 2 dhm_* RUNNING + 1 dhm_* PENDING = 5 active of 8 quota -> 3 left
            out = (
                "501|jyt_s19_a|PENDING|node01|gres/gpu=2\n"
                "701|dhm_T05|RUNNING|node01|gres/gpu=1\n"
                "702|dhm_T06|RUNNING|node01|gres/gpu=1\n"
                "703|dhm_T07|PENDING|node01|gres/gpu=1\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    sczd = SlurmBackend(
        name="sczd420",
        host="sczd420",
        config={
            "ssh_alias": "sczd420",
            "partition": "gpu",
            "chdir": "/data/run01/sczd420/work/LiWensheng/deeph-metal",
            "user_gpu_quota": 8,
            "job_name_prefix": "dhm_",
            "protected_job_prefixes": ["jyt_"],
        },
        cmd_runner=fake_sczd,
    )

    # 3 local leases matching the 3 active dhm_* jobs in squeue -> still 3 slots available (not 0!)
    leases_3 = {"sczd420::slurm-slot-00", "sczd420::slurm-slot-01", "sczd420::slurm-slot-02"}
    assert len(sczd.discover_slots(leased_keys=leases_3)) == 3

    # 4th local lease NOT yet visible in squeue -> unseen_leases=1 -> 2 slots available
    leases_4 = leases_3 | {"sczd420::slurm-slot-03"}
    assert len(sczd.discover_slots(leased_keys=leases_4)) == 2


def test_slurm_pending_wait_not_billed_zero_gpu_h(tmp_path: Path) -> None:
    """Time spent in Slurm PENDING/CONFIGURING must NOT leak into GPU·h billing (§6.1.2)."""
    db = CampaignDB(tmp_path / "pending.sqlite")
    db.upsert_run(
        {
            "run_id": "T05_s0_pending",
            "task_id": "T05",
            "stage": "P0",
            "state": "ready",
            "budget_cap_gpu_h": 12.0,
            "task_budget_cap_gpu_h": 12.0,
            "gpus_required": 1,
            "command": ["echo", "hi"],
        }
    )
    att_id, _, _ = db.try_claim_run_and_lease(
        run_id="T05_s0_pending",
        lease_key="papp-gpu-bz::slurm-slot-00",
        host="papp-gpu-bz",
        gpu_uuid="SLURM:123",
        backend_name="papp-gpu-bz",
        backend_type="slurm",
        attempt_dir=str(tmp_path / "att1"),
        stage_caps={"P0": 38.0},
        total_cap=1440.0,
        probe_tasks=[],
        probe_cap_each=30.0,
        p3_tasks=[],
        max_p3_directions=2,
    )

    # Simulate 2 hours of Slurm PENDING wait -> advance_pending_clock bills 0.0 GPU·h!
    att0 = db.get_attempt(att_id)
    start_mono = float(att0["last_billed_mono"])
    db.advance_pending_clock(att_id, now_mono=start_mono + 7200.0)
    assert len(db.list_ledger()) == 0
    assert float(db.get_run("T05_s0_pending")["spent_gpu_h"]) == 0.0

    # Now job actually RUNS for 36 seconds (0.01 GPU·h) -> ONLY those 36s are billed!
    billed = db.bill_attempt_monotonic(att_id, now_mono=start_mono + 7236.0, category="compute")
    assert billed == pytest.approx(0.01, abs=1e-6)
    assert float(db.get_run("T05_s0_pending")["spent_gpu_h"]) == pytest.approx(0.01, abs=1e-6)
    db.close()


def test_explicit_exit_codes_42_nan_and_43_oom(tmp_path: Path) -> None:
    """Exit code 42 -> NaN hard-block; exit code 43 -> OOM reconfigurable (matches models/train.py)."""
    from deeph_metal.campaign.monitor import classify_failure

    fc_nan = classify_failure(tmp_path, exit_code=42)
    assert fc_nan.category == "nan"
    assert fc_nan.hard_block_dependents is True
    assert fc_nan.retryable_transient is False

    fc_oom = classify_failure(tmp_path, exit_code=43)
    assert fc_oom.category == "oom"
    assert fc_oom.reconfigurable_oom is True


def test_papp_sbatch_checks_faulty_pairs_and_remote_attempt_dir() -> None:
    papp = SlurmBackend(
        name="papp-gpu-bz",
        host="papp-gpu-bz",
        config={
            "ssh_alias": "papp-gpu-bz",
            "chdir": "/share/lws/projects/deeph-metal",
            "workdir": "/share/lws/projects/deeph-metal",
            "faulty_gpu_pci_blacklist": ["0000:27:00.0"],
            "faulty_node_gpu_pairs": ["qdd10nb24a01g1:1"],
        },
    )
    resolved = papp.resolve_attempt_dir(Path("/local/mac/runs"), "T05_s0_abc", 1)
    assert str(resolved) == "/share/lws/projects/deeph-metal/runs/T05_s0_abc/attempt_1"

    spec = LaunchSpec(
        run_id="T05_s0_abc",
        attempt_num=1,
        task_id="T05",
        attempt_dir=resolved,
        command=["/share/lws/environments/deeph/bin/python", "-c", "print(1)"],
        env={},
        workdir="/share/lws/projects/deeph-metal",
        gpus=1,
    )
    script = papp.build_sbatch_script(spec)
    # Verify ALL #SBATCH directives come BEFORE `set -euo pipefail`!
    lines = script.splitlines()
    sbatch_indices = [i for i, ln in enumerate(lines) if ln.startswith("#SBATCH ")]
    set_idx = next(i for i, ln in enumerate(lines) if ln.startswith("set -euo"))
    assert sbatch_indices and max(sbatch_indices) < set_idx
    assert "SLURM_JOB_GPUS" in script
    assert "faulted_node_gpu_pair" in script
    assert "qdd10nb24a01g1:1" in script
    assert "No devices were found" in script

    # Verify sczd420 uses --gpus=1 and scontrol fallback works when sacct fails
    def fake_scontrol(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        joined = " ".join(cmd)
        if "squeue" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "sacct" in joined:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Unable to connect to database")
        if "scontrol" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="JobId=58471 JobState=COMPLETED ExitCode=0:0 NodeList=a01g1\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    sczd = SlurmBackend(
        name="sczd420",
        host="sczd420",
        config={"ssh_alias": "sczd420", "chdir": "/data/run01/sczd420/work/LiWensheng/deeph-metal", "gpu_request_flag": "gpus"},
        cmd_runner=fake_scontrol,
    )
    sczd_script = sczd.build_sbatch_script(spec)
    assert "#SBATCH --gpus=1" in sczd_script
    st = sczd.poll(JobHandle(backend_name="sczd420", backend_type="slurm", host="sczd420", lease_key="k", attempt_dir="/tmp", slurm_job_id="58471"))
    assert st.finished is True and st.exit_code == 0 and st.state_str == "COMPLETED"

