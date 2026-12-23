"""Campaign DAG scheduler, deterministic run_id, orphan recovery, OOM reconfig, and smoke runner."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - fallback when pyyaml absent
    yaml = None

from .backends import (
    BackendPool,
    ComputeBackend,
    GpuSlot,
    HostHealth,
    JobHandle,
    LaunchSpec,
    LocalNvidiaBackend,
    MockBackend,
    SlurmBackend,
    filter_env_whitelist,
)
from .db import (
    HARD_BLOCK_FAILURE_CATEGORIES,
    BudgetExceededError,
    CampaignDB,
    LeaseConflictError,
    SupervisorLock,
)
from .monitor import (
    classify_failure,
    detect_stall,
    read_heartbeat,
    validate_attempt_output,
    write_json_atomic,
)
from .reporting import (
    generate_colab_request,
    generate_decision_report,
    generate_status_report,
)


STAGE_ORDER = {"P0": 0, "P1": 1, "P2": 2, "P3": 3, "P4": 4}
REQUIRED_STAGES = ("P0", "P1", "P2", "P3", "P4")


class PlanValidationError(ValueError):
    """Raised when campaign.yaml fails DAG, budget, template, or policy validation."""


def load_yaml_or_json(path: Path | str) -> Dict[str, Any]:
    """Load YAML (via PyYAML) or JSON fallback."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise PlanValidationError(f"Config {p} must deserialize to a mapping/dict")
    return data


def load_campaign_config(
    config_path: Path | str,
    local_config_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Load campaign.yaml and merge optional local.yaml (or local.example.yaml)."""
    cfg_path = Path(config_path)
    cfg = load_yaml_or_json(cfg_path)
    cfg["_config_path"] = str(cfg_path.resolve())

    paths_cfg = cfg.get("paths", {})
    repo_root = cfg_path.resolve().parent.parent if cfg_path.parent.name == "configs" else cfg_path.resolve().parent
    cfg["_repo_root"] = str(repo_root)

    local_p: Optional[Path] = None
    if local_config_path is not None:
        local_p = Path(local_config_path)
    else:
        cand_local = repo_root / paths_cfg.get("local_config", "configs/local.yaml")
        cand_example = repo_root / paths_cfg.get("local_example_config", "configs/local.example.yaml")
        if cand_local.exists():
            local_p = cand_local
        elif cand_example.exists():
            local_p = cand_example

    if local_p is not None and local_p.exists():
        local_data = load_yaml_or_json(local_p)
        cfg["_local_config_path"] = str(local_p.resolve())
        if "backends" in local_data and "backends" not in cfg:
            cfg["backends"] = local_data["backends"]
        if "datasets" in local_data:
            cfg.setdefault("datasets", local_data["datasets"])
        if "env_whitelist" in local_data and "env_whitelist" not in cfg:
            cfg["env_whitelist"] = local_data["env_whitelist"]
        if "dft_cpu_cluster" in local_data:
            cfg["dft_cpu_cluster"] = local_data["dft_cpu_cluster"]
    return cfg


def get_git_fingerprint(repo_root: Path | str) -> Tuple[str, str]:
    """Return (git_commit_sha, dirty_diff_sha256) for deterministic run_id generation."""
    root = Path(repo_root)
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = head.stdout.strip() if head.returncode == 0 and head.stdout.strip() else "uncommitted"
        diff = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        diff_hash = hashlib.sha256(diff.stdout.encode("utf-8")).hexdigest()[:16] if diff.returncode == 0 else "nodiff"
        return commit, diff_hash
    except OSError:
        return "no-git", "nodiff"


def compute_run_id(
    *,
    task_id: str,
    git_commit: str,
    dirty_diff_hash: str,
    data_hash: str,
    split_hash: str,
    parent_ckpt: str,
    resolved_config: Dict[str, Any],
    precision: str,
    seed: int,
) -> str:
    """Deterministic run_id per §6.1.2:
    hash(git commit + dirty diff, data/split hash, parent ckpt, resolved config, precision, seed).
    """
    payload = {
        "task_id": task_id,
        "git_commit": git_commit,
        "dirty_diff_hash": dirty_diff_hash,
        "data_hash": data_hash or "",
        "split_hash": split_hash or "",
        "parent_ckpt": parent_ckpt or "",
        "resolved_config": resolved_config,
        "precision": precision,
        "seed": int(seed),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"{task_id}_s{int(seed)}_{digest}"


def validate_campaign_plan(config: Dict[str, Any]) -> List[str]:
    """Validate campaign DAG, concrete task expansion, budgets, seeds, commands, and policies.

    Returns topological ordering of task_ids; raises PlanValidationError on any violation.
    """
    allow_cloud = bool(config.get("allow_cloud", False))
    for b in config.get("backends", []):
        btype = str(b.get("type", "")).lower()
        if not allow_cloud and btype in {"cloud", "colab", "gcp", "aws", "azure"} and b.get("enabled", True):
            raise PlanValidationError(f"Cloud backend `{b.get('name')}` forbidden while allow_cloud=false")

    total_cap = float(config.get("budget_gpu_h", 0.0))
    if total_cap <= 0:
        raise PlanValidationError("budget_gpu_h must be > 0")

    stage_caps = config.get("stage_caps_gpu_h", {})
    if not isinstance(stage_caps, dict) or not stage_caps:
        raise PlanValidationError("stage_caps_gpu_h must be a non-empty mapping")

    sum_stage_caps = sum(float(v) for v in stage_caps.values())
    if sum_stage_caps > total_cap + 1e-6:
        raise PlanValidationError(
            f"Sum of stage_caps_gpu_h ({sum_stage_caps}) exceeds budget_gpu_h ({total_cap})"
        )

    probe_tasks = set(config.get("probe_tasks", []))
    probe_cap = float(config.get("probe_cap_each_gpu_h", 30.0))
    p3_tasks = set(config.get("p3_tasks", ["T20", "T23", "T26"]))
    max_p3_dirs = int(config.get("max_p3_directions", 2))

    tasks = config.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise PlanValidationError("tasks must be a non-empty list of concrete tasks")

    by_id: Dict[str, Dict[str, Any]] = {}
    seen_task_seeds: Set[Tuple[str, int]] = set()
    stage_task_sums: Dict[str, float] = {k: 0.0 for k in stage_caps}
    p3_budgets: List[float] = []

    for idx, t in enumerate(tasks):
        if not isinstance(t, dict):
            raise PlanValidationError(f"Task at index {idx} must be a mapping")
        if t.get("template") or t.get("unexpanded"):
            raise PlanValidationError(f"Unexpanded template task forbidden: {t.get('task_id', idx)}")
        tid = str(t.get("task_id", "")).strip()
        if not tid or "-" in tid or ".." in tid:
            raise PlanValidationError(f"Invalid or unexpanded task_id: `{tid}`")
        if tid in by_id:
            raise PlanValidationError(f"Duplicate task_id: `{tid}`")

        stage = str(t.get("stage", ""))
        if stage not in stage_caps:
            raise PlanValidationError(f"Task `{tid}` has unknown stage `{stage}`")

        bud = float(t.get("budget_gpu_h", -1.0))
        if bud < 0:
            raise PlanValidationError(f"Task `{tid}` has negative budget_gpu_h: {bud}")
        if tid in probe_tasks and bud > probe_cap + 1e-6:
            raise PlanValidationError(
                f"Probe task `{tid}` budget ({bud}) exceeds probe_cap_each_gpu_h ({probe_cap})"
            )

        timeout_min = float(t.get("timeout_minutes", 0))
        if timeout_min <= 0:
            raise PlanValidationError(f"Task `{tid}` must have positive timeout_minutes")

        cmd = t.get("command")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
            raise PlanValidationError(
                f"Task `{tid}` command must be a non-empty argv list[str] (shell strings forbidden)"
            )

        seeds = t.get("seeds", [0])
        if not isinstance(seeds, list) or not seeds:
            raise PlanValidationError(f"Task `{tid}` must have non-empty seeds list")
        for s in seeds:
            key = (tid, int(s))
            if key in seen_task_seeds:
                raise PlanValidationError(f"Duplicate (task_id, seed) pair: {key}")
            seen_task_seeds.add(key)

        if tid in p3_tasks and stage == "P3":
            p3_budgets.append(bud)
        else:
            stage_task_sums[stage] = stage_task_sums.get(stage, 0.0) + bud

        by_id[tid] = t

    # Verify stage budgets (accounting for max_p3_directions on P3)
    for st, cap in stage_caps.items():
        if st == "P3" and p3_budgets:
            top_k = sum(sorted(p3_budgets, reverse=True)[:max_p3_dirs])
            effective_sum = stage_task_sums.get(st, 0.0) + top_k
        else:
            effective_sum = stage_task_sums.get(st, 0.0)
        if effective_sum > float(cap) + 1e-6:
            raise PlanValidationError(
                f"Stage `{st}` effective task budgets ({effective_sum}) exceed stage cap ({cap})"
            )

    # Verify all dependencies exist and DAG is acyclic (Kahn's algorithm)
    in_degree: Dict[str, int] = {tid: 0 for tid in by_id}
    children: Dict[str, List[str]] = {tid: [] for tid in by_id}
    for tid, t in by_id.items():
        deps = t.get("deps", [])
        if not isinstance(deps, list):
            raise PlanValidationError(f"Task `{tid}` deps must be a list")
        for dep in deps:
            if dep not in by_id:
                raise PlanValidationError(f"Task `{tid}` depends on unknown task `{dep}`")
            if dep == tid:
                raise PlanValidationError(f"Task `{tid}` cannot depend on itself")
            children[dep].append(tid)
            in_degree[tid] += 1

    queue = deque(sorted(tid for tid, deg in in_degree.items() if deg == 0))
    topo: List[str] = []
    while queue:
        curr = queue.popleft()
        topo.append(curr)
        for nxt in sorted(children[curr]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo) != len(by_id):
        cyclic = sorted(tid for tid, deg in in_degree.items() if deg > 0)
        raise PlanValidationError(f"Cyclic dependency detected in campaign DAG: {cyclic}")

    return topo


def build_backend_pool_from_config(
    config: Dict[str, Any],
    *,
    backend_override: Optional[str] = None,
    mock_slots: int = 5,
) -> BackendPool:
    """Instantiate ComputeBackend objects from campaign/local config."""
    if backend_override == "mock":
        return BackendPool([MockBackend(name="mock", host="mock-host", num_slots=mock_slots)])

    backends: List[ComputeBackend] = []
    for entry in config.get("backends", []):
        if not entry.get("enabled", True):
            continue
        btype = str(entry.get("type", "")).lower()
        name = str(entry.get("name", btype))
        host = str(entry.get("host", name))
        if btype == "mock":
            backends.append(
                MockBackend(
                    name=name,
                    host=host,
                    num_slots=int(entry.get("num_slots", mock_slots)),
                    vram_mb=int(entry.get("vram_gb", 32)) * 1024,
                    config=entry,
                )
            )
        elif btype == "local_nvidia":
            backends.append(LocalNvidiaBackend(name=name, host=host, config=entry))
        elif btype == "slurm":
            backends.append(SlurmBackend(name=name, host=host, config=entry))

    if not backends:
        backends.append(LocalNvidiaBackend(name="local_nvidia"))
    return BackendPool(backends)


class CampaignScheduler:
    """Central multi-host GPU campaign orchestrator."""

    def __init__(
        self,
        config: Dict[str, Any],
        *,
        db: Optional[CampaignDB] = None,
        pool: Optional[BackendPool] = None,
        repo_root: Optional[Path | str] = None,
        git_fingerprint: Optional[Tuple[str, str]] = None,
        data_hash: str = "",
        split_hash: str = "",
    ) -> None:
        self.config = copy.deepcopy(config)
        self.topo_order = validate_campaign_plan(self.config)
        self.repo_root = Path(repo_root or self.config.get("_repo_root") or Path.cwd()).resolve()

        paths = self.config.get("paths", {})
        self.runs_dir = self._resolve_path(paths.get("runs_dir", "runs"))
        self.reports_dir = self._resolve_path(paths.get("reports_dir", "reports"))
        self.state_db_path = self._resolve_path(paths.get("state_db", "runs/state.sqlite"))
        self.lock_path = self.runs_dir / "supervisor.lock"

        self.db = db if db is not None else CampaignDB(self.state_db_path)
        self.pool = pool if pool is not None else build_backend_pool_from_config(self.config)
        self.git_commit, self.dirty_diff_hash = (
            git_fingerprint if git_fingerprint is not None else get_git_fingerprint(self.repo_root)
        )
        self.data_hash = data_hash
        self.split_hash = split_hash

        # Initialize campaign metadata defaults without clobbering prior unlock state
        self.db.ensure_meta_default("campaign_name", str(self.config.get("campaign", "deeph_metal")))
        self.db.ensure_meta_default("test_locked", "1" if self.config.get("test_locked", True) else "0")
        self.db.ensure_meta_default("drain_requested", "0")

        self.stage_caps = {k: float(v) for k, v in self.config.get("stage_caps_gpu_h", {}).items()}
        self.total_cap = float(self.config.get("budget_gpu_h", 1440.0))
        self.probe_tasks = list(self.config.get("probe_tasks", ["T18", "T21", "T24"]))
        self.probe_cap_each = float(self.config.get("probe_cap_each_gpu_h", 30.0))
        self.p3_tasks = list(self.config.get("p3_tasks", ["T20", "T23", "T26"]))
        self.max_p3_directions = int(self.config.get("max_p3_directions", 2))
        self.max_transient_retries = int(self.config.get("max_transient_retries", 1))
        self.max_oom_reconfigs = int(self.config.get("max_oom_reconfigs", 1))
        self.env_whitelist = list(
            self.config.get(
                "env_whitelist",
                [
                    "PATH",
                    "CUDA_VISIBLE_DEVICES",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                ],
            )
        )
        self.tasks_by_id: Dict[str, Dict[str, Any]] = {
            t["task_id"]: t for t in self.config.get("tasks", [])
        }
        self._active_handles: Dict[int, JobHandle] = {}  # attempt_id -> JobHandle
        self._last_status_refresh_wall: float = 0.0

    def _resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.repo_root / p)

    # ------------------------------------------------------------------
    # Plan expansion & idempotent registration
    # ------------------------------------------------------------------
    def build_run_specs(self) -> List[Dict[str, Any]]:
        """Expand concrete tasks × seeds into deterministic run specifications."""
        specs: List[Dict[str, Any]] = []
        for tid in self.topo_order:
            t = self.tasks_by_id[tid]
            seeds = [int(s) for s in t.get("seeds", [0])]
            task_cap = float(t.get("budget_gpu_h", 0.0))
            per_seed_cap = (task_cap / len(seeds)) if len(seeds) > 0 else task_cap
            precision = str(t.get("precision", "fp32"))
            parent_ckpt = str(t.get("parent_ckpt", ""))
            t_data_hash = str(t.get("data_hash", self.data_hash))
            t_split_hash = str(t.get("split_hash", self.split_hash))

            for seed in seeds:
                resolved_cfg = {
                    "task_id": tid,
                    "stage": t["stage"],
                    "direction": t.get("direction", "core"),
                    "command": t["command"],
                    "gpus": int(t.get("gpus", self.config.get("gpus_per_run", 1))),
                    "precision": precision,
                    "seed": seed,
                    "window_eV": self.config.get("window_eV", 0.25),
                    "tolerance_meV": self.config.get("tolerance_meV", 10),
                    "params": copy.deepcopy(t.get("params", {})),
                }
                run_id = compute_run_id(
                    task_id=tid,
                    git_commit=self.git_commit,
                    dirty_diff_hash=self.dirty_diff_hash,
                    data_hash=t_data_hash,
                    split_hash=t_split_hash,
                    parent_ckpt=parent_ckpt,
                    resolved_config=resolved_cfg,
                    precision=precision,
                    seed=seed,
                )
                specs.append(
                    {
                        "run_id": run_id,
                        "task_id": tid,
                        "stage": t["stage"],
                        "direction": t.get("direction", "core"),
                        "seed": seed,
                        "state": "pending",
                        "parent_run_id": None,
                        "deps": list(t.get("deps", [])),
                        "priority": int(t.get("priority", 50)),
                        "gpus_required": int(t.get("gpus", self.config.get("gpus_per_run", 1))),
                        "min_vram_gb": float(t.get("min_vram_gb", 0.0)),
                        "preferred_host": t.get("preferred_host"),
                        "pinned_slot": str(t["pinned_slot"]) if t.get("pinned_slot") else None,
                        "uses_test_split": bool(t.get("uses_test_split", False)),
                        "requires_checkpoint": bool(t.get("requires_checkpoint", False)),
                        "is_probe": bool(t.get("is_probe", tid in self.probe_tasks)),
                        "budget_cap_gpu_h": per_seed_cap,
                        "task_budget_cap_gpu_h": task_cap,
                        "config": resolved_cfg,
                        "command": list(t["command"]),
                        "precision": precision,
                        "data_hash": t_data_hash,
                        "split_hash": t_split_hash,
                        "parent_ckpt": parent_ckpt,
                    }
                )
        return specs

    def sync_plan_to_db(self) -> Dict[str, int]:
        """Register expanded runs into SQLite; skip already-verified succeeded runs."""
        specs = self.build_run_specs()
        created = 0
        skipped_succeeded = 0
        existing = 0
        for sp in specs:
            rid, is_new = self.db.upsert_run(sp)
            if is_new:
                created += 1
            else:
                row = self.db.get_run(rid)
                if row and row["state"] == "succeeded" and int(row["validated"]) == 1:
                    skipped_succeeded += 1
                else:
                    existing += 1
        self.refresh_dag_states()
        return {
            "total_specs": len(specs),
            "created": created,
            "existing": existing,
            "skipped_succeeded": skipped_succeeded,
        }

    # ------------------------------------------------------------------
    # DAG state propagation, test_locked, P3 direction pruning
    # ------------------------------------------------------------------
    def _latest_lineage_runs_by_task_seed(
        self, runs: List[Dict[str, Any]]
    ) -> Dict[str, Dict[int, Dict[str, Any]]]:
        """Map task_id -> {seed -> latest run in lineage (handles OOM reconfig replacement)."""
        grouped: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
        for r in runs:
            grouped.setdefault(r["task_id"], {}).setdefault(int(r["seed"]), []).append(r)

        latest: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for tid, by_seed in grouped.items():
            latest[tid] = {}
            for seed, rlist in by_seed.items():
                # Prefer succeeded validated, else latest created (e.g., OOM reconfig child)
                succeeded = [r for r in rlist if r["state"] == "succeeded" and int(r["validated"]) == 1]
                if succeeded:
                    latest[tid][seed] = succeeded[-1]
                else:
                    rlist_sorted = sorted(rlist, key=lambda x: (float(x["created_at"]), int(x["oom_reconfigs"])))
                    latest[tid][seed] = rlist_sorted[-1]
        return latest

    def refresh_dag_states(self) -> None:
        """Promote pending->ready, block children of failed parents, enforce test_locked & P3 cap."""
        runs = self.db.list_runs()
        latest_by_task = self._latest_lineage_runs_by_task_seed(runs)
        test_locked = self.db.is_test_locked()
        active_p3_dirs = self.db.count_active_p3_directions(self.p3_tasks)

        for r in runs:
            state = r["state"]
            if state in {"running", "succeeded", "failed", "cancelled", "pruned"}:
                continue

            rid = r["run_id"]
            tid = r["task_id"]
            deps: List[str] = json.loads(r["deps_json"] or "[]")

            # Check if P3 direction cap already reached by other directions
            if tid in self.p3_tasks and r["direction"] not in active_p3_dirs:
                if len(active_p3_dirs) >= self.max_p3_directions:
                    self.db.set_run_state(
                        rid,
                        "pruned",
                        failure_category="p3_direction_cap",
                        failure_reason=(
                            f"Pruned: max_p3_directions={self.max_p3_directions} already "
                            f"filled by {sorted(active_p3_dirs)}"
                        ),
                    )
                    continue

            # Evaluate dependencies
            blocked_by: List[str] = []
            all_deps_ok = True
            for dep_tid in deps:
                dep_seeds = latest_by_task.get(dep_tid, {})
                if not dep_seeds:
                    all_deps_ok = False
                    continue
                for dep_run in dep_seeds.values():
                    ds = dep_run["state"]
                    if ds == "succeeded" and int(dep_run["validated"]) == 1:
                        continue
                    all_deps_ok = False
                    if ds in {"failed", "blocked", "cancelled", "pruned"}:
                        blocked_by.append(
                            f"{dep_tid}({dep_run['run_id']}:{ds}/{dep_run.get('failure_category') or '-'})"
                        )

            if blocked_by:
                if state != "blocked":
                    self.db.set_run_state(
                        rid,
                        "blocked",
                        failure_category="dependency_blocked",
                        failure_reason=f"Blocked by upstream failure: {', '.join(blocked_by)}",
                    )
                continue

            # Check locked test split
            if int(r["uses_test_split"]) == 1 and test_locked:
                if state != "blocked":
                    self.db.set_run_state(
                        rid,
                        "blocked",
                        failure_category="test_locked",
                        failure_reason=(
                            "test_locked=True: freeze model, seeds, thresholds and complete T16/T17 "
                            "before calling `unlock-test`"
                        ),
                    )
                continue

            if all_deps_ok:
                if state in {"pending", "blocked"}:
                    # Only auto-unblock if previously blocked by test_locked or dependency
                    if state == "pending" or r.get("failure_category") in {
                        "test_locked",
                        "dependency_blocked",
                        None,
                    }:
                        self.db.set_run_state(rid, "ready")
            else:
                if state == "blocked" and r.get("failure_category") in {"test_locked", "dependency_blocked"}:
                    self.db.set_run_state(rid, "pending")

    # ------------------------------------------------------------------
    # Safe orphan recovery (NEVER blindly kills/restarts live jobs!)
    # ------------------------------------------------------------------
    def reconcile_orphans(self) -> Dict[str, int]:
        """Inspect running attempts from previous supervisor run; adopt live ones, finalize dead ones."""
        adopted = 0
        finalized_dead = 0
        running_attempts = self.db.list_attempts(state="running")

        for att in running_attempts:
            backend = self.pool.backends.get(att["backend_name"]) or self.pool.get_by_host(att["host"])
            handle = JobHandle(
                backend_name=att["backend_name"],
                backend_type=att["backend_type"],
                host=att["host"],
                lease_key=att["lease_key"],
                attempt_dir=att["attempt_dir"],
                pid=att["pid"],
                proc_start_time=att["proc_start_time"],
                slurm_job_id=att["slurm_job_id"],
                gpu_uuid=att["gpu_uuid"],
            )
            if backend is None:
                # Unknown backend after config change; conservatively do NOT kill, mark event
                self.db.log_event(
                    "WARNING",
                    "orphan_unknown_backend",
                    att["run_id"],
                    {"attempt_id": att["attempt_id"], "backend": att["backend_name"]},
                )
                continue

            status = backend.poll(handle)
            if status.alive:
                # CRITICAL §6.1.2 rule: live process verified via host/pid/start_time/Slurm -> ADOPT!
                self._active_handles[att["attempt_id"]] = handle
                adopted += 1
                self.db.log_event(
                    "INFO",
                    "orphan_adopted_live",
                    att["run_id"],
                    {
                        "attempt_id": att["attempt_id"],
                        "pid": att["pid"],
                        "slurm_job_id": att["slurm_job_id"],
                        "state": status.state_str,
                    },
                )
            else:
                # Definitively exited/dead -> finalize, bill, release lease, route retry/validation
                self._handle_finished_attempt(att, status)
                finalized_dead += 1

        return {"adopted": adopted, "finalized_dead": finalized_dead}

    # ------------------------------------------------------------------
    # Attempt dispatch, polling, failure handling & OOM reconfig
    # ------------------------------------------------------------------
    def _build_oom_reconfig_run(self, failed_run: Dict[str, Any]) -> Optional[str]:
        """Create a new run_id linked via parent_run_id with reduced-memory overrides."""
        tid = failed_run["task_id"]
        t_def = self.tasks_by_id.get(tid, {})
        orig_cfg = json.loads(failed_run["config_json"] or "{}")
        new_cfg = copy.deepcopy(orig_cfg)
        params = dict(new_cfg.get("params", {}))

        overrides = dict(t_def.get("oom_reconfig_overrides", {}))
        if not overrides:
            overrides = {
                "grad_checkpoint": True,
                "k_chunk_size": max(1, int(params.get("k_chunk_size", 4)) // 2),
                "max_ao_bucket": max(128, int(params.get("max_ao_bucket", 1024)) // 2),
            }
        params.update(overrides)
        params["oom_reconfig_round"] = int(failed_run["oom_reconfigs"]) + 1
        new_cfg["params"] = params

        # Append CLI flags if command supports reconfig or pass via resolved config/env
        new_cmd = list(json.loads(failed_run["command_json"] or "[]"))
        new_cfg["command"] = new_cmd

        new_run_id = compute_run_id(
            task_id=tid,
            git_commit=self.git_commit,
            dirty_diff_hash=self.dirty_diff_hash,
            data_hash=failed_run.get("data_hash", ""),
            split_hash=failed_run.get("split_hash", ""),
            parent_ckpt=failed_run.get("parent_ckpt", ""),
            resolved_config=new_cfg,
            precision=failed_run.get("precision", "fp32"),
            seed=int(failed_run["seed"]),
        )
        remaining_cap = max(0.0, float(failed_run["budget_cap_gpu_h"]) - float(failed_run["spent_gpu_h"]))
        spec = {
            "run_id": new_run_id,
            "task_id": tid,
            "stage": failed_run["stage"],
            "direction": failed_run["direction"],
            "seed": int(failed_run["seed"]),
            "state": "ready",
            "parent_run_id": failed_run["run_id"],
            "deps": json.loads(failed_run["deps_json"] or "[]"),
            "priority": int(failed_run["priority"]),
            "gpus_required": int(failed_run["gpus_required"]),
            "min_vram_gb": float(failed_run["min_vram_gb"]),
            "preferred_host": failed_run.get("preferred_host"),
            "pinned_slot": failed_run.get("pinned_slot"),
            "uses_test_split": bool(failed_run["uses_test_split"]),
            "requires_checkpoint": bool(failed_run["requires_checkpoint"]),
            "is_probe": bool(failed_run["is_probe"]),
            "budget_cap_gpu_h": remaining_cap,
            "task_budget_cap_gpu_h": float(failed_run["task_budget_cap_gpu_h"]),
            "oom_reconfigs": int(failed_run["oom_reconfigs"]) + 1,
            "config": new_cfg,
            "command": new_cmd,
            "precision": failed_run["precision"],
            "data_hash": failed_run.get("data_hash", ""),
            "split_hash": failed_run.get("split_hash", ""),
            "parent_ckpt": failed_run.get("parent_ckpt", ""),
        }
        self.db.upsert_run(spec)
        self.db.log_event(
            "WARNING",
            "oom_reconfig_spawned",
            new_run_id,
            {
                "parent_run_id": failed_run["run_id"],
                "overrides": overrides,
                "remaining_cap_gpu_h": remaining_cap,
            },
        )
        return new_run_id

    def _handle_finished_attempt(self, att: Dict[str, Any], status: Any) -> None:
        attempt_id = int(att["attempt_id"])
        run_id = att["run_id"]
        run = self.db.get_run(run_id)
        if run is None:
            return

        adir = Path(att["attempt_dir"])
        backend = self.pool.backends.get(att["backend_name"]) or self.pool.get_by_host(att["host"])
        is_remote_ssh = isinstance(backend, SlurmBackend) and bool(backend.ssh_alias)

        result_text_override: Optional[str] = None
        remote_ckpt_readable: Optional[bool] = None
        precheck_text: Optional[str] = None
        stderr_text: Optional[str] = None
        stdout_text: Optional[str] = None

        if is_remote_ssh and backend is not None:
            result_text_override = backend.read_attempt_file(adir, "result.json")
            precheck_text = backend.read_attempt_file(adir, "precheck_failed.json")
            stderr_text = backend.read_attempt_file(adir, "stderr.log") or ""
            stdout_text = backend.read_attempt_file(adir, "stdout.log") or ""
            if bool(run["requires_checkpoint"]):
                best_txt = backend.read_attempt_file(adir, "best.ckpt")
                last_txt = backend.read_attempt_file(adir, "last.ckpt")
                remote_ckpt_readable = bool((best_txt and len(best_txt) > 0) or (last_txt and len(last_txt) > 0))

        validation = validate_attempt_output(
            adir,
            exit_code=status.exit_code,
            expected_split_hash=run.get("split_hash", ""),
            expected_data_hash=run.get("data_hash", ""),
            requires_checkpoint=bool(run["requires_checkpoint"]),
            result_text_override=result_text_override if is_remote_ssh and result_text_override is not None else None,
            remote_ckpt_readable=remote_ckpt_readable,
        )

        if validation.ok:
            self.db.finalize_attempt(
                attempt_id,
                attempt_state="succeeded",
                run_state="succeeded",
                exit_code=status.exit_code,
                validated=True,
                result_path=validation.result_path,
                metrics=validation.metrics,
                billing_category="compute",
            )
            return

        # Classify failure
        fc = classify_failure(
            adir,
            exit_code=status.exit_code,
            status_reason=status.reason,
            validation=validation,
            precheck_text=precheck_text,
            stderr_text=stderr_text,
            stdout_text=stdout_text,
        )

        # 1. Transient retry (same run_id, up to max_transient_retries)
        if fc.retryable_transient and int(run["transient_retries"]) < self.max_transient_retries:
            self.db.finalize_attempt(
                attempt_id,
                attempt_state="failed",
                run_state="ready",
                exit_code=status.exit_code,
                failure_category=fc.category,
                failure_reason=f"Transient retry scheduled: {fc.reason}",
                increment_transient_retry=True,
                billing_category="retry",
            )
            return

        # 2. OOM reconfiguration (new run_id linked to parent_run_id, up to max_oom_reconfigs)
        if fc.reconfigurable_oom:
            if int(run["oom_reconfigs"]) < self.max_oom_reconfigs:
                self.db.finalize_attempt(
                    attempt_id,
                    attempt_state="failed",
                    run_state="failed",
                    exit_code=status.exit_code,
                    failure_category="oom",
                    failure_reason=f"{fc.reason} (spawning OOM-reconfigured child run)",
                    billing_category="failure",
                )
                updated_run = self.db.get_run(run_id)
                if updated_run is not None:
                    self._build_oom_reconfig_run(updated_run)
                return
            else:
                # Persistent OOM even after reconfiguration -> §6.1.4 Colab request!
                self.db.finalize_attempt(
                    attempt_id,
                    attempt_state="failed",
                    run_state="failed",
                    exit_code=status.exit_code,
                    failure_category="oom",
                    failure_reason=f"Persistent OOM after {run['oom_reconfigs']} reconfig(s): {fc.reason}",
                    billing_category="failure",
                )
                updated_run = self.db.get_run(run_id)
                if updated_run is not None:
                    generate_colab_request(
                        updated_run,
                        self.db.list_attempts(run_id=run_id),
                        self.reports_dir / "colab_request.md",
                    )
                return

        # 3. Hard-block or terminal failure (NaN, label_mismatch, bad_overlap, bad_data_hash, retries exhausted)
        self.db.finalize_attempt(
            attempt_id,
            attempt_state="failed",
            run_state="failed",
            exit_code=status.exit_code,
            failure_category=fc.category,
            failure_reason=fc.reason,
            billing_category="failure",
        )

    def _poll_active_attempts(self) -> int:
        """Poll all active attempts, update monotonic billing & heartbeats, finalize finished ones."""
        health_cfg = self.config.get("health", {})
        stall_min = float(health_cfg.get("stall_timeout_minutes", 45.0))
        compile_grace = float(health_cfg.get("compile_grace_minutes", 20.0))

        still_running = 0
        for att in self.db.list_attempts(state="running"):
            attempt_id = int(att["attempt_id"])
            backend = self.pool.backends.get(att["backend_name"]) or self.pool.get_by_host(att["host"])
            handle = self._active_handles.get(attempt_id) or JobHandle(
                backend_name=att["backend_name"],
                backend_type=att["backend_type"],
                host=att["host"],
                lease_key=att["lease_key"],
                attempt_dir=att["attempt_dir"],
                pid=att["pid"],
                proc_start_time=att["proc_start_time"],
                slurm_job_id=att["slurm_job_id"],
                gpu_uuid=att["gpu_uuid"],
            )
            if backend is None:
                continue

            status = backend.poll(handle)
            # Update real GPU UUID discovered by Slurm precheck
            if status.gpu_uuid and status.gpu_uuid != att.get("gpu_uuid"):
                self.db.attach_attempt_process(attempt_id, gpu_uuid=status.gpu_uuid)
                handle.gpu_uuid = status.gpu_uuid

            # Read worker heartbeat if present (supports both local and SSH-remote Slurm)
            hb: Optional[Dict[str, Any]] = None
            if isinstance(backend, SlurmBackend) and backend.ssh_alias:
                raw_hb = backend.read_attempt_file(att["attempt_dir"], "heartbeat.json")
                if raw_hb:
                    try:
                        hb = json.loads(raw_hb)
                    except json.JSONDecodeError:
                        hb = None
            else:
                hb = read_heartbeat(att["attempt_dir"])
            if hb is not None:
                self.db.update_attempt_heartbeat(
                    attempt_id,
                    heartbeat_wall=float(hb.get("timestamp", time.time())),
                    step=hb.get("step"),
                    loss=hb.get("loss"),
                    gpu_uuid=hb.get("gpu_uuid") or status.gpu_uuid,
                )

            if status.finished:
                self._active_handles.pop(attempt_id, None)
                self._handle_finished_attempt(att, status)
            else:
                # Advance clock without billing during Slurm PENDING wait (§6.1.2: 纯等待不计!)
                if status.state_str in {"PENDING", "PD", "CONFIGURING", "CF"}:
                    self.db.advance_pending_clock(attempt_id)
                else:
                    self.db.bill_attempt_monotonic(attempt_id, category="compute")
                # Check stall (log warning, do NOT blindly kill unless configured)
                stall_msg = detect_stall(
                    att,
                    hb,
                    now_wall=time.time(),
                    stall_timeout_minutes=stall_min,
                    compile_grace_minutes=compile_grace,
                )
                if stall_msg:
                    self.db.log_event(
                        "WARNING",
                        "attempt_stall_detected",
                        att["run_id"],
                        {"attempt_id": attempt_id, "detail": stall_msg},
                    )
                still_running += 1
        return still_running

    def _dispatch_ready_runs(
        self,
        *,
        max_workers: Optional[int],
        healthy_backends: Set[str],
    ) -> int:
        """Dispatch ready runs onto available healthy slots respecting worker limit & 3-tier budget."""
        active_attempts = self.db.list_attempts(state="running")
        active_gpu_runs = sum(
            1
            for a in active_attempts
            if (self.db.get_run(a["run_id"]) or {}).get("gpus_required", 1) > 0
        )
        leased_keys = {le["lease_key"] for le in self.db.list_active_leases()}
        available_slots = self.pool.discover_all_slots(
            leased_keys=leased_keys,
            healthy_backends=healthy_backends,
        )

        # Sort ready runs by (stage_order, priority, task_id, seed)
        ready_runs = [r for r in self.db.list_runs(state="ready") if int(r["paused"]) == 0]
        ready_runs.sort(
            key=lambda r: (
                STAGE_ORDER.get(r["stage"], 99),
                int(r["priority"]),
                r["task_id"],
                int(r["seed"]),
            )
        )

        dispatched = 0
        for run in ready_runs:
            run_id = run["run_id"]
            gpus_req = int(run["gpus_required"])

            if gpus_req > 0:
                if max_workers is not None and (active_gpu_runs + dispatched) >= max_workers:
                    break
                slot = self.pool.select_slot(
                    available_slots,
                    min_vram_gb=float(run["min_vram_gb"]),
                    preferred_host=run.get("preferred_host"),
                    pinned_slot=run.get("pinned_slot"),
                )
                if slot is None:
                    continue
                backend = self.pool.get(slot.backend_name)
                lease_key = slot.lease_key
                host = slot.host
                gpu_uuid = slot.gpu_uuid
                require_lease = True
            else:
                # CPU-only task (e.g., T01/T02): pick first healthy backend without GPU lease
                if not healthy_backends:
                    continue
                bname = sorted(healthy_backends)[0]
                backend = self.pool.get(bname)
                slot = None
                lease_key = f"{backend.host}::cpu::{run_id}"
                host = backend.host
                gpu_uuid = "CPU"
                require_lease = False

            base_runs_dir = (
                Path(backend.workdir) / "runs"
                if isinstance(backend, SlurmBackend) and backend.ssh_alias
                else self.runs_dir
            )
            attempt_dir_tpl = str(base_runs_dir / run_id / "attempt_{attempt_num}")
            try:
                attempt_id, attempt_num, _reserved = self.db.try_claim_run_and_lease(
                    run_id=run_id,
                    lease_key=lease_key,
                    host=host,
                    gpu_uuid=gpu_uuid,
                    backend_name=backend.name,
                    backend_type=backend.backend_type,
                    attempt_dir=attempt_dir_tpl,
                    stage_caps=self.stage_caps,
                    total_cap=self.total_cap,
                    probe_tasks=self.probe_tasks,
                    probe_cap_each=self.probe_cap_each,
                    p3_tasks=self.p3_tasks,
                    max_p3_directions=self.max_p3_directions,
                    require_gpu_lease=require_lease,
                )
            except (BudgetExceededError, LeaseConflictError, PermissionError) as exc:
                self.db.log_event(
                    "INFO",
                    "dispatch_skipped",
                    run_id,
                    {"reason": str(exc)},
                )
                continue

            attempt_dir = backend.resolve_attempt_dir(self.runs_dir, run_id, attempt_num)
            resolved_cfg = json.loads(run["config_json"] or "{}")
            cmd = list(json.loads(run["command_json"] or "[]"))
            if cmd and cmd[0] in {"python", "python3"} and backend.config.get("python_bin"):
                cmd[0] = str(backend.config["python_bin"])

            # Write resolved.yaml & command.json (strictly whitelisted env, zero secrets!)
            safe_env = filter_env_whitelist(
                dict(os.environ),
                self.env_whitelist,
                overrides={
                    "DEEPH_RUN_ID": run_id,
                    "DEEPH_TASK_ID": run["task_id"],
                    "DEEPH_ATTEMPT_NUM": str(attempt_num),
                    "DEEPH_ATTEMPT_DIR": str(attempt_dir),
                    "DEEPH_RESOLVED_CONFIG": str(attempt_dir / "resolved.yaml"),
                    "DEEPH_DATA_HASH": str(run.get("data_hash") or ""),
                    "DEEPH_SPLIT_HASH": str(run.get("split_hash") or ""),
                    "DEEPH_OOM_RECONFIG_ROUND": str(int(run.get("oom_reconfigs", 0))),
                },
            )
            cmd_payload = {
                "run_id": run_id,
                "task_id": run["task_id"],
                "attempt_num": attempt_num,
                "backend": backend.name,
                "host": host,
                "gpu_uuid": gpu_uuid,
                "command": cmd,
                "env_keys": sorted(safe_env.keys()),
                "started_wall": time.time(),
            }
            if isinstance(backend, SlurmBackend) and backend.ssh_alias:
                backend.write_attempt_file(attempt_dir, "resolved.yaml", json.dumps(resolved_cfg, indent=2, sort_keys=True) + "\n")
                backend.write_attempt_file(attempt_dir, "command.json", json.dumps(cmd_payload, indent=2, sort_keys=True) + "\n")
            else:
                attempt_dir.mkdir(parents=True, exist_ok=True)
                write_json_atomic(attempt_dir / "resolved.yaml", resolved_cfg)
                write_json_atomic(attempt_dir / "command.json", cmd_payload)

            t_def = self.tasks_by_id.get(run["task_id"], {})
            timeout_s = int(float(t_def.get("timeout_minutes", 60)) * 60)
            spec = LaunchSpec(
                run_id=run_id,
                attempt_num=attempt_num,
                task_id=run["task_id"],
                attempt_dir=attempt_dir,
                command=cmd,
                env=safe_env,
                workdir=str(backend.config.get("workdir") or self.repo_root),
                gpus=gpus_req,
                cpus=int(backend.config.get("cpus_per_gpu", 4)) * max(1, gpus_req),
                mem_gb=int(backend.config.get("mem_gb_per_gpu", 32)) * max(1, gpus_req),
                timeout_seconds=timeout_s,
                slot=slot,
            )

            try:
                handle = backend.launch(spec)
            except Exception as exc:
                self.db.finalize_attempt(
                    attempt_id,
                    attempt_state="failed",
                    run_state="ready" if int(run["transient_retries"]) < self.max_transient_retries else "failed",
                    exit_code=-1,
                    failure_category="transient",
                    failure_reason=f"Launch error on {backend.name}: {exc}",
                    increment_transient_retry=True,
                    billing_category="retry",
                )
                continue

            self.db.attach_attempt_process(
                attempt_id,
                pid=handle.pid,
                proc_start_time=handle.proc_start_time,
                slurm_job_id=handle.slurm_job_id,
                gpu_uuid=handle.gpu_uuid,
            )
            self._active_handles[attempt_id] = handle
            if slot is not None:
                available_slots = [s for s in available_slots if s.lease_key != slot.lease_key]
                dispatched += 1

        return dispatched

    def _resolve_worker_limit(self, workers: int | str | None) -> Optional[int]:
        """Parse `--workers <N|auto>` or config `max_workers: auto` -> Optional[int] (None = unlimited/auto)."""
        raw = workers if workers is not None else self.config.get("max_workers", "auto")
        if raw is None or str(raw).strip().lower() == "auto":
            return None
        val = int(raw)
        if val <= 0:
            raise ValueError(f"workers must be positive or 'auto', got {workers}")
        return val

    def run_loop(
        self,
        *,
        workers: int | str | None = None,
        resume: bool = True,
        poll_interval_seconds: float = 1.0,
        max_cycles: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Main single-supervisor dispatch & monitoring loop."""
        max_workers = self._resolve_worker_limit(workers)
        health_cfg = self.config.get("health", {})
        min_disk = float(health_cfg.get("min_free_disk_gb", 20.0))
        max_ram = float(health_cfg.get("max_ram_percent", 92.0))
        status_refresh_s = float(self.config.get("status_refresh_minutes", 30.0)) * 60.0

        with SupervisorLock(self.lock_path):
            self.db.set_meta("supervisor_pid", str(os.getpid()))
            self.sync_plan_to_db()
            orphan_info = self.reconcile_orphans() if resume else {"adopted": 0, "finalized_dead": 0}

            cycles = 0
            while True:
                cycles += 1
                running_cnt = self._poll_active_attempts()
                self.refresh_dag_states()

                # Check host health
                health_map = self.pool.check_all_health(
                    min_free_disk_gb=min_disk,
                    max_ram_percent=max_ram,
                )
                healthy_backends = {name for name, h in health_map.items() if h.ok}
                unhealthy_reasons = [
                    f"{name}: {'; '.join(h.reasons)}" for name, h in health_map.items() if not h.ok
                ]
                self.db.set_meta("paused_dispatch_reason", "; ".join(unhealthy_reasons))

                draining = self.db.is_drain_requested()
                dispatched = 0
                if not draining and healthy_backends:
                    dispatched = self._dispatch_ready_runs(
                        max_workers=max_workers,
                        healthy_backends=healthy_backends,
                    )

                # Refresh status.md periodically
                now_wall = time.time()
                if now_wall - self._last_status_refresh_wall >= status_refresh_s:
                    generate_status_report(self.db, self.config, self.reports_dir / "status.md")
                    self._last_status_refresh_wall = now_wall

                active_now = len(self.db.list_attempts(state="running"))
                if draining and active_now == 0:
                    break
                if active_now == 0 and dispatched == 0:
                    # Nothing running and nothing dispatchable -> done!
                    break
                if max_cycles is not None and cycles >= max_cycles:
                    break
                time.sleep(poll_interval_seconds)

            # Final status & decision report refresh
            generate_status_report(self.db, self.config, self.reports_dir / "status.md")
            generate_decision_report(self.db, self.config, self.reports_dir / "decision.md")
            return {
                "cycles": cycles,
                "orphans": orphan_info,
                "budget": self.db.get_budget_summary(self.stage_caps, self.total_cap),
                "runs": self.db.list_runs(),
            }

    # ------------------------------------------------------------------
    # Control operations: unlock-test, smoke
    # ------------------------------------------------------------------
    def unlock_test(self, reason: str, *, force: bool = False) -> None:
        """Unlock locked test split after verifying dev prerequisites (T14, T16, T17)."""
        if not force:
            runs = self.db.list_runs()
            latest = self._latest_lineage_runs_by_task_seed(runs)
            prereqs = ("T14", "T16", "T17")
            incomplete: List[str] = []
            for p in prereqs:
                if p not in latest or not latest[p]:
                    incomplete.append(p)
                    continue
                if not all(r["state"] == "succeeded" and int(r["validated"]) == 1 for r in latest[p].values()):
                    incomplete.append(p)
            if incomplete:
                raise RuntimeError(
                    f"Cannot unlock test split before dev prerequisites succeed: {', '.join(incomplete)} "
                    "(use --force only for explicit admin/test override)"
                )
        self.db.unlock_test(reason)
        self.refresh_dag_states()

    def run_smoke(
        self,
        *,
        workers: int = 1,
        steps_phase1: int = 2,
        steps_phase2: int = 4,
    ) -> Dict[str, Any]:
        """Run isolated multi-GPU smoke test billed strictly to T04 (P0 cap 4.0 GPU·h).

        Verifies:
        - Distinct GPU UUIDs across concurrent workers
        - Isolated output directories (`runs/smoke_<ts>_w<i>/`)
        - Checkpoint save & step continuity after resume (`steps_phase1 -> steps_phase2`)
        - Billing strictly attributed to T04; pauses and reports if T04 cap would be exceeded
        """
        t04_cap = float(self.tasks_by_id.get("T04", {}).get("budget_gpu_h", 4.0))
        summary = self.db.get_budget_summary(self.stage_caps, self.total_cap)
        t04_spent = summary["tasks"].get("T04", {}).get("spent_gpu_h", 0.0)
        if t04_spent >= t04_cap - 1e-9:
            return {
                "ok": False,
                "paused": True,
                "reason": f"T04 budget cap ({t04_cap:.4f} GPU·h) exhausted (spent={t04_spent:.4f})",
                "t04_spent_gpu_h": t04_spent,
            }

        leased = {le["lease_key"] for le in self.db.list_active_leases()}
        slots = self.pool.discover_all_slots(leased_keys=leased)
        if len(slots) < workers:
            return {
                "ok": False,
                "paused": True,
                "reason": f"Requested {workers} smoke workers, but only {len(slots)} healthy idle GPU slot(s) found",
                "available_slots": len(slots),
            }

        chosen_slots = slots[:workers]
        smoke_tag = f"smoke_{int(time.time())}"
        # Resolve real GPU UUID (from gpu_alloc.json or nvidia-smi) so Slurm cgroups CUDA_VISIBLE_DEVICES="0"
        # never produces duplicate "0" across distinct GPUs!
        worker_script = "\n".join(
            [
                "import json, os, socket, subprocess, sys, time",
                "from pathlib import Path",
                "adir = Path(os.environ['DEEPH_ATTEMPT_DIR'])",
                "adir.mkdir(parents=True, exist_ok=True)",
                "ckpt = adir / 'last.ckpt'",
                "start_step = json.loads(ckpt.read_text())['global_step'] if ckpt.exists() else 0",
                "target = int(sys.argv[1])",
                "gpu = ''",
                "alloc_p = adir / 'gpu_alloc.json'",
                "if alloc_p.exists():",
                "    try:",
                "        gpu = json.loads(alloc_p.read_text()).get('gpu_uuid', '')",
                "    except Exception:",
                "        gpu = ''",
                "if not gpu:",
                "    try:",
                "        nv = subprocess.run(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)",
                "        if nv.returncode == 0 and nv.stdout.strip():",
                "            gpu = nv.stdout.strip().splitlines()[0].strip()",
                "    except Exception:",
                "        gpu = ''",
                "if not gpu:",
                "    gpu = os.environ.get('DEEPH_MOCK_GPU_UUID', '') or os.environ.get('CUDA_VISIBLE_DEVICES', '')",
                "for s in range(start_step + 1, target + 1):",
                "    (adir / 'heartbeat.json').write_text(json.dumps({'timestamp': time.time(), 'step': s, 'loss': 1.0 / s, 'gpu_uuid': gpu}))",
                "    ckpt.write_text(json.dumps({'global_step': s, 'gpu_uuid': gpu, 'model_state': {'ok': True}}))",
                "    time.sleep(float(sys.argv[2]))",
                "(adir / 'result.json').write_text(json.dumps({'status': 'ok', 'host': socket.gethostname(), 'gpu_uuid': gpu, 'start_step': start_step, 'end_step': target, 'metrics': {'loss': 1.0 / target}}))",
                "os.sync() if hasattr(os, 'sync') else None",
            ]
        )

        # Phase 1: run to steps_phase1, then Phase 2: resume same dir to steps_phase2
        # Hold GPU longer on real Slurm/local GPUs so all N workers overlap simultaneously on distinct UUIDs
        is_mock = all(self.pool.get(s.backend_name).backend_type == "mock" for s in chosen_slots)
        step_sleep_s = 0.02 if is_mock else max(3.0, float(workers) * 1.0)
        smoke_runs_base = self.runs_dir / "t04_smoke"
        records: List[Dict[str, Any]] = []
        total_billed = 0.0
        for phase_idx, target_step in enumerate((steps_phase1, steps_phase2), start=1):
            t0_mono = time.monotonic()
            handles: List[Tuple[int, ComputeBackend, JobHandle, Path, GpuSlot]] = []
            for w_idx, slot in enumerate(chosen_slots):
                backend = self.pool.get(slot.backend_name)
                run_tag = f"t04_smoke/{smoke_tag}_w{w_idx}"
                adir = backend.resolve_attempt_dir(self.runs_dir, run_tag, 1)
                py_bin = str(backend.config.get("python_bin") or sys.executable)
                workdir = str(backend.config.get("workdir") or self.repo_root)
                spec = LaunchSpec(
                    run_id=run_tag,
                    attempt_num=phase_idx,
                    task_id="T04",
                    attempt_dir=adir,
                    command=[py_bin, "-c", worker_script, str(target_step), str(step_sleep_s)],
                    env=filter_env_whitelist(dict(os.environ), self.env_whitelist),
                    workdir=workdir,
                    gpus=1,
                    timeout_seconds=180,
                    slot=slot,
                )
                handle = backend.launch(spec)
                handles.append((w_idx, backend, handle, adir, slot))

            # Wait for all phase workers; cleanly retry once if Slurm lands on faulted GPU (exit 86)
            pending = list(handles)
            retried_workers: Set[int] = set()
            failed_workers: List[str] = []
            while pending:
                next_pending = []
                for item in pending:
                    w_idx, backend, handle, adir, slot = item
                    st = backend.poll(handle)
                    if not st.finished:
                        next_pending.append(item)
                    elif st.exit_code != 0:
                        if st.exit_code == 86 and w_idx not in retried_workers:
                            retried_workers.add(w_idx)
                            run_tag = f"t04_smoke/{smoke_tag}_w{w_idx}"
                            py_bin = str(backend.config.get("python_bin") or sys.executable)
                            workdir = str(backend.config.get("workdir") or self.repo_root)
                            retry_spec = LaunchSpec(
                                run_id=run_tag,
                                attempt_num=phase_idx,
                                task_id="T04",
                                attempt_dir=adir,
                                command=[py_bin, "-c", worker_script, str(target_step), str(step_sleep_s)],
                                env=filter_env_whitelist(dict(os.environ), self.env_whitelist),
                                workdir=workdir,
                                gpus=1,
                                timeout_seconds=180,
                                slot=slot,
                            )
                            new_handle = backend.launch(retry_spec)
                            handles[w_idx] = (w_idx, backend, new_handle, adir, slot)
                            next_pending.append((w_idx, backend, new_handle, adir, slot))
                        else:
                            failed_workers.append(f"w{w_idx}(rc={st.exit_code},state={st.state_str})")
                if next_pending:
                    time.sleep(0.05 if is_mock else 2.0)
                pending = next_pending

            elapsed_s = max(0.001, time.monotonic() - t0_mono)
            billed = self.db.record_direct_billing(
                run_id=f"{smoke_tag}_phase{phase_idx}",
                task_id="T04",
                stage="P0",
                gpus=len(chosen_slots),
                delta_seconds=elapsed_s,
                category="smoke",
                note=f"smoke workers={workers} phase={phase_idx} target_step={target_step}",
            )
            total_billed += billed

            if failed_workers:
                return {
                    "ok": False,
                    "workers": workers,
                    "phase": phase_idx,
                    "failed_workers": failed_workers,
                    "billed_to_task": "T04",
                    "billed_gpu_h": total_billed,
                }

            if phase_idx == 2:
                for w_idx, backend, _h, adir, slot in handles:
                    # Wait briefly for JuiceFS/NFS metadata flush on remote Slurm clusters
                    raw = None
                    for _ in range(5):
                        raw = backend.read_attempt_file(adir, "result.json")
                        if raw:
                            break
                        time.sleep(0.5 if not is_mock else 0.01)
                    if not raw:
                        return {
                            "ok": False,
                            "workers": workers,
                            "reason": f"Missing result.json for worker {w_idx} at {adir}",
                            "billed_to_task": "T04",
                            "billed_gpu_h": total_billed,
                        }
                    res = json.loads(raw)
                    records.append(
                        {
                            "worker": w_idx,
                            "host": res.get("host") or slot.host,
                            "gpu_uuid": res.get("gpu_uuid") or slot.gpu_uuid,
                            "attempt_dir": str(adir),
                            "resumed_from_step": res.get("start_step"),
                            "final_step": res.get("end_step"),
                        }
                    )

        uuids = [r["gpu_uuid"] for r in records]
        dirs = [r["attempt_dir"] for r in records]
        distinct_uuids = len(set(uuids)) == len(records)
        isolated_dirs = len(set(dirs)) == len(records)
        step_continuous = all(
            r["resumed_from_step"] == steps_phase1 and r["final_step"] == steps_phase2
            for r in records
        )

        return {
            "ok": distinct_uuids and isolated_dirs and step_continuous,
            "workers": workers,
            "distinct_uuids": distinct_uuids,
            "isolated_dirs": isolated_dirs,
            "step_continuous": step_continuous,
            "billed_to_task": "T04",
            "billed_gpu_h": total_billed,
            "records": records,
        }
