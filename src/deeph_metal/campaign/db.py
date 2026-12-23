"""SQLite state store, transactional GPU leases, 3-tier budget ledger, and supervisor lock."""

from __future__ import annotations

import fcntl
import json
import os
import socket
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


VALID_RUN_STATES = (
    "pending",
    "ready",
    "running",
    "succeeded",
    "failed",
    "blocked",
    "pruned",
    "cancelled",
)

VALID_ATTEMPT_STATES = (
    "running",
    "succeeded",
    "failed",
    "orphaned",
    "cancelled",
)

HARD_BLOCK_FAILURE_CATEGORIES = frozenset(
    {
        "nan",
        "label_mismatch",
        "bad_overlap",
        "bad_data_hash",
        "test_locked_violation",
    }
)


class SupervisorLockError(RuntimeError):
    """Raised when another campaign scheduler supervisor already holds the lock."""


class BudgetExceededError(RuntimeError):
    """Raised when a 3-tier budget invariant would be violated."""


class LeaseConflictError(RuntimeError):
    """Raised when attempting to acquire an already-leased GPU/slot."""


class SupervisorLock:
    """Single-supervisor OS advisory lock (fcntl.flock) preventing duplicate schedulers."""

    def __init__(self, lock_path: Path | str) -> None:
        self.lock_path = Path(lock_path)
        self._fd: Optional[int] = None
        self.host = socket.gethostname()
        self.pid = os.getpid()
        self.acquired_at: Optional[float] = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            existing = ""
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                existing = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
            except OSError:
                pass
            os.close(fd)
            raise SupervisorLockError(
                f"Another campaign scheduler holds {self.lock_path}: {existing or 'active lock'}"
            ) from exc

        self._fd = fd
        self.acquired_at = time.time()
        payload = json.dumps(
            {
                "host": self.host,
                "pid": self.pid,
                "acquired_at": self.acquired_at,
            }
        )
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (payload + "\n").encode("utf-8"))
        os.fsync(fd)

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> "SupervisorLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


def assert_test_split_readable(db: "CampaignDB", split_name: str) -> None:
    """Guardrail enforcing `test_locked: true` before any locked test split access."""
    norm = str(split_name).strip().lower()
    if norm in {"test", "locked_test", "holdout_test", "final_test"}:
        if db.is_test_locked():
            raise PermissionError(
                "Locked test split is unreadable while test_locked=True. "
                "Freeze model/seeds/thresholds and complete T16/T17, then run "
                "`tools/campaign.py unlock-test`."
            )


class CampaignDB:
    """Transactional SQLite state store for runs, attempts, GPU leases, and budget ledger."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,  # Explicit transaction control
            check_same_thread=False,
        )
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")

    def _init_schema(self) -> None:
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=30000")

        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS campaign_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                direction TEXT DEFAULT 'core',
                seed INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL CHECK (state IN (
                    'pending', 'ready', 'running', 'succeeded',
                    'failed', 'blocked', 'pruned', 'cancelled'
                )),
                parent_run_id TEXT,
                deps_json TEXT NOT NULL DEFAULT '[]',
                priority INTEGER NOT NULL DEFAULT 50,
                gpus_required INTEGER NOT NULL DEFAULT 1,
                min_vram_gb REAL NOT NULL DEFAULT 0.0,
                preferred_host TEXT,
                pinned_slot TEXT,
                uses_test_split INTEGER NOT NULL DEFAULT 0,
                requires_checkpoint INTEGER NOT NULL DEFAULT 0,
                is_probe INTEGER NOT NULL DEFAULT 0,
                budget_cap_gpu_h REAL NOT NULL DEFAULT 0.0,
                task_budget_cap_gpu_h REAL NOT NULL DEFAULT 0.0,
                reserved_gpu_h REAL NOT NULL DEFAULT 0.0,
                spent_gpu_h REAL NOT NULL DEFAULT 0.0,
                transient_retries INTEGER NOT NULL DEFAULT 0,
                oom_reconfigs INTEGER NOT NULL DEFAULT 0,
                config_json TEXT NOT NULL DEFAULT '{}',
                command_json TEXT NOT NULL DEFAULT '[]',
                precision TEXT NOT NULL DEFAULT 'fp32',
                data_hash TEXT DEFAULT '',
                split_hash TEXT DEFAULT '',
                parent_ckpt TEXT DEFAULT '',
                paused INTEGER NOT NULL DEFAULT 0,
                failure_category TEXT,
                failure_reason TEXT,
                validated INTEGER NOT NULL DEFAULT 0,
                result_path TEXT,
                metrics_json TEXT DEFAULT '{}',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_runs_task_id ON runs(task_id);
            CREATE INDEX IF NOT EXISTS idx_runs_stage ON runs(stage);
            CREATE INDEX IF NOT EXISTS idx_runs_state ON runs(state);

            CREATE TABLE IF NOT EXISTS attempts (
                attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                attempt_num INTEGER NOT NULL,
                backend_name TEXT NOT NULL,
                backend_type TEXT NOT NULL,
                host TEXT NOT NULL,
                lease_key TEXT NOT NULL,
                gpu_uuid TEXT,
                slurm_job_id TEXT,
                pid INTEGER,
                proc_start_time TEXT,
                attempt_dir TEXT NOT NULL,
                state TEXT NOT NULL CHECK (state IN (
                    'running', 'succeeded', 'failed', 'orphaned', 'cancelled'
                )),
                started_wall REAL NOT NULL,
                started_mono REAL NOT NULL,
                ended_wall REAL,
                billed_gpu_h REAL NOT NULL DEFAULT 0.0,
                last_billed_mono REAL NOT NULL,
                last_heartbeat_wall REAL NOT NULL,
                last_step INTEGER NOT NULL DEFAULT 0,
                last_loss REAL,
                exit_code INTEGER,
                failure_category TEXT,
                failure_reason TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_attempts_run_id ON attempts(run_id);
            CREATE INDEX IF NOT EXISTS idx_attempts_state ON attempts(state);

            CREATE TABLE IF NOT EXISTS gpu_leases (
                lease_key TEXT PRIMARY KEY,
                host TEXT NOT NULL,
                gpu_uuid TEXT NOT NULL,
                slurm_job_id TEXT,
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                attempt_id INTEGER NOT NULL REFERENCES attempts(attempt_id),
                acquired_at REAL NOT NULL,
                heartbeat_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS budget_ledger (
                entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                run_id TEXT NOT NULL,
                attempt_id INTEGER,
                task_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                gpus INTEGER NOT NULL,
                delta_seconds REAL NOT NULL,
                delta_gpu_h REAL NOT NULL,
                category TEXT NOT NULL,
                note TEXT DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_ledger_task ON budget_ledger(task_id);
            CREATE INDEX IF NOT EXISTS idx_ledger_stage ON budget_ledger(stage);

            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                level TEXT NOT NULL,
                event_type TEXT NOT NULL,
                run_id TEXT,
                detail_json TEXT NOT NULL DEFAULT '{}'
            );
            """
        )

    # ------------------------------------------------------------------
    # Campaign metadata & control flags
    # ------------------------------------------------------------------
    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self.conn.execute(
            "SELECT value FROM campaign_meta WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        now = time.time()
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO campaign_meta(key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, str(value), now),
            )

    def ensure_meta_default(self, key: str, value: str) -> str:
        existing = self.get_meta(key)
        if existing is None:
            self.set_meta(key, value)
            return value
        return existing

    def is_test_locked(self) -> bool:
        val = self.get_meta("test_locked", "1")
        return str(val).lower() not in {"0", "false", "no"}

    def unlock_test(self, reason: str) -> None:
        now = time.time()
        with self.transaction():
            for k, v in (
                ("test_locked", "0"),
                ("test_unlocked_at", str(now)),
                ("test_unlock_reason", reason),
            ):
                self.conn.execute(
                    """
                    INSERT INTO campaign_meta(key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                    """,
                    (k, v, now),
                )
            self._log_event_in_tx(
                "WARNING", "test_unlocked", None, {"reason": reason, "ts": now}
            )

    def is_drain_requested(self) -> bool:
        return self.get_meta("drain_requested", "0") == "1"

    def set_drain_requested(self, drain: bool) -> None:
        self.set_meta("drain_requested", "1" if drain else "0")
        self.log_event("INFO", "drain_flag_changed", None, {"drain": drain})

    def log_event(
        self,
        level: str,
        event_type: str,
        run_id: Optional[str] = None,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.transaction():
            self._log_event_in_tx(level, event_type, run_id, detail or {})

    def _log_event_in_tx(
        self,
        level: str,
        event_type: str,
        run_id: Optional[str],
        detail: Dict[str, Any],
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO events(ts, level, event_type, run_id, detail_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (time.time(), level, event_type, run_id, json.dumps(detail, sort_keys=True)),
        )

    # ------------------------------------------------------------------
    # Run registration & queries
    # ------------------------------------------------------------------
    def upsert_run(self, run_spec: Dict[str, Any]) -> Tuple[str, bool]:
        """Insert a run if absent; never overwrite verified succeeded runs.

        Returns (run_id, created_new).
        """
        run_id = run_spec["run_id"]
        now = time.time()
        with self.transaction():
            existing = self.conn.execute(
                "SELECT run_id, state, validated FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if existing is not None:
                return run_id, False

            self.conn.execute(
                """
                INSERT INTO runs(
                    run_id, task_id, stage, direction, seed, state, parent_run_id,
                    deps_json, priority, gpus_required, min_vram_gb, preferred_host,
                    pinned_slot, uses_test_split, requires_checkpoint, is_probe,
                    budget_cap_gpu_h, task_budget_cap_gpu_h, reserved_gpu_h, spent_gpu_h,
                    transient_retries, oom_reconfigs, config_json, command_json,
                    precision, data_hash, split_hash, parent_ckpt, paused,
                    failure_category, failure_reason, validated, result_path,
                    metrics_json, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, 0.0, 0.0,
                    0, ?, ?, ?,
                    ?, ?, ?, ?, 0,
                    NULL, NULL, 0, NULL,
                    '{}', ?, ?
                )
                """,
                (
                    run_id,
                    run_spec["task_id"],
                    run_spec["stage"],
                    run_spec.get("direction", "core"),
                    int(run_spec.get("seed", 0)),
                    run_spec.get("state", "pending"),
                    run_spec.get("parent_run_id"),
                    json.dumps(run_spec.get("deps", [])),
                    int(run_spec.get("priority", 50)),
                    int(run_spec.get("gpus_required", 1)),
                    float(run_spec.get("min_vram_gb", 0.0)),
                    run_spec.get("preferred_host"),
                    run_spec.get("pinned_slot"),
                    1 if run_spec.get("uses_test_split", False) else 0,
                    1 if run_spec.get("requires_checkpoint", False) else 0,
                    1 if run_spec.get("is_probe", False) else 0,
                    float(run_spec.get("budget_cap_gpu_h", 0.0)),
                    float(run_spec.get("task_budget_cap_gpu_h", run_spec.get("budget_cap_gpu_h", 0.0))),
                    int(run_spec.get("oom_reconfigs", 0)),
                    json.dumps(run_spec.get("config", {}), sort_keys=True),
                    json.dumps(run_spec.get("command", [])),
                    run_spec.get("precision", "fp32"),
                    run_spec.get("data_hash", ""),
                    run_spec.get("split_hash", ""),
                    run_spec.get("parent_ckpt", ""),
                    now,
                    now,
                ),
            )
            return run_id, True

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def list_runs(self, state: Optional[str] = None) -> List[Dict[str, Any]]:
        if state is not None:
            rows = self.conn.execute(
                "SELECT * FROM runs WHERE state = ? ORDER BY priority ASC, task_id ASC, seed ASC, created_at ASC",
                (state,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM runs ORDER BY priority ASC, task_id ASC, seed ASC, created_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def list_attempts(self, run_id: Optional[str] = None, state: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if state is not None:
            clauses.append("state = ?")
            params.append(state)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM attempts{where} ORDER BY attempt_id ASC", tuple(params)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_attempt(self, attempt_id: int) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM attempts WHERE attempt_id = ?", (attempt_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def list_active_leases(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM gpu_leases ORDER BY acquired_at ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def list_ledger(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM budget_ledger ORDER BY entry_id ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def set_run_state(
        self,
        run_id: str,
        state: str,
        failure_category: Optional[str] = None,
        failure_reason: Optional[str] = None,
    ) -> None:
        if state not in VALID_RUN_STATES:
            raise ValueError(f"Invalid run state: {state}")
        now = time.time()
        with self.transaction():
            self.conn.execute(
                """
                UPDATE runs
                SET state = ?,
                    failure_category = COALESCE(?, failure_category),
                    failure_reason = COALESCE(?, failure_reason),
                    updated_at = ?
                WHERE run_id = ?
                """,
                (state, failure_category, failure_reason, now, run_id),
            )

    def pause_run(self, run_id: str) -> bool:
        with self.transaction():
            cur = self.conn.execute(
                "UPDATE runs SET paused = 1, updated_at = ? WHERE run_id = ?",
                (time.time(), run_id),
            )
            if cur.rowcount:
                self._log_event_in_tx("INFO", "run_paused", run_id, {})
                return True
            return False

    def resume_run(self, run_id: str) -> bool:
        with self.transaction():
            cur = self.conn.execute(
                "UPDATE runs SET paused = 0, updated_at = ? WHERE run_id = ?",
                (time.time(), run_id),
            )
            if cur.rowcount:
                self._log_event_in_tx("INFO", "run_resumed", run_id, {})
                return True
            return False

    def retry_run(self, run_id: str) -> bool:
        """Reset a failed/blocked/cancelled run to ready while keeping full billing & attempt history."""
        with self.transaction():
            row = self.conn.execute(
                "SELECT state FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return False
            if row["state"] not in {"failed", "blocked", "cancelled"}:
                return False
            self.conn.execute(
                """
                UPDATE runs
                SET state = 'ready',
                    paused = 0,
                    reserved_gpu_h = 0.0,
                    failure_category = NULL,
                    failure_reason = NULL,
                    updated_at = ?
                WHERE run_id = ?
                """,
                (time.time(), run_id),
            )
            self._log_event_in_tx("INFO", "run_manual_retry", run_id, {"prev_state": row["state"]})
            return True

    # ------------------------------------------------------------------
    # 3-Tier Budget Accounting (Task / Stage / Total)
    # ------------------------------------------------------------------
    def get_budget_summary(
        self,
        stage_caps: Dict[str, float],
        total_cap: float,
    ) -> Dict[str, Any]:
        """Compute spent and reserved GPU·h across task, stage, and total tiers."""
        task_spent: Dict[str, float] = {}
        stage_spent: Dict[str, float] = {s: 0.0 for s in stage_caps}
        total_spent = 0.0

        for row in self.conn.execute(
            "SELECT task_id, stage, COALESCE(SUM(delta_gpu_h), 0.0) AS s FROM budget_ledger GROUP BY task_id, stage"
        ).fetchall():
            amt = float(row["s"])
            task_spent[row["task_id"]] = task_spent.get(row["task_id"], 0.0) + amt
            stage_spent[row["stage"]] = stage_spent.get(row["stage"], 0.0) + amt
            total_spent += amt

        task_reserved: Dict[str, float] = {}
        stage_reserved: Dict[str, float] = {s: 0.0 for s in stage_caps}
        total_reserved = 0.0

        for row in self.conn.execute(
            "SELECT task_id, stage, COALESCE(SUM(reserved_gpu_h), 0.0) AS r FROM runs WHERE state = 'running' GROUP BY task_id, stage"
        ).fetchall():
            amt = float(row["r"])
            task_reserved[row["task_id"]] = task_reserved.get(row["task_id"], 0.0) + amt
            stage_reserved[row["stage"]] = stage_reserved.get(row["stage"], 0.0) + amt
            total_reserved += amt

        stages_out: Dict[str, Dict[str, float]] = {}
        for st, cap in stage_caps.items():
            sp = stage_spent.get(st, 0.0)
            rs = stage_reserved.get(st, 0.0)
            stages_out[st] = {
                "cap_gpu_h": float(cap),
                "spent_gpu_h": sp,
                "reserved_gpu_h": rs,
                "remaining_gpu_h": max(0.0, float(cap) - sp - rs),
            }

        return {
            "total": {
                "cap_gpu_h": float(total_cap),
                "spent_gpu_h": total_spent,
                "reserved_gpu_h": total_reserved,
                "remaining_gpu_h": max(0.0, float(total_cap) - total_spent - total_reserved),
            },
            "stages": stages_out,
            "tasks": {
                tid: {
                    "spent_gpu_h": task_spent.get(tid, 0.0),
                    "reserved_gpu_h": task_reserved.get(tid, 0.0),
                }
                for tid in set(task_spent) | set(task_reserved)
            },
        }

    def count_active_p3_directions(self, p3_tasks: List[str]) -> set[str]:
        """Return distinct P3 directions that are running or succeeded."""
        if not p3_tasks:
            return set()
        placeholders = ",".join("?" for _ in p3_tasks)
        rows = self.conn.execute(
            f"""
            SELECT DISTINCT direction FROM runs
            WHERE task_id IN ({placeholders})
              AND state IN ('running', 'succeeded')
            """,
            tuple(p3_tasks),
        ).fetchall()
        return {str(r["direction"]) for r in rows if r["direction"]}

    # ------------------------------------------------------------------
    # Transactional exclusive lease acquisition + 3-tier budget reserve
    # ------------------------------------------------------------------
    def try_claim_run_and_lease(
        self,
        *,
        run_id: str,
        lease_key: str,
        host: str,
        gpu_uuid: str,
        backend_name: str,
        backend_type: str,
        attempt_dir: str,
        stage_caps: Dict[str, float],
        total_cap: float,
        probe_tasks: List[str],
        probe_cap_each: float,
        p3_tasks: List[str],
        max_p3_directions: int,
        require_gpu_lease: bool = True,
        slurm_job_id: Optional[str] = None,
    ) -> Tuple[int, int, float]:
        """Atomically verify lease + 3-tier budget + test lock, claim run, and create attempt.

        Returns (attempt_id, attempt_num, reserved_gpu_h).
        """
        now_wall = time.time()
        now_mono = time.monotonic()

        with self.transaction():
            run = self.conn.execute(
                "SELECT * FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if run is None:
                raise KeyError(f"Unknown run_id: {run_id}")
            if run["state"] != "ready":
                raise RuntimeError(f"Run {run_id} is not ready (state={run['state']})")
            if int(run["paused"]) != 0:
                raise RuntimeError(f"Run {run_id} is paused")

            # Enforce test_locked
            if int(run["uses_test_split"]) == 1:
                tl = self.conn.execute(
                    "SELECT value FROM campaign_meta WHERE key = 'test_locked'"
                ).fetchone()
                locked = True if tl is None else (str(tl["value"]).lower() not in {"0", "false", "no"})
                if locked:
                    raise PermissionError(f"Run {run_id} requires locked test split")

            # Enforce exclusive GPU lease
            if require_gpu_lease:
                existing_lease = self.conn.execute(
                    "SELECT run_id FROM gpu_leases WHERE lease_key = ?", (lease_key,)
                ).fetchone()
                if existing_lease is not None:
                    raise LeaseConflictError(
                        f"Lease {lease_key} already held by {existing_lease['run_id']}"
                    )

            task_id = run["task_id"]
            stage = run["stage"]
            direction = run["direction"]
            gpus_req = int(run["gpus_required"])

            # Enforce max_p3_directions
            if task_id in p3_tasks:
                active_dirs = self.count_active_p3_directions(p3_tasks)
                if direction not in active_dirs and len(active_dirs) >= max_p3_directions:
                    raise BudgetExceededError(
                        f"P3 direction cap ({max_p3_directions}) reached: {sorted(active_dirs)}"
                    )

            # Calculate 3-tier budget reservation
            task_spent = float(
                self.conn.execute(
                    "SELECT COALESCE(SUM(delta_gpu_h), 0.0) FROM budget_ledger WHERE task_id = ?",
                    (task_id,),
                ).fetchone()[0]
            )
            task_reserved = float(
                self.conn.execute(
                    "SELECT COALESCE(SUM(reserved_gpu_h), 0.0) FROM runs WHERE task_id = ? AND state = 'running'",
                    (task_id,),
                ).fetchone()[0]
            )
            stage_spent = float(
                self.conn.execute(
                    "SELECT COALESCE(SUM(delta_gpu_h), 0.0) FROM budget_ledger WHERE stage = ?",
                    (stage,),
                ).fetchone()[0]
            )
            stage_reserved = float(
                self.conn.execute(
                    "SELECT COALESCE(SUM(reserved_gpu_h), 0.0) FROM runs WHERE stage = ? AND state = 'running'",
                    (stage,),
                ).fetchone()[0]
            )
            total_spent = float(
                self.conn.execute(
                    "SELECT COALESCE(SUM(delta_gpu_h), 0.0) FROM budget_ledger"
                ).fetchone()[0]
            )
            total_reserved = float(
                self.conn.execute(
                    "SELECT COALESCE(SUM(reserved_gpu_h), 0.0) FROM runs WHERE state = 'running'"
                ).fetchone()[0]
            )

            run_cap = float(run["budget_cap_gpu_h"])
            task_cap = float(run["task_budget_cap_gpu_h"])
            if task_id in probe_tasks:
                task_cap = min(task_cap, float(probe_cap_each))
                run_cap = min(run_cap, float(probe_cap_each))
            run_spent = float(run["spent_gpu_h"])

            if gpus_req <= 0:
                reserve_amt = 0.0
            else:
                remaining_run = max(0.0, run_cap - run_spent)
                remaining_task = max(0.0, task_cap - task_spent - task_reserved)
                stage_cap = float(stage_caps.get(stage, total_cap))
                remaining_stage = max(0.0, stage_cap - stage_spent - stage_reserved)
                remaining_total = max(0.0, float(total_cap) - total_spent - total_reserved)

                # Must reserve remaining cap of this run (per §6.1.2: "每次派发前预留作业剩余上限")
                # If remaining_run <= 0, task budget is exhausted!
                eps = 1e-9
                if run_cap <= 0.0 or remaining_run <= eps:
                    raise BudgetExceededError(
                        f"Task/run {run_id} ({task_id}) budget exhausted "
                        f"(spent={run_spent:.4f}, cap={run_cap:.4f} GPU·h)"
                    )
                reserve_amt = remaining_run

                if task_spent + task_reserved + reserve_amt > task_cap + eps:
                    raise BudgetExceededError(
                        f"Task {task_id} budget cap {task_cap:.4f} would be exceeded "
                        f"(spent={task_spent:.4f}, reserved={task_reserved:.4f}, need={reserve_amt:.4f})"
                    )
                if stage_spent + stage_reserved + reserve_amt > stage_cap + eps:
                    raise BudgetExceededError(
                        f"Stage {stage} budget cap {stage_cap:.4f} would be exceeded "
                        f"(spent={stage_spent:.4f}, reserved={stage_reserved:.4f}, need={reserve_amt:.4f})"
                    )
                if total_spent + total_reserved + reserve_amt > float(total_cap) + eps:
                    raise BudgetExceededError(
                        f"Total campaign budget cap {total_cap:.4f} would be exceeded "
                        f"(spent={total_spent:.4f}, reserved={total_reserved:.4f}, need={reserve_amt:.4f})"
                    )
                # Double-check remaining checks
                if remaining_task + eps < reserve_amt or remaining_stage + eps < reserve_amt or remaining_total + eps < reserve_amt:
                    raise BudgetExceededError("Insufficient 3-tier budget headroom")

            max_att = self.conn.execute(
                "SELECT COALESCE(MAX(attempt_num), 0) FROM attempts WHERE run_id = ?",
                (run_id,),
            ).fetchone()[0]
            attempt_num = int(max_att) + 1
            resolved_attempt_dir = attempt_dir.replace("{attempt_num}", str(attempt_num))

            cur = self.conn.execute(
                """
                INSERT INTO attempts(
                    run_id, attempt_num, backend_name, backend_type, host,
                    lease_key, gpu_uuid, slurm_job_id, pid, proc_start_time,
                    attempt_dir, state, started_wall, started_mono,
                    billed_gpu_h, last_billed_mono, last_heartbeat_wall
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, 'running', ?, ?, 0.0, ?, ?)
                """,
                (
                    run_id,
                    attempt_num,
                    backend_name,
                    backend_type,
                    host,
                    lease_key,
                    gpu_uuid,
                    slurm_job_id,
                    resolved_attempt_dir,
                    now_wall,
                    now_mono,
                    now_mono,
                    now_wall,
                ),
            )
            attempt_id = int(cur.lastrowid)

            if require_gpu_lease:
                self.conn.execute(
                    """
                    INSERT INTO gpu_leases(
                        lease_key, host, gpu_uuid, slurm_job_id,
                        run_id, attempt_id, acquired_at, heartbeat_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lease_key,
                        host,
                        gpu_uuid,
                        slurm_job_id,
                        run_id,
                        attempt_id,
                        now_wall,
                        now_wall,
                    ),
                )

            self.conn.execute(
                """
                UPDATE runs
                SET state = 'running',
                    reserved_gpu_h = ?,
                    updated_at = ?
                WHERE run_id = ?
                """,
                (reserve_amt, now_wall, run_id),
            )
            self._log_event_in_tx(
                "INFO",
                "attempt_claimed",
                run_id,
                {
                    "attempt_id": attempt_id,
                    "attempt_num": attempt_num,
                    "host": host,
                    "gpu_uuid": gpu_uuid,
                    "lease_key": lease_key,
                    "reserved_gpu_h": reserve_amt,
                },
            )
            return attempt_id, attempt_num, reserve_amt

    def attach_attempt_process(
        self,
        attempt_id: int,
        *,
        pid: Optional[int] = None,
        proc_start_time: Optional[str] = None,
        slurm_job_id: Optional[str] = None,
        gpu_uuid: Optional[str] = None,
    ) -> None:
        now = time.time()
        with self.transaction():
            self.conn.execute(
                """
                UPDATE attempts
                SET pid = COALESCE(?, pid),
                    proc_start_time = COALESCE(?, proc_start_time),
                    slurm_job_id = COALESCE(?, slurm_job_id),
                    gpu_uuid = COALESCE(?, gpu_uuid)
                WHERE attempt_id = ?
                """,
                (pid, proc_start_time, slurm_job_id, gpu_uuid, attempt_id),
            )
            if slurm_job_id is not None or gpu_uuid is not None:
                self.conn.execute(
                    """
                    UPDATE gpu_leases
                    SET slurm_job_id = COALESCE(?, slurm_job_id),
                        gpu_uuid = COALESCE(?, gpu_uuid),
                        heartbeat_at = ?
                    WHERE attempt_id = ?
                    """,
                    (slurm_job_id, gpu_uuid, now, attempt_id),
                )

    def update_attempt_heartbeat(
        self,
        attempt_id: int,
        *,
        heartbeat_wall: float,
        step: Optional[int] = None,
        loss: Optional[float] = None,
        gpu_uuid: Optional[str] = None,
    ) -> None:
        with self.transaction():
            self.conn.execute(
                """
                UPDATE attempts
                SET last_heartbeat_wall = ?,
                    last_step = COALESCE(?, last_step),
                    last_loss = COALESCE(?, last_loss),
                    gpu_uuid = COALESCE(?, gpu_uuid)
                WHERE attempt_id = ?
                """,
                (heartbeat_wall, step, loss, gpu_uuid, attempt_id),
            )
            self.conn.execute(
                """
                UPDATE gpu_leases
                SET heartbeat_at = ?,
                    gpu_uuid = COALESCE(?, gpu_uuid)
                WHERE attempt_id = ?
                """,
                (heartbeat_wall, gpu_uuid, attempt_id),
            )

    def advance_pending_clock(
        self,
        attempt_id: int,
        *,
        now_mono: Optional[float] = None,
    ) -> None:
        """Advance last_billed_mono during Slurm PENDING/CONFIGURING wait so queue wait is NOT billed."""
        mono = time.monotonic() if now_mono is None else now_mono
        now_wall = time.time()
        with self.transaction():
            self.conn.execute(
                """
                UPDATE attempts
                SET last_billed_mono = ?,
                    last_heartbeat_wall = ?
                WHERE attempt_id = ?
                """,
                (mono, now_wall, attempt_id),
            )
            self.conn.execute(
                "UPDATE gpu_leases SET heartbeat_at = ? WHERE attempt_id = ?",
                (now_wall, attempt_id),
            )

    def bill_attempt_monotonic(
        self,
        attempt_id: int,
        *,
        now_mono: Optional[float] = None,
        delta_seconds_override: Optional[float] = None,
        category: str = "compute",
        note: str = "",
        billing_task_id: Optional[str] = None,
        billing_stage: Optional[str] = None,
    ) -> float:
        """Record monotonic GPU·h billing delta into budget_ledger and adjust reservation."""
        mono = time.monotonic() if now_mono is None else now_mono
        now_wall = time.time()

        with self.transaction():
            att = self.conn.execute(
                "SELECT * FROM attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if att is None:
                return 0.0
            run = self.conn.execute(
                "SELECT * FROM runs WHERE run_id = ?", (att["run_id"],)
            ).fetchone()
            if run is None:
                return 0.0

            if delta_seconds_override is not None:
                delta_s = max(0.0, float(delta_seconds_override))
            else:
                # If process restarted across a scheduler restart, monotonic clock epoch changed:
                # fall back to wall delta only when mono < last_billed_mono.
                last_mono = float(att["last_billed_mono"])
                if mono >= last_mono:
                    delta_s = mono - last_mono
                else:
                    delta_s = max(0.0, now_wall - float(att["last_heartbeat_wall"]))

            gpus = int(run["gpus_required"])
            delta_gpu_h = (gpus * delta_s) / 3600.0
            if delta_s <= 0.0 and delta_gpu_h <= 0.0:
                return 0.0

            t_id = billing_task_id or run["task_id"]
            st = billing_stage or run["stage"]

            self.conn.execute(
                """
                INSERT INTO budget_ledger(
                    ts, run_id, attempt_id, task_id, stage,
                    gpus, delta_seconds, delta_gpu_h, category, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_wall,
                    run["run_id"],
                    attempt_id,
                    t_id,
                    st,
                    gpus,
                    delta_s,
                    delta_gpu_h,
                    category,
                    note,
                ),
            )
            self.conn.execute(
                """
                UPDATE attempts
                SET billed_gpu_h = billed_gpu_h + ?,
                    last_billed_mono = ?
                WHERE attempt_id = ?
                """,
                (delta_gpu_h, mono, attempt_id),
            )
            new_reserved = max(0.0, float(run["reserved_gpu_h"]) - delta_gpu_h)
            self.conn.execute(
                """
                UPDATE runs
                SET spent_gpu_h = spent_gpu_h + ?,
                    reserved_gpu_h = ?,
                    updated_at = ?
                WHERE run_id = ?
                """,
                (delta_gpu_h, new_reserved, now_wall, run["run_id"]),
            )
            return delta_gpu_h

    def record_direct_billing(
        self,
        *,
        run_id: str,
        task_id: str,
        stage: str,
        gpus: int,
        delta_seconds: float,
        category: str = "smoke",
        note: str = "",
    ) -> float:
        """Direct ledger entry (e.g., for smoke runs billed to T04)."""
        delta_s = max(0.0, float(delta_seconds))
        delta_gpu_h = (int(gpus) * delta_s) / 3600.0
        now_wall = time.time()
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO budget_ledger(
                    ts, run_id, attempt_id, task_id, stage,
                    gpus, delta_seconds, delta_gpu_h, category, note
                ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now_wall, run_id, task_id, stage, int(gpus), delta_s, delta_gpu_h, category, note),
            )
        return delta_gpu_h

    def finalize_attempt(
        self,
        attempt_id: int,
        *,
        attempt_state: str,
        run_state: str,
        exit_code: Optional[int],
        failure_category: Optional[str] = None,
        failure_reason: Optional[str] = None,
        validated: bool = False,
        result_path: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        increment_transient_retry: bool = False,
        increment_oom_reconfig: bool = False,
        final_delta_seconds: Optional[float] = None,
        billing_category: str = "compute",
    ) -> None:
        """Atomically bill final delta, release lease, and update attempt + run state."""
        if attempt_state not in VALID_ATTEMPT_STATES:
            raise ValueError(f"Invalid attempt state: {attempt_state}")
        if run_state not in VALID_RUN_STATES:
            raise ValueError(f"Invalid run state: {run_state}")

        self.bill_attempt_monotonic(
            attempt_id,
            delta_seconds_override=final_delta_seconds,
            category=billing_category,
            note=f"finalize:{attempt_state}",
        )
        now_wall = time.time()
        with self.transaction():
            att = self.conn.execute(
                "SELECT run_id, lease_key FROM attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            if att is None:
                return
            run_id = att["run_id"]

            self.conn.execute(
                """
                UPDATE attempts
                SET state = ?,
                    ended_wall = ?,
                    exit_code = ?,
                    failure_category = ?,
                    failure_reason = ?
                WHERE attempt_id = ?
                """,
                (attempt_state, now_wall, exit_code, failure_category, failure_reason, attempt_id),
            )
            self.conn.execute(
                "DELETE FROM gpu_leases WHERE attempt_id = ?", (attempt_id,)
            )
            self.conn.execute(
                """
                UPDATE runs
                SET state = ?,
                    reserved_gpu_h = 0.0,
                    transient_retries = transient_retries + ?,
                    oom_reconfigs = oom_reconfigs + ?,
                    failure_category = ?,
                    failure_reason = ?,
                    validated = ?,
                    result_path = COALESCE(?, result_path),
                    metrics_json = COALESCE(?, metrics_json),
                    updated_at = ?
                WHERE run_id = ?
                """,
                (
                    run_state,
                    1 if increment_transient_retry else 0,
                    1 if increment_oom_reconfig else 0,
                    failure_category,
                    failure_reason,
                    1 if validated else 0,
                    result_path,
                    json.dumps(metrics, sort_keys=True) if metrics is not None else None,
                    now_wall,
                    run_id,
                ),
            )
            self._log_event_in_tx(
                "INFO" if run_state == "succeeded" else "WARNING",
                f"attempt_finalized_{run_state}",
                run_id,
                {
                    "attempt_id": attempt_id,
                    "exit_code": exit_code,
                    "failure_category": failure_category,
                    "failure_reason": failure_reason,
                    "validated": validated,
                },
            )
