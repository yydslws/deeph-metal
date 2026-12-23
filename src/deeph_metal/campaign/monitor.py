"""Heartbeat I/O, atomic checkpointing, failure classification, and post-exit validation."""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .backends import FAULTED_GPU_PRECHECK_EXIT_CODE


@dataclass
class FailureClassification:
    """Categorized failure determining retry, OOM reconfig, or hard-block behavior."""

    category: str  # transient | oom | nan | label_mismatch | bad_overlap | bad_data_hash | validation_error | timeout | unknown
    reason: str
    retryable_transient: bool = False
    reconfigurable_oom: bool = False
    hard_block_dependents: bool = False


@dataclass
class ValidationResult:
    """Post-exit validation outcome (required even when exit_code == 0)."""

    ok: bool
    failure_category: Optional[str] = None
    failure_reason: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    result_path: Optional[str] = None


def write_json_atomic(path: Path | str, payload: Dict[str, Any]) -> Path:
    """Atomically write JSON via temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    return target


def write_heartbeat_atomic(attempt_dir: Path | str, payload: Dict[str, Any]) -> Path:
    """Write `<attempt_dir>/heartbeat.json` atomically with standard §6.1.2 fields."""
    record = {
        "timestamp": time.time(),
        "monotonic_time": time.monotonic(),
        "vram_used_mb": payload.get("vram_used_mb", 0.0),
        "vram_total_mb": payload.get("vram_total_mb", 0.0),
        "gpu_util_pct": payload.get("gpu_util_pct", 0.0),
        "ram_used_pct": payload.get("ram_used_pct", 0.0),
        "free_disk_gb": payload.get("free_disk_gb", 0.0),
        "step": int(payload.get("step", 0)),
        "loss": payload.get("loss"),
        "phase": payload.get("phase", "train"),
        "gpu_uuid": payload.get("gpu_uuid"),
    }
    record.update(payload)
    return write_json_atomic(Path(attempt_dir) / "heartbeat.json", record)


def read_heartbeat(attempt_dir: Path | str) -> Optional[Dict[str, Any]]:
    p = Path(attempt_dir) / "heartbeat.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def save_checkpoint_atomic(
    attempt_dir: Path | str,
    state: Dict[str, Any],
    *,
    is_best: bool = False,
) -> Path:
    """Atomically save resumable checkpoint (`last.ckpt` and optionally `best.ckpt`).

    Stores model, optimizer, lr, rng, amp/precision, sampler position, and global_step.
    """
    ckpt_payload = {
        "format": "deeph_metal_ckpt_v1",
        "saved_at": time.time(),
        "global_step": int(state.get("global_step", 0)),
        "model_state": state.get("model_state", {}),
        "optimizer_state": state.get("optimizer_state", {}),
        "lr_state": state.get("lr_state", {}),
        "rng_state": state.get("rng_state", {}),
        "amp_state": state.get("amp_state", {}),
        "sampler_position": state.get("sampler_position", 0),
        "val_metric": state.get("val_metric"),
    }
    last_path = write_json_atomic(Path(attempt_dir) / "last.ckpt", ckpt_payload)
    if is_best:
        write_json_atomic(Path(attempt_dir) / "best.ckpt", ckpt_payload)
    return last_path


def verify_checkpoint_readable(ckpt_path: Path | str) -> bool:
    """Verify checkpoint exists, is non-empty, and is readable (JSON/NPZ/HDF5/PyTorch/Orbax)."""
    p = Path(ckpt_path)
    if not p.exists():
        return False
    if p.is_dir():
        return any(p.iterdir())
    try:
        if p.stat().st_size <= 0:
            return False
        raw = p.read_bytes()
    except OSError:
        return False

    # JSON checkpoint (our atomic ckpt or Orbax metadata)
    if raw.lstrip().startswith(b"{"):
        try:
            obj = json.loads(raw.decode("utf-8"))
            return isinstance(obj, dict) and len(obj) > 0
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False

    # ZIP / PyTorch / NPZ magic header
    if raw[:4] in (b"PK\x03\x04", b"\x93NUM"):
        return True
    # HDF5 magic header
    if raw[:8] == b"\x89HDF\r\n\x1a\n":
        return True
    # Pickle / safetensors / non-empty binary
    return len(raw) >= 8


def _is_finite_value(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    if isinstance(val, dict):
        return all(_is_finite_value(v) for v in val.values())
    if isinstance(val, list):
        return all(_is_finite_value(v) for v in val)
    return True


def _read_tail(path: Path, max_bytes: int = 32768) -> str:
    if not path.exists():
        return ""
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


NAN_EXIT_CODE = 42
OOM_EXIT_CODE = 43


def validate_attempt_output(
    attempt_dir: Path | str,
    *,
    exit_code: Optional[int],
    expected_split_hash: str = "",
    expected_data_hash: str = "",
    requires_checkpoint: bool = False,
    result_text_override: Optional[str] = None,
    remote_ckpt_readable: Optional[bool] = None,
) -> ValidationResult:
    """Strict §6.1.2 post-exit validation.

    Requires:
    1. exit_code == 0
    2. result.json exists and is valid JSON
    3. All numeric metrics are finite (no NaN/Inf)
    4. Sample count complete (completed_samples >= expected_samples when specified)
    5. split_hash (and data_hash if set) matches expected hash
    6. Checkpoint readable if requires_checkpoint=True or checkpoint_path reported
    """
    adir = Path(attempt_dir)
    if exit_code != 0:
        return ValidationResult(
            ok=False,
            failure_category="nonzero_exit",
            failure_reason=f"Process exited with code {exit_code}",
        )

    result_path = adir / "result.json"
    if result_text_override is not None:
        raw_result = result_text_override
    else:
        if not result_path.exists():
            return ValidationResult(
                ok=False,
                failure_category="validation_error",
                failure_reason="Missing result.json despite exit_code=0",
            )
        try:
            raw_result = result_path.read_text(encoding="utf-8")
        except OSError as exc:
            return ValidationResult(
                ok=False,
                failure_category="validation_error",
                failure_reason=f"Unreadable result.json: {exc}",
            )

    try:
        data = json.loads(raw_result)
    except json.JSONDecodeError as exc:
        return ValidationResult(
            ok=False,
            failure_category="validation_error",
            failure_reason=f"Corrupt result.json: {exc}",
        )

    if not isinstance(data, dict):
        return ValidationResult(
            ok=False,
            failure_category="validation_error",
            failure_reason="result.json must be a JSON object",
        )

    # Check explicit physics/data error flags reported by worker
    if data.get("status") == "failed" or data.get("failure_category"):
        cat = str(data.get("failure_category", "validation_error"))
        reason = str(data.get("failure_reason", "Worker reported failure in result.json"))
        return ValidationResult(ok=False, failure_category=cat, failure_reason=reason)

    # Check finite metrics
    metrics = data.get("metrics", {})
    if not isinstance(metrics, dict):
        return ValidationResult(
            ok=False,
            failure_category="validation_error",
            failure_reason="result.json['metrics'] must be a dict",
        )
    if not _is_finite_value(metrics):
        return ValidationResult(
            ok=False,
            failure_category="nan",
            failure_reason="Non-finite (NaN/Inf) value found in result.json metrics",
        )
    # Also detect stringified 'nan'/'inf'
    for k, v in metrics.items():
        if isinstance(v, str) and v.strip().lower() in {"nan", "inf", "-inf", "+inf"}:
            return ValidationResult(
                ok=False,
                failure_category="nan",
                failure_reason=f"Non-finite string metric {k}={v}",
            )

    # Check data_hash & split_hash match
    reported_data_hash = str(data.get("data_hash", "") or "")
    reported_split_hash = str(data.get("split_hash", "") or "")
    if expected_data_hash and reported_data_hash != expected_data_hash:
        return ValidationResult(
            ok=False,
            failure_category="bad_data_hash",
            failure_reason=(
                f"data_hash mismatch: expected={expected_data_hash}, got={reported_data_hash}"
            ),
        )
    if expected_split_hash and reported_split_hash != expected_split_hash:
        return ValidationResult(
            ok=False,
            failure_category="bad_data_hash",
            failure_reason=(
                f"split_hash mismatch: expected={expected_split_hash}, got={reported_split_hash}"
            ),
        )

    # Check sample completeness
    expected_samples = data.get("expected_samples")
    completed_samples = data.get("completed_samples")
    if expected_samples is not None:
        exp_n = int(expected_samples)
        comp_n = int(completed_samples) if completed_samples is not None else 0
        if exp_n > 0 and comp_n < exp_n:
            return ValidationResult(
                ok=False,
                failure_category="validation_error",
                failure_reason=f"Incomplete samples: completed={comp_n} < expected={exp_n}",
            )

    # Check checkpoint readability
    ckpt_ref = data.get("checkpoint_path")
    if requires_checkpoint or ckpt_ref:
        if remote_ckpt_readable is not None:
            ckpt_ok = bool(remote_ckpt_readable)
        else:
            candidates: List[Path] = []
            if ckpt_ref:
                cp = Path(ckpt_ref)
                candidates.append(cp if cp.is_absolute() else adir / cp)
            candidates.extend([adir / "best.ckpt", adir / "last.ckpt"])
            ckpt_ok = any(verify_checkpoint_readable(c) for c in candidates)
        if not ckpt_ok:
            return ValidationResult(
                ok=False,
                failure_category="validation_error",
                failure_reason=f"Checkpoint missing or unreadable in {adir}",
            )

    return ValidationResult(
        ok=True,
        metrics=metrics,
        result_path=str(result_path),
    )


_OOM_PATTERNS = re.compile(
    r"(CUDA out of memory|OutOfMemoryError|RESOURCE_EXHAUSTED|SLURM_OOM|oom-kill|Cannot allocate memory)",
    re.IGNORECASE,
)
_NAN_PATTERNS = re.compile(
    r"(NaN detected|loss is NaN|non-finite|grad norm.*nan|ValueError.*NaN)",
    re.IGNORECASE,
)
_LABEL_MISMATCH_PATTERNS = re.compile(
    r"(label_mismatch|orbital_order_mismatch|basis_mismatch|electron_count_mismatch)",
    re.IGNORECASE,
)
_BAD_OVERLAP_PATTERNS = re.compile(
    r"(bad_overlap|not positive definite|LinAlgError.*Cholesky|overlap.*ill-conditioned.*fatal)",
    re.IGNORECASE,
)
_BAD_HASH_PATTERNS = re.compile(
    r"(bad_data_hash|data_hash mismatch|split_hash mismatch|corrupt dataset hash)",
    re.IGNORECASE,
)
_TRANSIENT_PATTERNS = re.compile(
    r"(Connection reset|Input/output error|Stale file handle|Temporary failure|Unable to determine the device handle|faulted_gpu|TimeoutError|SIGKILL)",
    re.IGNORECASE,
)


def classify_failure(
    attempt_dir: Path | str,
    *,
    exit_code: Optional[int],
    status_reason: Optional[str] = None,
    validation: Optional[ValidationResult] = None,
    precheck_text: Optional[str] = None,
    stderr_text: Optional[str] = None,
    stdout_text: Optional[str] = None,
) -> FailureClassification:
    """Classify an attempt failure to govern retry, OOM reconfig, or hard-block."""
    adir = Path(attempt_dir)

    # 1. Faulted GPU precheck marker (e.g., papp-gpu-bz qdd10nb24a01g1 GPU1)
    precheck_file = adir / "precheck_failed.json"
    raw_precheck = precheck_text
    if raw_precheck is None and precheck_file.exists():
        try:
            raw_precheck = precheck_file.read_text(encoding="utf-8")
        except OSError:
            raw_precheck = None

    if exit_code == FAULTED_GPU_PRECHECK_EXIT_CODE or raw_precheck:
        reason = "GPU health precheck failed (faulted GPU avoided)"
        if raw_precheck:
            try:
                info = json.loads(raw_precheck)
                reason = f"GPU precheck failed ({info.get('reason', 'unknown')}) on {info.get('node', '?')}"
            except json.JSONDecodeError:
                pass
        return FailureClassification(
            category="transient",
            reason=reason,
            retryable_transient=True,
        )

    # 1b. Explicit worker exit codes aligned with models/train.py (#20): 42=NaN, 43=OOM
    if exit_code == NAN_EXIT_CODE:
        return FailureClassification(
            category="nan",
            reason="Worker exited with code 42 (NaN/Inf detected)",
            hard_block_dependents=True,
        )
    if exit_code == OOM_EXIT_CODE:
        return FailureClassification(
            category="oom",
            reason="Worker exited with code 43 (GPU/host OOM detected)",
            reconfigurable_oom=True,
        )

    # 2. Post-exit validation failures (when rc==0 but data/metrics/ckpt failed)
    if validation is not None and not validation.ok and exit_code == 0:
        cat = validation.failure_category or "validation_error"
        hard = cat in {"nan", "label_mismatch", "bad_overlap", "bad_data_hash", "test_locked_violation"}
        return FailureClassification(
            category=cat,
            reason=validation.failure_reason or "Post-exit validation failed",
            retryable_transient=False,
            reconfigurable_oom=False,
            hard_block_dependents=hard,
        )

    # 3. Inspect logs + status reason
    combined = "\n".join(
        [
            status_reason or "",
            stderr_text if stderr_text is not None else _read_tail(adir / "stderr.log"),
            stdout_text if stdout_text is not None else _read_tail(adir / "stdout.log"),
        ]
    )

    # Hard-block physics/data integrity errors FIRST (never retry!)
    if _BAD_HASH_PATTERNS.search(combined):
        return FailureClassification(
            category="bad_data_hash",
            reason="Data or split hash mismatch detected",
            hard_block_dependents=True,
        )
    if _LABEL_MISMATCH_PATTERNS.search(combined):
        return FailureClassification(
            category="label_mismatch",
            reason="Label or orbital ordering mismatch detected",
            hard_block_dependents=True,
        )
    if _BAD_OVERLAP_PATTERNS.search(combined):
        return FailureClassification(
            category="bad_overlap",
            reason="Overlap matrix S non-PD or fatal numerical error detected",
            hard_block_dependents=True,
        )
    if _NAN_PATTERNS.search(combined):
        return FailureClassification(
            category="nan",
            reason="NaN / non-finite loss or metric detected",
            hard_block_dependents=True,
        )

    # OOM (reconfigurable up to max_oom_reconfigs=1)
    if _OOM_PATTERNS.search(combined) or status_reason == "SLURM_OOM":
        return FailureClassification(
            category="oom",
            reason="GPU/host out-of-memory detected",
            reconfigurable_oom=True,
        )

    # Killed / transient I/O / SIGKILL (-9 or 137 without OOM) / SIGTERM (-15 or 143)
    if exit_code in (-9, -15, 137, 143) or _TRANSIENT_PATTERNS.search(combined):
        return FailureClassification(
            category="transient",
            reason=f"Transient failure / process interruption (exit_code={exit_code})",
            retryable_transient=True,
        )

    if exit_code == 124:
        return FailureClassification(
            category="timeout",
            reason="Process hit independent runtime timeout (exit_code=124)",
            retryable_transient=False,
        )

    return FailureClassification(
        category="unknown",
        reason=f"Unhandled failure (exit_code={exit_code})",
        retryable_transient=False,
    )


def detect_stall(
    attempt: Dict[str, Any],
    heartbeat: Optional[Dict[str, Any]],
    *,
    now_wall: float,
    stall_timeout_minutes: float = 45.0,
    compile_grace_minutes: float = 20.0,
) -> Optional[str]:
    """Detect stalled run taking compile grace period into account."""
    started_wall = float(attempt["started_wall"])
    elapsed_min = (now_wall - started_wall) / 60.0
    phase = (heartbeat or {}).get("phase", "compile" if int(attempt.get("last_step", 0)) == 0 else "train")
    if phase == "compile" and elapsed_min < compile_grace_minutes:
        return None
    last_hb = float(attempt["last_heartbeat_wall"])
    stale_min = (now_wall - last_hb) / 60.0
    if stale_min > stall_timeout_minutes:
        return f"No heartbeat progress for {stale_min:.1f} min (phase={phase})"
    return None
