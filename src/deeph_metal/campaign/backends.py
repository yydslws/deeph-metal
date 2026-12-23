"""Multi-backend GPU pooling: MockBackend, LocalNvidiaBackend, SlurmBackend, BackendPool."""

from __future__ import annotations

import abc
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set


FAULTED_GPU_PRECHECK_EXIT_CODE = 86


@dataclass
class GpuSlot:
    """Represents one schedulable GPU (or Slurm single-GPU slot) on a host."""

    host: str
    backend_name: str
    backend_type: str
    gpu_index: int
    gpu_uuid: str
    model_name: str
    vram_total_mb: int
    vram_free_mb: int
    utilization_pct: float = 0.0
    is_idle: bool = True
    is_healthy: bool = True
    health_note: str = ""
    pci_bus_id: str = ""
    slot_id: Optional[str] = None

    @property
    def lease_key(self) -> str:
        ident = self.slot_id or self.gpu_uuid
        return f"{self.host}::{ident}"

    @property
    def vram_total_gb(self) -> float:
        return self.vram_total_mb / 1024.0


@dataclass
class LaunchSpec:
    """Resolved launch parameters for a single attempt."""

    run_id: str
    attempt_num: int
    task_id: str
    attempt_dir: Path
    command: List[str]
    env: Dict[str, str]
    workdir: str
    gpus: int = 1
    cpus: int = 4
    mem_gb: int = 32
    timeout_seconds: int = 3600
    slot: Optional[GpuSlot] = None
    job_name: str = ""
    extra_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JobHandle:
    """Running job identity across local subprocess or Slurm."""

    backend_name: str
    backend_type: str
    host: str
    lease_key: str
    attempt_dir: str
    pid: Optional[int] = None
    proc_start_time: Optional[str] = None
    slurm_job_id: Optional[str] = None
    gpu_uuid: Optional[str] = None


@dataclass
class JobStatus:
    """Polled job execution status."""

    alive: bool
    finished: bool
    exit_code: Optional[int] = None
    state_str: str = "UNKNOWN"
    gpu_uuid: Optional[str] = None
    node_name: Optional[str] = None
    reason: Optional[str] = None


@dataclass
class HostHealth:
    """Host-level disk, RAM, driver, and throttling health snapshot."""

    host: str
    backend_name: str
    ok: bool
    free_disk_gb: float = 0.0
    ram_used_pct: float = 0.0
    driver_ok: bool = True
    throttled: bool = False
    reasons: List[str] = field(default_factory=list)


def get_local_process_start_time(pid: int) -> Optional[str]:
    """Return OS process start timestamp string to prevent PID-reuse false positives."""
    try:
        res = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            val = res.stdout.strip()
            return val if val else None
    except OSError:
        pass
    return None


def is_local_process_alive(pid: Optional[int], expected_start_time: Optional[str] = None) -> bool:
    """Check whether a local PID is alive AND matches expected OS start_time (if provided)."""
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists, owned by another user -> fail-closed unless start_time matches
        pass
    # Also check it's not a zombie ('Z')
    try:
        res = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat=,lstart="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return False
        line = res.stdout.strip()
        if not line:
            return False
        parts = line.split(None, 1)
        stat = parts[0]
        actual_start = parts[1].strip() if len(parts) > 1 else ""
        if "Z" in stat:
            return False
        if expected_start_time and actual_start and actual_start != expected_start_time:
            return False
        return True
    except OSError:
        return False


def filter_env_whitelist(
    base_env: Dict[str, str],
    whitelist: Sequence[str],
    overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build strictly whitelisted environment dictionary (never leaks tokens/secrets)."""
    allowed = set(whitelist)
    out = {k: v for k, v in base_env.items() if k in allowed}
    if overrides:
        for k, v in overrides.items():
            out[str(k)] = str(v)
    return out


class ComputeBackend(abc.ABC):
    """Abstract compute backend interface for local, mock, and Slurm pools."""

    def __init__(self, name: str, backend_type: str, host: str, config: Optional[Dict[str, Any]] = None) -> None:
        self.name = name
        self.backend_type = backend_type
        self.host = host
        self.config = config or {}

    @abc.abstractmethod
    def discover_slots(self, leased_keys: Optional[Set[str]] = None) -> List[GpuSlot]:
        """Discover all healthy, authorized, idle GPU slots on this backend."""

    @abc.abstractmethod
    def launch(self, spec: LaunchSpec) -> JobHandle:
        """Launch a job using argv list (never shell injection)."""

    @abc.abstractmethod
    def poll(self, handle: JobHandle) -> JobStatus:
        """Poll liveness and exit status of a running or orphaned job."""

    @abc.abstractmethod
    def cancel(self, handle: JobHandle, owned_job_ids: Optional[Set[str]] = None) -> bool:
        """Terminate a job owned by this scheduler. Never touches foreign jobs."""

    @abc.abstractmethod
    def check_health(
        self,
        min_free_disk_gb: float = 20.0,
        max_ram_percent: float = 92.0,
    ) -> HostHealth:
        """Check host disk, RAM, driver, and thermal/throttling health."""

    def resolve_attempt_dir(self, local_runs_dir: Path, run_id: str, attempt_num: int) -> Path:
        """Resolve attempt directory path in the backend's filesystem."""
        return local_runs_dir / run_id / f"attempt_{attempt_num}"

    def read_attempt_file(self, attempt_dir: Path | str, filename: str) -> Optional[str]:
        """Read a small text/JSON artifact from attempt_dir (local or remote SSH)."""
        p = Path(attempt_dir) / filename
        if not p.exists():
            return None
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def write_attempt_file(self, attempt_dir: Path | str, filename: str, content: str) -> None:
        """Write a small text/JSON artifact into attempt_dir (local or remote SSH)."""
        p = Path(attempt_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


# ----------------------------------------------------------------------
# 1. MockBackend (deterministic offline tests & fault injection)
# ----------------------------------------------------------------------
class MockBackend(ComputeBackend):
    """Virtual GPU slot backend supporting arbitrary N slots (e.g., 5, 8, 16) for pytest."""

    def __init__(
        self,
        name: str = "mock",
        host: str = "mock-host",
        num_slots: int = 5,
        vram_mb: int = 32607,
        model_name: str = "Mock RTX 5090",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(name=name, backend_type="mock", host=host, config=config)
        self.num_slots = int(num_slots)
        self.vram_mb = int(vram_mb)
        self.model_name = model_name
        self._procs: Dict[int, subprocess.Popen[bytes]] = {}
        self._health_override: Optional[HostHealth] = None

    def set_health_override(self, health: Optional[HostHealth]) -> None:
        self._health_override = health

    def discover_slots(self, leased_keys: Optional[Set[str]] = None) -> List[GpuSlot]:
        leased = leased_keys or set()
        slots: List[GpuSlot] = []
        for idx in range(self.num_slots):
            uuid = f"GPU-MOCK-{self.host}-{idx:02d}"
            slot = GpuSlot(
                host=self.host,
                backend_name=self.name,
                backend_type="mock",
                gpu_index=idx,
                gpu_uuid=uuid,
                model_name=self.model_name,
                vram_total_mb=self.vram_mb,
                vram_free_mb=self.vram_mb,
                utilization_pct=0.0,
                is_idle=True,
                is_healthy=True,
                pci_bus_id=f"0000:{idx + 1:02d}:00.0",
            )
            if slot.lease_key not in leased:
                slots.append(slot)
        return slots

    def launch(self, spec: LaunchSpec) -> JobHandle:
        if not isinstance(spec.command, list) or not spec.command:
            raise ValueError("LaunchSpec.command must be a non-empty argv list")
        spec.attempt_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = spec.attempt_dir / "stdout.log"
        stderr_path = spec.attempt_dir / "stderr.log"

        gpu_uuid = spec.slot.gpu_uuid if spec.slot is not None else "CPU"
        lease_key = spec.slot.lease_key if spec.slot is not None else f"{self.host}::cpu::{spec.run_id}"

        env = dict(spec.env)
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid if spec.gpus > 0 else ""
        env["DEEPH_MOCK_GPU_UUID"] = gpu_uuid
        env["DEEPH_ATTEMPT_DIR"] = str(spec.attempt_dir)
        env["DEEPH_RUN_ID"] = spec.run_id
        env["DEEPH_ATTEMPT_NUM"] = str(spec.attempt_num)
        env["DEEPH_TASK_ID"] = spec.task_id
        env["DEEPH_TIMEOUT_SECONDS"] = str(spec.timeout_seconds)

        with open(stdout_path, "wb") as out_f, open(stderr_path, "wb") as err_f:
            proc = subprocess.Popen(
                spec.command,
                cwd=spec.workdir,
                env=env,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )

        self._procs[proc.pid] = proc
        start_time = get_local_process_start_time(proc.pid)
        return JobHandle(
            backend_name=self.name,
            backend_type="mock",
            host=self.host,
            lease_key=lease_key,
            attempt_dir=str(spec.attempt_dir),
            pid=proc.pid,
            proc_start_time=start_time,
            gpu_uuid=gpu_uuid,
        )

    def poll(self, handle: JobHandle) -> JobStatus:
        pid = handle.pid
        if pid is None:
            return JobStatus(alive=False, finished=True, exit_code=-1, state_str="MISSING_PID")

        proc = self._procs.get(pid)
        if proc is not None:
            rc = proc.poll()
            if rc is None:
                return JobStatus(
                    alive=True,
                    finished=False,
                    state_str="RUNNING",
                    gpu_uuid=handle.gpu_uuid,
                )
            self._procs.pop(pid, None)
            return JobStatus(
                alive=False,
                finished=True,
                exit_code=rc,
                state_str="COMPLETED" if rc == 0 else "FAILED",
                gpu_uuid=handle.gpu_uuid,
            )

        # Adopted orphan from previous scheduler run: check live process with start_time
        if is_local_process_alive(pid, handle.proc_start_time):
            return JobStatus(
                alive=True,
                finished=False,
                state_str="RUNNING_ORPHAN_ADOPTED",
                gpu_uuid=handle.gpu_uuid,
            )

        # Orphan process already exited; infer exit code from result/exit marker if written
        exit_marker = Path(handle.attempt_dir) / "exit_code.txt"
        rc = None
        if exit_marker.exists():
            try:
                rc = int(exit_marker.read_text(encoding="utf-8").strip())
            except ValueError:
                rc = None
        if rc is None:
            result_json = Path(handle.attempt_dir) / "result.json"
            if result_json.exists():
                rc = 0
            else:
                rc = -9
        return JobStatus(
            alive=False,
            finished=True,
            exit_code=rc,
            state_str="EXITED_ORPHAN",
            gpu_uuid=handle.gpu_uuid,
        )

    def cancel(self, handle: JobHandle, owned_job_ids: Optional[Set[str]] = None) -> bool:
        pid = handle.pid
        if pid is None:
            return False
        if not is_local_process_alive(pid, handle.proc_start_time):
            return True
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                return False
        return True

    def check_health(
        self,
        min_free_disk_gb: float = 20.0,
        max_ram_percent: float = 92.0,
    ) -> HostHealth:
        if self._health_override is not None:
            return self._health_override
        usage = shutil.disk_usage(Path.cwd())
        free_gb = usage.free / (1024**3)
        reasons: List[str] = []
        if free_gb < min_free_disk_gb:
            reasons.append(f"Low disk on {self.host}: {free_gb:.1f} GB < {min_free_disk_gb:.1f} GB")
        return HostHealth(
            host=self.host,
            backend_name=self.name,
            ok=len(reasons) == 0,
            free_disk_gb=free_gb,
            ram_used_pct=20.0,
            driver_ok=True,
            throttled=False,
            reasons=reasons,
        )


# ----------------------------------------------------------------------
# 2. LocalNvidiaBackend (bare-metal nvidia-smi multi-GPU discovery)
# ----------------------------------------------------------------------
class LocalNvidiaBackend(ComputeBackend):
    """Discovers authorized idle GPUs via nvidia-smi and binds CUDA_VISIBLE_DEVICES=<uuid>."""

    def __init__(
        self,
        name: str = "local_nvidia",
        host: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        cmd_runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
    ) -> None:
        super().__init__(
            name=name,
            backend_type="local_nvidia",
            host=host or socket.gethostname(),
            config=config,
        )
        self._run = cmd_runner or subprocess.run
        self._procs: Dict[int, subprocess.Popen[bytes]] = {}
        self.pci_blacklist = set(self.config.get("faulty_gpu_pci_blacklist", []))

    def discover_slots(self, leased_keys: Optional[Set[str]] = None) -> List[GpuSlot]:
        leased = leased_keys or set()
        try:
            res = self._run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu,pci.bus_id",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except OSError:
            return []
        if res.returncode != 0:
            return []

        busy_uuids: Set[str] = set()
        try:
            app_res = self._run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if app_res.returncode == 0:
                for line in app_res.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if parts and parts[0]:
                        busy_uuids.add(parts[0])
        except OSError:
            pass

        # Respect pre-existing CUDA_VISIBLE_DEVICES restriction if set
        allowed_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        allowed_tokens = {t.strip() for t in allowed_env.split(",") if t.strip()} if allowed_env else None

        slots: List[GpuSlot] = []
        for raw_line in res.stdout.splitlines():
            line = raw_line.strip()
            if not line or "Unable to determine" in line or "Unknown Error" in line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            try:
                idx = int(parts[0])
                uuid = parts[1]
                model = parts[2]
                mem_total = int(float(parts[3]))
                mem_free = int(float(parts[4]))
                util = float(parts[5])
                pci = parts[6] if len(parts) > 6 else ""
            except ValueError:
                continue

            if pci in self.pci_blacklist:
                continue
            if allowed_tokens is not None and (str(idx) not in allowed_tokens and uuid not in allowed_tokens):
                continue

            is_idle = (uuid not in busy_uuids) and (util <= 10.0) and (mem_free >= 0.75 * mem_total)
            slot = GpuSlot(
                host=self.host,
                backend_name=self.name,
                backend_type="local_nvidia",
                gpu_index=idx,
                gpu_uuid=uuid,
                model_name=model,
                vram_total_mb=mem_total,
                vram_free_mb=mem_free,
                utilization_pct=util,
                is_idle=is_idle,
                is_healthy=True,
                pci_bus_id=pci,
            )
            if is_idle and slot.lease_key not in leased:
                slots.append(slot)
        return slots

    def launch(self, spec: LaunchSpec) -> JobHandle:
        if not isinstance(spec.command, list) or not spec.command:
            raise ValueError("LaunchSpec.command must be a non-empty argv list")
        spec.attempt_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = spec.attempt_dir / "stdout.log"
        stderr_path = spec.attempt_dir / "stderr.log"

        gpu_uuid = spec.slot.gpu_uuid if spec.slot is not None else "CPU"
        lease_key = spec.slot.lease_key if spec.slot is not None else f"{self.host}::cpu::{spec.run_id}"

        env = dict(spec.env)
        if spec.gpus > 0 and spec.slot is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        env["DEEPH_ATTEMPT_DIR"] = str(spec.attempt_dir)
        env["DEEPH_RUN_ID"] = spec.run_id

        # Wrap with timeout command if available so worker enforces independent runtime limit
        cmd = list(spec.command)
        timeout_bin = shutil.which("timeout")
        if timeout_bin and spec.timeout_seconds > 0:
            cmd = [timeout_bin, "--signal=TERM", "--kill-after=30", str(int(spec.timeout_seconds))] + cmd

        with open(stdout_path, "wb") as out_f, open(stderr_path, "wb") as err_f:
            proc = subprocess.Popen(
                cmd,
                cwd=spec.workdir,
                env=env,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )

        self._procs[proc.pid] = proc
        start_time = get_local_process_start_time(proc.pid)
        return JobHandle(
            backend_name=self.name,
            backend_type="local_nvidia",
            host=self.host,
            lease_key=lease_key,
            attempt_dir=str(spec.attempt_dir),
            pid=proc.pid,
            proc_start_time=start_time,
            gpu_uuid=gpu_uuid,
        )

    def poll(self, handle: JobHandle) -> JobStatus:
        pid = handle.pid
        if pid is None:
            return JobStatus(alive=False, finished=True, exit_code=-1, state_str="MISSING_PID")

        proc = self._procs.get(pid)
        if proc is not None:
            rc = proc.poll()
            if rc is None:
                return JobStatus(alive=True, finished=False, state_str="RUNNING", gpu_uuid=handle.gpu_uuid)
            self._procs.pop(pid, None)
            return JobStatus(
                alive=False,
                finished=True,
                exit_code=rc,
                state_str="COMPLETED" if rc == 0 else "FAILED",
                gpu_uuid=handle.gpu_uuid,
            )

        if is_local_process_alive(pid, handle.proc_start_time):
            return JobStatus(
                alive=True,
                finished=False,
                state_str="RUNNING_ORPHAN_ADOPTED",
                gpu_uuid=handle.gpu_uuid,
            )
        result_json = Path(handle.attempt_dir) / "result.json"
        rc = 0 if result_json.exists() else -9
        return JobStatus(alive=False, finished=True, exit_code=rc, state_str="EXITED_ORPHAN", gpu_uuid=handle.gpu_uuid)

    def cancel(self, handle: JobHandle, owned_job_ids: Optional[Set[str]] = None) -> bool:
        pid = handle.pid
        if pid is None:
            return False
        if not is_local_process_alive(pid, handle.proc_start_time):
            return True
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                return False
        return True

    def check_health(
        self,
        min_free_disk_gb: float = 20.0,
        max_ram_percent: float = 92.0,
    ) -> HostHealth:
        reasons: List[str] = []
        driver_ok = True
        try:
            res = self._run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10, check=False)
            if res.returncode != 0 or "Failed" in res.stderr:
                driver_ok = False
                reasons.append(f"nvidia-smi driver error on {self.host}: {res.stderr.strip()}")
        except OSError as exc:
            driver_ok = False
            reasons.append(f"nvidia-smi unavailable on {self.host}: {exc}")

        workdir = self.config.get("workdir", ".")
        usage = shutil.disk_usage(workdir if Path(workdir).exists() else Path.cwd())
        free_gb = usage.free / (1024**3)
        if free_gb < min_free_disk_gb:
            reasons.append(f"Low disk on {self.host}: {free_gb:.1f} GB < {min_free_disk_gb:.1f} GB")

        ram_pct = _estimate_local_ram_percent()
        if ram_pct > max_ram_percent:
            reasons.append(f"High RAM on {self.host}: {ram_pct:.1f}% > {max_ram_percent:.1f}%")

        return HostHealth(
            host=self.host,
            backend_name=self.name,
            ok=len(reasons) == 0,
            free_disk_gb=free_gb,
            ram_used_pct=ram_pct,
            driver_ok=driver_ok,
            throttled=False,
            reasons=reasons,
        )


def _estimate_local_ram_percent() -> float:
    """Best-effort stdlib RAM usage % on Linux (/proc/meminfo) or macOS (fallback 0)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        vals: Dict[str, int] = {}
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    num = v.strip().split()[0]
                    vals[k.strip()] = int(num)
            total = vals.get("MemTotal", 0)
            avail = vals.get("MemAvailable", vals.get("MemFree", 0))
            if total > 0:
                return 100.0 * (1.0 - avail / total)
        except (OSError, ValueError, IndexError):
            pass
    return 0.0


# ----------------------------------------------------------------------
# 3. SlurmBackend (local OR SSH BatchMode=yes, multi-host guardrails)
# ----------------------------------------------------------------------
class SlurmBackend(ComputeBackend):
    """Slurm backend running locally or over SSH (BatchMode=yes).

    Real-cluster guardrails built in:
    - `papp-gpu-bz`: ALWAYS passes `--chdir=/share/lws/projects/deeph-metal` (since `/home/lws`
      is NOT mounted on compute nodes) AND injects a GPU-health precheck guarding against
      faulted `qdd10nb24a01g1` GPU1 (`0000:27:00.0`) -> exits 86 for clean transient retry!
    - `sczd420`: respects user `GrpTRES=gres/gpu=8` MINUS active/pending jobs from other
      users/prefixes (e.g. `jyt_*`), and NEVER cancels or touches jobs not launched by our
      scheduler (`job_name_prefix` + SQLite owned job IDs).
    """

    def __init__(
        self,
        name: str,
        host: str,
        config: Dict[str, Any],
        cmd_runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
    ) -> None:
        super().__init__(name=name, backend_type="slurm", host=host, config=config)
        self._run = cmd_runner or subprocess.run
        self.ssh_alias: Optional[str] = config.get("ssh_alias") or None
        self.partition: str = str(config.get("partition", "gpu"))
        self.chdir: str = str(config.get("chdir") or config.get("workdir") or ".")
        self.workdir: str = str(config.get("workdir") or self.chdir)
        self.gpu_model: str = str(config.get("gpu_model", "GPU"))
        self.vram_gb: int = int(config.get("vram_gb", 24))
        self.cpus_per_gpu: int = int(config.get("cpus_per_gpu", 8))
        self.mem_gb_per_gpu: int = int(config.get("mem_gb_per_gpu", 48))
        self.user_gpu_quota: Optional[int] = (
            int(config["user_gpu_quota"]) if config.get("user_gpu_quota") is not None else None
        )
        self.job_name_prefix: str = str(config.get("job_name_prefix", "dhm_"))
        self.protected_job_prefixes: List[str] = list(config.get("protected_job_prefixes", []))
        self.faulty_gpu_pci_blacklist: List[str] = list(config.get("faulty_gpu_pci_blacklist", []))
        self.faulty_node_gpu_pairs: List[str] = list(config.get("faulty_node_gpu_pairs", []))
        self.max_concurrent_gpus = config.get("max_concurrent_gpus", "auto")
        self.gpu_request_flag: str = str(config.get("gpu_request_flag", "gres"))  # "gres" or "gpus" (sczd420)
        self.omit_mem_flag: bool = bool(config.get("omit_mem_flag", False))  # sczd420 auto-allocates RAM/GPU
        self.exclude_nodes: List[str] = list(config.get("exclude_nodes", []))

        # Validate papp-gpu-bz guardrail explicitly
        if "papp-gpu-bz" in (self.name, self.host, self.ssh_alias or ""):
            if not self.chdir or self.chdir.startswith("/home/"):
                raise ValueError(
                    "papp-gpu-bz guardrail: --chdir MUST point under /share/lws/... "
                    "(/home/lws is NOT mounted on compute nodes!)"
                )

    def _exec(self, argv: List[str], timeout: int = 20) -> subprocess.CompletedProcess[str]:
        """Run a Slurm command locally or via SSH BatchMode=yes (gracefully handles transient SSH timeout)."""
        if self.ssh_alias:
            remote_cmd = " ".join(shlex.quote(a) for a in argv)
            full_cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                self.ssh_alias,
                remote_cmd,
            ]
        else:
            full_cmd = argv
        try:
            return self._run(full_cmd, capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(full_cmd, 124, stdout="", stderr=f"Command timed out: {exc}")

    def _parse_gres_gpu_count(self, gres_str: str) -> int:
        """Parse Slurm GRES strings like `gpu:8`, `gpu:rtx5090:8(S:0-1)`, `gpu:4`."""
        for token in gres_str.split(","):
            tok = token.strip()
            if tok.startswith("gpu:"):
                # Strip parenthetical socket suffix
                tok = tok.split("(")[0]
                last = tok.split(":")[-1]
                try:
                    return int(last)
                except ValueError:
                    continue
        return 0

    def _parse_tres_gpu_count(self, tres_str: str) -> int:
        """Parse Slurm TRES/GRES allocation like `gres/gpu=2`, `gpu:1`, `cpu=8,gres/gpu=1`."""
        for token in tres_str.replace(";", ",").split(","):
            tok = token.strip()
            if "gres/gpu=" in tok:
                val = tok.split("gres/gpu=")[-1].split(":")[0]
                try:
                    return int(val)
                except ValueError:
                    pass
            elif tok.startswith("gpu:"):
                return self._parse_gres_gpu_count(tok)
        return 0

    def discover_slots(self, leased_keys: Optional[Set[str]] = None) -> List[GpuSlot]:
        """Discover healthy idle Slurm GPU capacity respecting node faults and user quotas."""
        leased = leased_keys or set()

        # 1. Query node GRES & states via sinfo
        sinfo = self._exec(
            ["sinfo", "-p", self.partition, "-h", "-N", "-o", "%N|%T|%G"],
            timeout=15,
        )
        if sinfo.returncode != 0:
            return []

        # Count faulty GPUs per node from config (e.g. "qdd10nb24a01g1:1")
        faulty_per_node: Dict[str, int] = {}
        for pair in self.faulty_node_gpu_pairs:
            node = pair.split(":")[0].strip()
            if node:
                faulty_per_node[node] = faulty_per_node.get(node, 0) + 1

        node_total_healthy: Dict[str, int] = {}
        for line in sinfo.stdout.splitlines():
            line = line.strip()
            if not line or "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                continue
            node, state, gres = parts[0], parts[1].lower(), parts[2]
            if any(bad in state for bad in ("down", "drain", "fail", "unk", "maint")):
                continue
            if node in self.exclude_nodes:
                continue
            total_gpus = self._parse_gres_gpu_count(gres)
            healthy = max(0, total_gpus - faulty_per_node.get(node, 0))
            if healthy > 0:
                node_total_healthy[node] = max(node_total_healthy.get(node, 0), healthy)

        # 2. Query active/pending jobs on partition to subtract busy GPUs & check user quota
        squeue_part = self._exec(
            ["squeue", "-p", self.partition, "-h", "-o", "%i|%u|%j|%T|%N|%b"],
            timeout=15,
        )
        busy_per_node: Dict[str, int] = {}
        user_active_gpus = 0
        own_running_gpus = 0
        own_pending_gpus = 0
        # Query current user's jobs (all states R/PD/CG) for quota accounting
        squeue_me = self._exec(
            ["squeue", "--me", "-h", "-o", "%i|%j|%T|%N|%b"],
            timeout=15,
        )
        if squeue_part.returncode == 0:
            for line in squeue_part.stdout.splitlines():
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 6:
                    continue
                _, _, _, state, nodelist, tres = parts[:6]
                if state in {"RUNNING", "R", "COMPLETING", "CG"}:
                    g = self._parse_tres_gpu_count(tres)
                    if nodelist and g > 0:
                        busy_per_node[nodelist] = busy_per_node.get(nodelist, 0) + g

        if squeue_me.returncode == 0:
            for line in squeue_me.stdout.splitlines():
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 5:
                    continue
                _, jname, state, _, tres = parts[:5]
                if state in {"RUNNING", "R", "PENDING", "PD", "COMPLETING", "CG", "CONFIGURING", "CF"}:
                    g = max(1, self._parse_tres_gpu_count(tres)) if "gpu" in tres else 0
                    user_active_gpus += g
                    if jname.startswith(self.job_name_prefix):
                        if state in {"RUNNING", "R", "COMPLETING", "CG"}:
                            own_running_gpus += g
                        else:
                            own_pending_gpus += g

        own_active_gpus = own_running_gpus + own_pending_gpus

        # Calculate total free healthy GPUs across UP nodes (already excludes own_running_gpus)
        free_slots_count = 0
        for node, healthy in node_total_healthy.items():
            busy = busy_per_node.get(node, 0)
            free_slots_count += max(0, healthy - busy)
        # Subtract our own PENDING jobs (not yet counted in busy_per_node)
        free_slots_count = max(0, free_slots_count - own_pending_gpus)

        # Apply user_gpu_quota guardrail (e.g., sczd420 GrpTRES=gres/gpu=8 minus labmate jyt_* & our active jobs)
        if self.user_gpu_quota is not None:
            quota_remaining = max(0, self.user_gpu_quota - user_active_gpus)
            free_slots_count = min(free_slots_count, quota_remaining)

        # Apply explicit numeric max_concurrent_gpus if configured (otherwise 'auto' uses all)
        if isinstance(self.max_concurrent_gpus, int) and self.max_concurrent_gpus > 0:
            cap_remaining = max(0, self.max_concurrent_gpus - own_active_gpus)
            free_slots_count = min(free_slots_count, cap_remaining)

        # Only subtract leases NOT yet visible in squeue (avoids double-subtracting active dhm_* jobs!)
        leased_on_host = sum(1 for k in leased if k.startswith(f"{self.host}::"))
        unseen_leases = max(0, leased_on_host - own_active_gpus)
        net_available = max(0, free_slots_count - unseen_leases)

        slots: List[GpuSlot] = []
        slot_idx = 0
        while len(slots) < net_available:
            slot_id = f"slurm-slot-{slot_idx:02d}"
            lease_key = f"{self.host}::{slot_id}"
            slot_idx += 1
            if lease_key in leased:
                continue
            slots.append(
                GpuSlot(
                    host=self.host,
                    backend_name=self.name,
                    backend_type="slurm",
                    gpu_index=len(slots),
                    gpu_uuid=f"PENDING_SLURM_UUID:{self.host}:{slot_id}",
                    model_name=self.gpu_model,
                    vram_total_mb=self.vram_gb * 1024,
                    vram_free_mb=self.vram_gb * 1024,
                    utilization_pct=0.0,
                    is_idle=True,
                    is_healthy=True,
                    slot_id=slot_id,
                )
            )
        return slots

    def build_sbatch_script(self, spec: LaunchSpec) -> str:
        """Build deterministic Slurm sbatch wrapper with --chdir and GPU-health precheck."""
        # Sanitize job_name for Slurm (strip path separators like '/')
        raw_name = (spec.job_name or f"{self.job_name_prefix}{spec.run_id}").replace("/", "_")
        job_name = raw_name[:28]
        if not job_name.startswith(self.job_name_prefix):
            job_name = f"{self.job_name_prefix}{job_name}"[:28]

        cpus = spec.cpus or (self.cpus_per_gpu * max(1, spec.gpus))
        mem_gb = spec.mem_gb or (self.mem_gb_per_gpu * max(1, spec.gpus))
        hours = max(1, int((spec.timeout_seconds + 3599) // 3600))
        time_limit = f"{hours:02d}:00:00"
        attempt_dir_str = str(spec.attempt_dir)
        blacklist_csv = ",".join(self.faulty_gpu_pci_blacklist)
        faulty_pairs_csv = ",".join(self.faulty_node_gpu_pairs)
        cmd_quoted = " ".join(shlex.quote(a) for a in spec.command)

        # CRITICAL: All #SBATCH directives MUST precede any shell command (including `set -euo pipefail`)!
        lines = [
            "#!/usr/bin/env bash",
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --partition={self.partition}",
            f"#SBATCH --chdir={self.chdir}",
            f"#SBATCH --cpus-per-task={cpus}",
            f"#SBATCH --time={time_limit}",
            f"#SBATCH --output={attempt_dir_str}/stdout.log",
            f"#SBATCH --error={attempt_dir_str}/stderr.log",
        ]
        if not self.omit_mem_flag:
            lines.append(f"#SBATCH --mem={mem_gb}G")
        if self.exclude_nodes:
            lines.append(f"#SBATCH --exclude={','.join(self.exclude_nodes)}")
        if spec.gpus > 0:
            if self.gpu_request_flag == "gpus":
                lines.append(f"#SBATCH --gpus={spec.gpus}")
            else:
                lines.append(f"#SBATCH --gres=gpu:{spec.gpus}")

        lines.extend(
            [
                "",
                "set -euo pipefail",
                f"mkdir -p {shlex.quote(attempt_dir_str)}",
                f"trap 'rc=$?; printf \"%s\\n\" \"$rc\" > {shlex.quote(attempt_dir_str)}/exit_code.txt' EXIT",
                f"export DEEPH_ATTEMPT_DIR={shlex.quote(attempt_dir_str)}",
                f"export DEEPH_RUN_ID={shlex.quote(spec.run_id)}",
                f"export DEEPH_TASK_ID={shlex.quote(spec.task_id)}",
            ]
        )

        for k, v in sorted(spec.env.items()):
            if k in {"CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "SLURM_NODELIST", "SLURMD_NODENAME"}:
                continue
            lines.append(f"export {k}={shlex.quote(v)}")

        if spec.gpus > 0:
            # GPU-health precheck guarding against faulted GPUs (e.g., qdd10nb24a01g1 GPU1 0000:27:00.0)
            lines.extend(
                [
                    "",
                    "# --- GPU-health precheck (exit 86 triggers clean transient retry) ---",
                    f"BLACKLIST_PCI={shlex.quote(blacklist_csv)}",
                    f"FAULTY_PAIRS={shlex.quote(faulty_pairs_csv)}",
                    "NODE_NAME=${SLURMD_NODENAME:-$(hostname)}",
                    "if [[ -n \"$FAULTY_PAIRS\" && -n \"${SLURM_JOB_GPUS:-}\" ]]; then",
                    "  IFS=',' read -ra FP_ARR <<< \"$FAULTY_PAIRS\"",
                    "  IFS=',' read -ra JG_ARR <<< \"${SLURM_JOB_GPUS}\"",
                    "  for bad_pair in \"${FP_ARR[@]}\"; do",
                    "    for jg in \"${JG_ARR[@]}\"; do",
                    "      if [[ \"${NODE_NAME}:${jg}\" == \"$bad_pair\" ]]; then",
                    f"        printf '{{\"failure_category\":\"transient\",\"reason\":\"faulted_node_gpu_pair\",\"node\":\"%s\",\"gpu_idx\":\"%s\"}}\\n' \"$NODE_NAME\" \"$jg\" > {shlex.quote(attempt_dir_str)}/precheck_failed.json",
                    f"        exit {FAULTED_GPU_PRECHECK_EXIT_CODE}",
                    "      fi",
                    "    done",
                    "  done",
                    "fi",
                    "NVSMI_OUT=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.free --format=csv,noheader 2>&1) || {",
                    f"  printf '{{\"failure_category\":\"transient\",\"reason\":\"nvidia_smi_failed\",\"node\":\"%s\",\"output\":\"%s\"}}\\n' \"$NODE_NAME\" \"$(echo \"$NVSMI_OUT\" | tr '\\n\"' ' ')\" > {shlex.quote(attempt_dir_str)}/precheck_failed.json",
                    f"  exit {FAULTED_GPU_PRECHECK_EXIT_CODE}",
                    "}",
                    "if echo \"$NVSMI_OUT\" | grep -qiE 'Unable to determine|Unknown Error|No devices were found|ERR!|Failed'; then",
                    f"  printf '{{\"failure_category\":\"transient\",\"reason\":\"faulted_gpu_handle\",\"node\":\"%s\",\"output\":\"%s\"}}\\n' \"$NODE_NAME\" \"$(echo \"$NVSMI_OUT\" | tr '\\n\"' ' ')\" > {shlex.quote(attempt_dir_str)}/precheck_failed.json",
                    f"  exit {FAULTED_GPU_PRECHECK_EXIT_CODE}",
                    "fi",
                    "GPU_UUID=$(echo \"$NVSMI_OUT\" | head -n1 | awk -F',' '{gsub(/ /, \"\", $2); print $2}')",
                    "GPU_PCI=$(echo \"$NVSMI_OUT\" | head -n1 | awk -F',' '{gsub(/ /, \"\", $3); print $3}')",
                    "if [[ -n \"$BLACKLIST_PCI\" ]]; then",
                    "  IFS=',' read -ra BL_ARR <<< \"$BLACKLIST_PCI\"",
                    "  for bad_pci in \"${BL_ARR[@]}\"; do",
                    "    if [[ -n \"$bad_pci\" && \"$GPU_PCI\" == *\"$bad_pci\"* ]]; then",
                    f"      printf '{{\"failure_category\":\"transient\",\"reason\":\"blacklisted_faulted_gpu\",\"node\":\"%s\",\"pci\":\"%s\",\"uuid\":\"%s\"}}\\n' \"$NODE_NAME\" \"$GPU_PCI\" \"$GPU_UUID\" > {shlex.quote(attempt_dir_str)}/precheck_failed.json",
                    f"      exit {FAULTED_GPU_PRECHECK_EXIT_CODE}",
                    "    fi",
                    "  done",
                    "fi",
                    f"printf '{{\"slurm_job_id\":\"%s\",\"node\":\"%s\",\"gpu_uuid\":\"%s\",\"pci_bus_id\":\"%s\"}}\\n' \"${{SLURM_JOB_ID:-}}\" \"$NODE_NAME\" \"$GPU_UUID\" \"$GPU_PCI\" > {shlex.quote(attempt_dir_str)}/gpu_alloc.json",
                ]
            )

        lines.extend(
            [
                "",
                "# --- Execute task command (argv-quoted, never unescaped; trap records exit_code.txt) ---",
                f"{cmd_quoted}",
                "",
            ]
        )
        return "\n".join(lines)

    def launch(self, spec: LaunchSpec) -> JobHandle:
        if not isinstance(spec.command, list) or not spec.command:
            raise ValueError("LaunchSpec.command must be a non-empty argv list")
        script_text = self.build_sbatch_script(spec)
        sbatch_path = Path(spec.attempt_dir) / "run.sbatch"

        if not self.ssh_alias:
            Path(spec.attempt_dir).mkdir(parents=True, exist_ok=True)
            sbatch_path.write_text(script_text, encoding="utf-8")
            res = self._exec(
                ["sbatch", "--parsable", f"--chdir={self.chdir}", str(sbatch_path)],
                timeout=30,
            )
        else:
            # Create remote attempt dir, write script via stdin over SSH, and submit with --chdir
            remote_dir = str(spec.attempt_dir)
            remote_script = f"{remote_dir}/run.sbatch"
            prep = self._exec(["mkdir", "-p", remote_dir], timeout=20)
            if prep.returncode != 0:
                raise RuntimeError(f"Failed to mkdir on {self.host}: {prep.stderr.strip()}")
            full_cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                self.ssh_alias,
                f"cat > {shlex.quote(remote_script)} && sbatch --parsable --chdir={shlex.quote(self.chdir)} {shlex.quote(remote_script)}",
            ]
            res = self._run(
                full_cmd,
                input=script_text,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

        if res.returncode != 0:
            raise RuntimeError(f"sbatch failed on {self.host}: {res.stderr.strip() or res.stdout.strip()}")

        slurm_job_id = res.stdout.strip().split(";")[0].strip()
        if not slurm_job_id:
            raise RuntimeError(f"sbatch returned empty job ID on {self.host}")

        slot_lease = spec.slot.lease_key if spec.slot is not None else f"{self.host}::slurm-{slurm_job_id}"
        gpu_uuid = f"SLURM:{slurm_job_id}"
        return JobHandle(
            backend_name=self.name,
            backend_type="slurm",
            host=self.host,
            lease_key=slot_lease,
            attempt_dir=str(spec.attempt_dir),
            slurm_job_id=slurm_job_id,
            gpu_uuid=gpu_uuid,
        )

    def resolve_attempt_dir(self, local_runs_dir: Path, run_id: str, attempt_num: int) -> Path:
        if self.ssh_alias:
            return Path(self.workdir) / "runs" / run_id / f"attempt_{attempt_num}"
        return local_runs_dir / run_id / f"attempt_{attempt_num}"

    def read_attempt_file(self, attempt_dir: Path | str, filename: str) -> Optional[str]:
        if not self.ssh_alias:
            return super().read_attempt_file(attempt_dir, filename)
        remote_path = f"{attempt_dir}/{filename}"
        res = self._exec(["cat", remote_path], timeout=15)
        if res.returncode == 0:
            return res.stdout
        return None

    def write_attempt_file(self, attempt_dir: Path | str, filename: str, content: str) -> None:
        if not self.ssh_alias:
            super().write_attempt_file(attempt_dir, filename, content)
            return
        remote_dir = str(attempt_dir)
        remote_path = f"{remote_dir}/{filename}"
        full_cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            self.ssh_alias,
            f"mkdir -p {shlex.quote(remote_dir)} && cat > {shlex.quote(remote_path)}",
        ]
        self._run(full_cmd, input=content, capture_output=True, text=True, timeout=20, check=False)

    def _read_gpu_alloc(self, attempt_dir: str) -> Optional[Dict[str, Any]]:
        raw = self.read_attempt_file(attempt_dir, "gpu_alloc.json")
        if raw and raw.strip():
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return None
        return None

    def poll(self, handle: JobHandle) -> JobStatus:
        job_id = handle.slurm_job_id
        if not job_id:
            return JobStatus(alive=False, finished=True, exit_code=-1, state_str="MISSING_SLURM_ID")

        sq = self._exec(["squeue", "-j", str(job_id), "-h", "-o", "%T|%N|%R"], timeout=15)
        if sq.returncode == 124:
            # Transient SSH timeout while polling -> treat as still alive, never falsely mark dead!
            return JobStatus(alive=True, finished=False, state_str="POLL_TIMEOUT", gpu_uuid=handle.gpu_uuid)
        if sq.returncode == 0 and sq.stdout.strip():
            parts = [p.strip() for p in sq.stdout.strip().splitlines()[0].split("|")]
            state = parts[0] if parts else "UNKNOWN"
            node = parts[1] if len(parts) > 1 and parts[1] else None
            reason = parts[2] if len(parts) > 2 else None
            if state in {"PENDING", "PD", "CONFIGURING", "CF"}:
                return JobStatus(
                    alive=True,
                    finished=False,
                    state_str=state,
                    gpu_uuid=handle.gpu_uuid,
                    node_name=node,
                    reason=reason,
                )
            if state in {"RUNNING", "R", "COMPLETING", "CG"}:
                real_uuid = handle.gpu_uuid
                if not real_uuid or real_uuid.startswith(("SLURM:", "PENDING_SLURM_UUID")):
                    alloc = self._read_gpu_alloc(handle.attempt_dir)
                    if alloc:
                        real_uuid = alloc.get("gpu_uuid") or real_uuid
                        node = alloc.get("node") or node
                return JobStatus(
                    alive=True,
                    finished=False,
                    state_str=state,
                    gpu_uuid=real_uuid,
                    node_name=node,
                    reason=reason,
                )

        alloc = self._read_gpu_alloc(handle.attempt_dir)
        real_uuid = alloc.get("gpu_uuid") if alloc else handle.gpu_uuid
        node_name = alloc.get("node") if alloc else None

        # Job left squeue: check sacct first, then scontrol (if slurmdbd down), then exit_code.txt
        sa = self._exec(
            ["sacct", "-j", str(job_id), "-n", "-P", "-X", "-o", "State,ExitCode,NodeList"],
            timeout=15,
        )
        if sa.returncode == 0 and sa.stdout.strip():
            first = sa.stdout.strip().splitlines()[0]
            parts = first.split("|")
            state = parts[0].strip() if parts else "UNKNOWN"
            exit_str = parts[1].strip() if len(parts) > 1 else "1:0"
            node = parts[2].strip() if len(parts) > 2 else node_name
            try:
                rc = int(exit_str.split(":")[0])
            except ValueError:
                rc = 0 if state == "COMPLETED" else 1
            if state.startswith("OUT_OF_MEMORY"):
                return JobStatus(
                    alive=False,
                    finished=True,
                    exit_code=rc or 137,
                    state_str=state,
                    gpu_uuid=real_uuid,
                    node_name=node,
                    reason="SLURM_OOM",
                )
            if state in {"PENDING", "RUNNING", "COMPLETING"}:
                return JobStatus(alive=True, finished=False, state_str=state, gpu_uuid=real_uuid, node_name=node)
            return JobStatus(
                alive=False,
                finished=True,
                exit_code=rc,
                state_str=state,
                gpu_uuid=real_uuid,
                node_name=node,
            )

        # Fallback 1: scontrol show job (works even when slurmdbd/sacct is down, e.g. papp-gpu-bz!)
        sc = self._exec(["scontrol", "show", "job", str(job_id)], timeout=15)
        if sc.returncode == 0 and "JobState=" in sc.stdout:
            kv: Dict[str, str] = {}
            for tok in sc.stdout.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            state = kv.get("JobState", "UNKNOWN")
            node = kv.get("NodeList") or node_name
            exit_str = kv.get("ExitCode", "1:0")
            try:
                rc_parts = exit_str.split(":")
                rc = int(rc_parts[0])
                sig = int(rc_parts[1]) if len(rc_parts) > 1 else 0
                if rc == 0 and sig != 0:
                    rc = 128 + sig
                elif rc == 0 and state not in {"COMPLETED", "PENDING", "RUNNING", "COMPLETING", "CONFIGURING"}:
                    rc = 1
            except ValueError:
                rc = 0 if state == "COMPLETED" else 1
            if state in {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING"}:
                return JobStatus(alive=True, finished=False, state_str=state, gpu_uuid=real_uuid, node_name=node)
            if state.startswith("OUT_OF_MEMORY"):
                return JobStatus(
                    alive=False,
                    finished=True,
                    exit_code=rc or 137,
                    state_str=state,
                    gpu_uuid=real_uuid,
                    node_name=node,
                    reason="SLURM_OOM",
                )
            return JobStatus(alive=False, finished=True, exit_code=rc, state_str=state, gpu_uuid=real_uuid, node_name=node)

        # Fallback 2: wrapper-written exit_code.txt
        raw_rc = self.read_attempt_file(handle.attempt_dir, "exit_code.txt")
        if raw_rc and raw_rc.strip():
            try:
                rc = int(raw_rc.strip().splitlines()[-1])
                return JobStatus(
                    alive=False,
                    finished=True,
                    exit_code=rc,
                    state_str="COMPLETED" if rc == 0 else "FAILED",
                    gpu_uuid=real_uuid,
                    node_name=node_name,
                )
            except ValueError:
                pass

        return JobStatus(alive=False, finished=True, exit_code=-1, state_str="UNKNOWN_EXITED", gpu_uuid=real_uuid)

    def cancel(self, handle: JobHandle, owned_job_ids: Optional[Set[str]] = None) -> bool:
        """Cancel ONLY jobs verified to belong to this scheduler (never touches labmate jobs!)."""
        job_id = handle.slurm_job_id
        if not job_id:
            return False
        if owned_job_ids is not None and str(job_id) not in owned_job_ids:
            return False

        # Double-check job name prefix via squeue before scancel (critical for shared sczd420!)
        sq = self._exec(["squeue", "-j", str(job_id), "-h", "-o", "%j"], timeout=15)
        if sq.returncode == 0 and sq.stdout.strip():
            jname = sq.stdout.strip().splitlines()[0].strip()
            for protected in self.protected_job_prefixes:
                if protected and jname.startswith(protected):
                    return False
            if not jname.startswith(self.job_name_prefix):
                return False

        res = self._exec(["scancel", str(job_id)], timeout=15)
        return res.returncode == 0

    def check_health(
        self,
        min_free_disk_gb: float = 20.0,
        max_ram_percent: float = 92.0,
    ) -> HostHealth:
        reasons: List[str] = []
        free_gb = 0.0
        ram_pct = 0.0

        sinfo = self._exec(["sinfo", "-p", self.partition, "-h", "-o", "%t"], timeout=15)
        driver_ok = sinfo.returncode == 0
        if not driver_ok:
            reasons.append(f"Slurm unreachable on {self.host}: {sinfo.stderr.strip()}")

        df = self._exec(["df", "-BG", self.chdir], timeout=15)
        if df.returncode == 0:
            lines = df.stdout.strip().splitlines()
            if len(lines) >= 2:
                cols = lines[-1].split()
                if len(cols) >= 4:
                    try:
                        free_gb = float(cols[3].rstrip("G"))
                    except ValueError:
                        free_gb = 0.0
            if free_gb < min_free_disk_gb:
                reasons.append(f"Low disk on {self.host}:{self.chdir}: {free_gb:.1f} GB < {min_free_disk_gb:.1f} GB")

        free_mem = self._exec(["free", "-m"], timeout=15)
        if free_mem.returncode == 0:
            for line in free_mem.stdout.splitlines():
                if line.startswith("Mem:"):
                    cols = line.split()
                    if len(cols) >= 7:
                        try:
                            total_m = float(cols[1])
                            avail_m = float(cols[6])
                            if total_m > 0:
                                ram_pct = 100.0 * (1.0 - avail_m / total_m)
                        except ValueError:
                            pass
            if ram_pct > max_ram_percent:
                reasons.append(f"High RAM on {self.host}: {ram_pct:.1f}% > {max_ram_percent:.1f}%")

        return HostHealth(
            host=self.host,
            backend_name=self.name,
            ok=len(reasons) == 0,
            free_disk_gb=free_gb,
            ram_used_pct=ram_pct,
            driver_ok=driver_ok,
            throttled=False,
            reasons=reasons,
        )


# ----------------------------------------------------------------------
# 4. BackendPool (aggregates >5 GPUs across multiple heterogeneous hosts)
# ----------------------------------------------------------------------
class BackendPool:
    """Pools multiple ComputeBackends (e.g., papp-gpu-bz + sczd420) under one scheduler."""

    def __init__(self, backends: Sequence[ComputeBackend]) -> None:
        self.backends: Dict[str, ComputeBackend] = {b.name: b for b in backends}

    def get(self, name: str) -> ComputeBackend:
        return self.backends[name]

    def get_by_host(self, host: str) -> Optional[ComputeBackend]:
        for b in self.backends.values():
            if b.host == host or b.name == host:
                return b
        return None

    def check_all_health(
        self,
        min_free_disk_gb: float = 20.0,
        max_ram_percent: float = 92.0,
    ) -> Dict[str, HostHealth]:
        return {
            name: b.check_health(min_free_disk_gb=min_free_disk_gb, max_ram_percent=max_ram_percent)
            for name, b in self.backends.items()
        }

    def discover_all_slots(
        self,
        leased_keys: Optional[Set[str]] = None,
        healthy_backends: Optional[Set[str]] = None,
    ) -> List[GpuSlot]:
        slots: List[GpuSlot] = []
        for name, backend in self.backends.items():
            if healthy_backends is not None and name not in healthy_backends:
                continue
            slots.extend(backend.discover_slots(leased_keys=leased_keys))
        return slots

    def select_slot(
        self,
        slots: List[GpuSlot],
        *,
        min_vram_gb: float = 0.0,
        preferred_host: Optional[str] = None,
        pinned_slot: Optional[str] = None,
    ) -> Optional[GpuSlot]:
        """Match a ready run to the best available slot respecting VRAM and affinity."""
        candidates = [s for s in slots if s.is_healthy and s.is_idle and s.vram_total_gb + 0.5 >= min_vram_gb]
        if not candidates:
            return None
        if pinned_slot and pinned_slot not in {"true", "True", "1"}:
            for s in candidates:
                if pinned_slot in {s.gpu_uuid, s.lease_key, s.slot_id, str(s.gpu_index)}:
                    return s
            return None
        if preferred_host:
            preferred = [s for s in candidates if s.host == preferred_host or s.backend_name == preferred_host]
            if preferred:
                # Prefer higher VRAM then lowest index for deterministic placement
                preferred.sort(key=lambda s: (-s.vram_total_mb, s.gpu_index))
                return preferred[0]
        candidates.sort(key=lambda s: (-s.vram_total_mb, s.host, s.gpu_index))
        return candidates[0]
