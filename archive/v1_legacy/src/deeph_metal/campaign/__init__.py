"""Multi-host GPU campaign scheduler and orchestrator for DeepH metal research."""

from .db import CampaignDB, SupervisorLock, SupervisorLockError, assert_test_split_readable
from .backends import (
    BackendPool,
    ComputeBackend,
    GpuSlot,
    HostHealth,
    JobHandle,
    JobStatus,
    LaunchSpec,
    LocalNvidiaBackend,
    MockBackend,
    SlurmBackend,
)
from .monitor import (
    FailureClassification,
    ValidationResult,
    classify_failure,
    save_checkpoint_atomic,
    validate_attempt_output,
    write_heartbeat_atomic,
)
from .reporting import (
    generate_colab_request,
    generate_decision_report,
    generate_status_report,
)
from .scheduler import (
    CampaignScheduler,
    PlanValidationError,
    compute_run_id,
    load_campaign_config,
    validate_campaign_plan,
)

__all__ = [
    "BackendPool",
    "CampaignDB",
    "CampaignScheduler",
    "ComputeBackend",
    "FailureClassification",
    "GpuSlot",
    "HostHealth",
    "JobHandle",
    "JobStatus",
    "LaunchSpec",
    "LocalNvidiaBackend",
    "MockBackend",
    "PlanValidationError",
    "SlurmBackend",
    "SupervisorLock",
    "SupervisorLockError",
    "ValidationResult",
    "assert_test_split_readable",
    "classify_failure",
    "compute_run_id",
    "generate_colab_request",
    "generate_decision_report",
    "generate_status_report",
    "load_campaign_config",
    "save_checkpoint_atomic",
    "validate_attempt_output",
    "validate_campaign_plan",
    "write_heartbeat_atomic",
]
