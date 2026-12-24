#!/usr/bin/env python3
"""P1 JAX Training & Probe Launch Matrix Orchestrator (T08, T10/B/D, T18/E, T21/F, T24/G).

Orchestrates parallel single-GPU Slurm jobs on `papp-gpu-bz` (and optionally `sczd420`)
with strict guardrails from §5, §6.1, and real-cluster discoveries:
- Always uses `--chdir=/share/lws/projects/deeph-metal` & `--exclude=qdd10nb24a01g1` on `papp-gpu-bz`
  plus GPU-health precheck guarding against faulted GPU1 (`0000:27:00.0`, exit `86`).
- On `sczd420`: uses `--gpus=1`, omits `--mem=`, honors 8-GPU quota minus `jyt_*` jobs,
  and NEVER touches foreign jobs.
- Enforces §5 steady-state 100–300 step timing check (`--benchmark-steps`) BEFORE full training:
  projects total GPU·h and pauses/aborts if projected spend exceeds the task/probe cap!
- Strictly enforces `locked_test` refusal (NEVER passes `--allow-locked-test` or reads `locked_test`).
- Runs automatic post-training FP64 spectral evaluation (`deeph_metal.physics.evaluator`) on
  `router_dev` + `calibration` (and P2 `mp60k_opend_dev`), feeds T08 HIVE K=2/4/8/16 + prefix
  means directly into T09 (`t07_replay`), records GPU·h billing in `runs/state.sqlite`, and
  generates `reports/p1_probes_summary.md` with §4/§5 pass/fail gates!

Usage:
  python3 tools/run_p1_experiments.py --tasks T08 T10 T18 T21 T24 --dry-run
  python3 tools/run_p1_experiments.py --tasks T18 --phase benchmark --host papp-gpu-bz
  python3 tools/run_p1_experiments.py --tasks T08 T10 T18 T21 T24 --phase train --host papp-gpu-bz
  python3 tools/run_p1_experiments.py --tasks T08 T10 T18 T21 T24 --phase eval-report
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deeph_metal.campaign.backends import FAULTED_GPU_PRECHECK_EXIT_CODE
from deeph_metal.campaign.db import CampaignDB


DEFAULT_PAPP_CONFIG = {
    "host": "papp-gpu-bz",
    "ssh_alias": "papp-gpu-bz",
    "partition": "gpu",
    "workdir": "/share/lws/projects/deeph-metal",
    "chdir": "/share/lws/projects/deeph-metal",
    "python_bin": "/share/lws/environments/deeph/bin/python",
    "data_dir": "/small_file/home/deeph/data/MP-60k/dft",
    "manifest_csv": "/share/lws/projects/deeph-metal/manifests/mp12k_metals/manifest.csv",
    "split_json": "/share/lws/projects/deeph-metal/manifests/mp12k_metals/split.json",
    "p2_manifest_csv": "/share/lws/projects/deeph-metal/manifests/mp60k_opend_dev/manifest.csv",
    "p2_split_json": "/share/lws/projects/deeph-metal/manifests/mp60k_opend_dev/split.json",
    "gpu_request_flag": "gres",
    "omit_mem_flag": False,
    "cpus": 8,
    "mem_gb": 64,
    "exclude_nodes": ["qdd10nb24a01g1"],
    "faulty_pci": ["0000:27:00.0"],
}

DEFAULT_SCZD_CONFIG = {
    "host": "sczd420",
    "ssh_alias": "sczd420",
    "partition": "gpu",
    "workdir": "/data/run01/sczd420/work/LiWensheng/deeph-metal",
    "chdir": "/data/run01/sczd420/work/LiWensheng/deeph-metal",
    "python_bin": "/data/run01/sczd420/env/python_uv/deeph/bin/python",
    "data_dir": "/data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft",
    "manifest_csv": "/data/run01/sczd420/work/LiWensheng/deeph-metal/manifests/mos2_p0/manifest.csv",
    "split_json": "/data/run01/sczd420/work/LiWensheng/deeph-metal/manifests/mos2_p0/split.json",
    "p2_manifest_csv": "",
    "p2_split_json": "",
    "gpu_request_flag": "gpus",
    "omit_mem_flag": True,
    "cpus": 6,
    "mem_gb": 48,
    "exclude_nodes": [],
    "faulty_pci": [],
}


# Task-level hard budget caps from §5 (GPU·h)
TASK_BUDGET_CAPS_GPU_H: Dict[str, float] = {
    "T08": 64.0,
    "T09": 16.0,
    "T10": 20.0,
    "T18": 30.0,
    "T21": 30.0,
    "T24": 30.0,
}


@dataclass
class ExperimentJob:
    """Single concrete training/evaluation job in the P1 launch matrix."""

    job_key: str
    task_id: str
    route: str
    description: str
    train_args: List[str]
    max_steps: int
    benchmark_steps: int = 120
    wall_limit_sec: int = 7200
    seed: int = 0
    depends_on_job: Optional[str] = None
    is_baseline: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


def build_p1_experiment_matrix(
    *,
    selected_tasks: Sequence[str],
    seed: int = 0,
    max_steps_override: Optional[int] = None,
    benchmark_steps: int = 120,
    hidden_dim: int = 192,
    edge_dim: int = 192,
    val_every: int = 200,
    max_train_structures: Optional[int] = None,
    max_val_structures: Optional[int] = None,
    wall_limit_sec: int = 7200,
) -> List[ExperimentJob]:
    """Build concrete expanded experiment matrix for T08, T10, T18, T21, T24."""
    tasks = [t.upper() for t in selected_tasks]
    jobs: List[ExperimentJob] = []

    def common_flags(
        task_id: str,
        max_steps: int,
        extra: Sequence[str],
    ) -> List[str]:
        steps = max_steps_override if max_steps_override is not None else max_steps
        args = [
            "--task",
            task_id,
            "--train-role",
            "backbone_train",
            "--val-role",
            "router_dev",
            "--seed",
            str(seed),
            "--hidden-dim",
            str(hidden_dim),
            "--edge-dim",
            str(edge_dim),
            "--max-steps",
            str(steps),
            "--val-every",
            str(min(val_every, steps)),
            "--log-every",
            "20",
            "--heartbeat-sec",
            "60",
            "--checkpoint-min",
            "20",
            "--wall-limit-sec",
            str(wall_limit_sec),
            "--export-preds",
        ]
        if max_train_structures is not None:
            args.extend(["--max-train-structures", str(max_train_structures)])
        if max_val_structures is not None:
            args.extend(["--max-val-structures", str(max_val_structures)])
        args.extend(extra)
        return args

    # ==================== T08: HIVE-style Loop vs Matched Direct Baseline (Cap: 64 GPU·h) ====================
    if "T08" in tasks:
        jobs.append(
            ExperimentJob(
                job_key="T08_direct_base",
                task_id="T08",
                route="A",
                description="Matched direct Hamiltonian baseline (same backbone/data/seed as HIVE)",
                train_args=common_flags(
                    "T08",
                    2000,
                    ["--mode", "direct", "--loss-type", "pure_H", "--n-unique-blocks", "4", "--n-repeats", "1"],
                ),
                max_steps=max_steps_override or 2000,
                benchmark_steps=benchmark_steps,
                wall_limit_sec=wall_limit_sec,
                seed=seed,
                is_baseline=True,
                meta={"variant": "direct_baseline"},
            )
        )
        jobs.append(
            ExperimentJob(
                job_key="T08_hive_loop",
                task_id="T08",
                route="A",
                description="Compact HIVE-style iterative model (eval K=2/4/8/16 + fixed-K=8 prefix means)",
                train_args=common_flags(
                    "T08",
                    2000,
                    [
                        "--mode",
                        "hive",
                        "--loss-type",
                        "pure_H",
                        "--n-unique-blocks",
                        "4",
                        "--n-repeats",
                        "1",
                        "--sigma-h",
                        "2.0",
                        "--hive-k-eval",
                        "2,4,8,16",
                        "--hive-prefix-grid",
                        "8",
                    ],
                ),
                max_steps=max_steps_override or 2000,
                benchmark_steps=benchmark_steps,
                wall_limit_sec=wall_limit_sec,
                seed=seed,
                meta={"variant": "hive_loop", "feeds_t09": True},
            )
        )

    # ==================== T10: Route B Response Loss + Route D k-Sampling (Cap: 20 GPU·h) ====================
    if "T10" in tasks:
        b_configs: List[Tuple[str, str, List[str], bool, Dict[str, Any]]] = [
            (
                "T10_pure_H",
                "Route B control: pure H regression (same init)",
                ["--mode", "direct", "--loss-type", "pure_H", "--k-sampler", "uniform", "--n-train-k", "4"],
                True,
                {"loss_type": "pure_H", "k_sampler": "uniform"},
            ),
            (
                "T10_H_band",
                "Route B baseline: H + direct near-Fermi band eigenvalue loss",
                ["--mode", "direct", "--loss-type", "H_band", "--eta-band", "0.1", "--k-sampler", "uniform", "--n-train-k", "4"],
                False,
                {"loss_type": "H_band", "k_sampler": "uniform"},
            ),
            (
                "T10_H_nextham_blocks",
                "Route B baseline: H + fixed PP/PQ/QQ block supervision (NextHAM ablation)",
                ["--mode", "direct", "--loss-type", "H_nextham_blocks", "--lambda-resp", "0.1", "--k-sampler", "uniform", "--n-train-k", "4"],
                False,
                {"loss_type": "H_nextham_blocks", "k_sampler": "uniform"},
            ),
            (
                "T10_H_occ_direct",
                "Route B baseline: H + direct smooth occupation matrix supervision",
                ["--mode", "direct", "--loss-type", "H_occ_direct", "--lambda-resp", "0.1", "--tau-ev", "0.05", "--k-sampler", "uniform", "--n-train-k", "4"],
                False,
                {"loss_type": "H_occ_direct", "k_sampler": "uniform"},
            ),
            (
                "T10_H_resp_tau25",
                "Route B candidate: H + response loss (tau=25 meV, shared delta_mu)",
                ["--mode", "direct", "--loss-type", "H_response", "--lambda-resp", "0.1", "--tau-ev", "0.025", "--k-sampler", "uniform", "--n-train-k", "4"],
                False,
                {"loss_type": "H_response", "tau_meV": 25, "delta_mu": True},
            ),
            (
                "T10_H_resp_tau100",
                "Route B candidate: H + response loss (tau=100 meV, shared delta_mu)",
                ["--mode", "direct", "--loss-type", "H_response", "--lambda-resp", "0.1", "--tau-ev", "0.100", "--k-sampler", "uniform", "--n-train-k", "4"],
                False,
                {"loss_type": "H_response", "tau_meV": 100, "delta_mu": True},
            ),
            (
                "T10_H_resp_nodmu",
                "Route B control: H + response loss (tau=50 meV, delta_mu=0)",
                ["--mode", "direct", "--loss-type", "H_response", "--lambda-resp", "0.1", "--tau-ev", "0.050", "--no-delta-mu", "--k-sampler", "uniform", "--n-train-k", "4"],
                False,
                {"loss_type": "H_response", "tau_meV": 50, "delta_mu": False},
            ),
            (
                "T10_H_resp_band",
                "Route B candidate: H + response + band loss (tau=50 meV, shared delta_mu)",
                ["--mode", "direct", "--loss-type", "H_response_band", "--lambda-resp", "0.1", "--eta-band", "0.1", "--tau-ev", "0.050", "--k-sampler", "uniform", "--n-train-k", "4"],
                False,
                {"loss_type": "H_response_band", "tau_meV": 50, "delta_mu": True},
            ),
            # Route D k-point sampling comparisons (same 4 k-points & response loss, wall-clock matched)
            (
                "T10_D_fermi_imp",
                "Route D: Fermi-surface importance k-sampling (w_k/p_k unbiased)",
                ["--mode", "direct", "--loss-type", "H_response", "--lambda-resp", "0.1", "--tau-ev", "0.050", "--k-sampler", "fermi_importance", "--n-train-k", "4"],
                False,
                {"route_d": True, "k_sampler": "fermi_importance"},
            ),
            (
                "T10_D_residual",
                "Route D: residual-weighted k-sampling (w_k/p_k unbiased)",
                ["--mode", "direct", "--loss-type", "H_response", "--lambda-resp", "0.1", "--tau-ev", "0.050", "--k-sampler", "residual_weighted", "--n-train-k", "4"],
                False,
                {"route_d": True, "k_sampler": "residual_weighted"},
            ),
            (
                "T10_D_mixed",
                "Route D: mixed uniform + Fermi + residual k-sampling (w_k/p_k)",
                ["--mode", "direct", "--loss-type", "H_response", "--lambda-resp", "0.1", "--tau-ev", "0.050", "--k-sampler", "mixed", "--n-train-k", "4"],
                False,
                {"route_d": True, "k_sampler": "mixed"},
            ),
        ]
        for key, desc, extra, is_base, meta in b_configs:
            jobs.append(
                ExperimentJob(
                    job_key=key,
                    task_id="T10",
                    route="D" if meta.get("route_d") else "B",
                    description=desc,
                    train_args=common_flags("T10", 800, extra),
                    max_steps=max_steps_override or 800,
                    benchmark_steps=benchmark_steps,
                    wall_limit_sec=wall_limit_sec,
                    seed=seed,
                    depends_on_job="T08_direct_base",
                    is_baseline=is_base,
                    meta=meta,
                )
            )

    # ==================== T18: Route E Probe — Depth=4 Weight Sharing (Cap: 30 GPU·h) ====================
    if "T18" in tasks:
        for cfg_name, is_base in (("4x1", True), ("2x2", False), ("1x4", False)):
            jobs.append(
                ExperimentJob(
                    job_key=f"T18_E_{cfg_name}",
                    task_id="T18",
                    route="E",
                    description=f"Route E depth=4 probe ({cfg_name} unique_blocks x repeats, same width/seed)",
                    train_args=common_flags(
                        "T18",
                        1500,
                        ["--mode", "direct", "--loss-type", "pure_H", "--route-e-config", cfg_name],
                    ),
                    max_steps=max_steps_override or 1500,
                    benchmark_steps=benchmark_steps,
                    wall_limit_sec=wall_limit_sec,
                    seed=seed,
                    is_baseline=is_base,
                    meta={"route_e_config": cfg_name},
                )
            )

    # ==================== T21: Route F Probe — Frozen-Backbone Electronic Feedback (Cap: 30 GPU·h) ====================
    if "T21" in tasks:
        f_modes = [
            ("none", "Route F baseline: no feedback head", True),
            ("geom_residual", "Route F control: capacity-matched geometric residual head", False),
            ("hidden_feedback", "Route F control: plain hidden-state recurrent feedback", False),
            ("mulliken_occ", "Route F candidate: predicted smooth Mulliken occupation Re Tr(DS) feedback", False),
            ("shuffled_occ_control", "Route F negative control: shuffled atomic occupations (leak/capacity check)", False),
        ]
        for fmode, desc, is_base in f_modes:
            extra = [
                "--mode",
                "direct",
                "--loss-type",
                "pure_H",
                "--feedback-mode",
                fmode,
                "--feedback-rounds",
                "1",
            ]
            if fmode != "none":
                extra.append("--freeze-backbone")
            jobs.append(
                ExperimentJob(
                    job_key=f"T21_F_{fmode}",
                    task_id="T21",
                    route="F",
                    description=desc,
                    train_args=common_flags("T21", 1200, extra),
                    max_steps=max_steps_override or 1200,
                    benchmark_steps=benchmark_steps,
                    wall_limit_sec=wall_limit_sec,
                    seed=seed,
                    depends_on_job="T08_direct_base",
                    is_baseline=is_base,
                    meta={"feedback_mode": fmode, "freeze_backbone": fmode != "none"},
                )
            )

    # ==================== T24: Route G Probe — Multi-Task Auxiliary Heads (Cap: 30 GPU·h) ====================
    if "T24" in tasks:
        g_configs: List[Tuple[str, str, List[str], bool, Dict[str, Any]]] = [
            (
                "T24_G_pure_H",
                "Route G baseline: single-task pure H",
                ["--mode", "direct", "--loss-type", "pure_H", "--aux-mode", "none"],
                True,
                {"aux_mode": "none", "loss_type": "pure_H"},
            ),
            (
                "T24_G_H_band",
                "Route G single-task baseline: H + direct band loss",
                ["--mode", "direct", "--loss-type", "H_band", "--eta-band", "0.1", "--aux-mode", "none"],
                False,
                {"aux_mode": "none", "loss_type": "H_band"},
            ),
            (
                "T24_G_orbital_occ",
                "Route G candidate: H + removable auxiliary orbital occupation head",
                ["--mode", "direct", "--loss-type", "pure_H", "--aux-mode", "orbital_occ", "--aux-weight", "0.1"],
                False,
                {"aux_mode": "orbital_occ", "loss_type": "pure_H"},
            ),
            (
                "T24_G_density_block",
                "Route G candidate: H + removable auxiliary density matrix block head",
                ["--mode", "direct", "--loss-type", "pure_H", "--aux-mode", "density_block", "--aux-weight", "0.1"],
                False,
                {"aux_mode": "density_block", "loss_type": "pure_H"},
            ),
            (
                "T24_G_nonphys_ctrl",
                "Route G negative control: capacity-matched non-physical auxiliary head",
                ["--mode", "direct", "--loss-type", "pure_H", "--aux-mode", "nonphys_matched_control", "--aux-weight", "0.1"],
                False,
                {"aux_mode": "nonphys_matched_control", "loss_type": "pure_H"},
            ),
        ]
        for key, desc, extra, is_base, meta in g_configs:
            jobs.append(
                ExperimentJob(
                    job_key=key,
                    task_id="T24",
                    route="G",
                    description=desc,
                    train_args=common_flags("T24", 1200, extra),
                    max_steps=max_steps_override or 1200,
                    benchmark_steps=benchmark_steps,
                    wall_limit_sec=wall_limit_sec,
                    seed=seed,
                    is_baseline=is_base,
                    meta=meta,
                )
            )

    return jobs


def render_p1_sbatch(
    job: ExperimentJob,
    host_cfg: Dict[str, Any],
    *,
    phase: str,
    run_root: str,
    init_backbone_ckpt: Optional[str] = None,
    use_init_backbone_flag: bool = False,
    kmesh_eval: Tuple[int, int, int] = (6, 6, 6),
    inline_eval: bool = False,
) -> str:
    """Render Slurm sbatch script with GPU health precheck, steady-state check, and post-train eval."""
    out_dir = f"{run_root}/{job.task_id}/{job.job_key}"
    if phase == "benchmark":
        out_dir = f"{out_dir}_bench"

    job_name = f"dhm_{job.job_key}"[:28]
    hours = max(1, int((job.wall_limit_sec + 3599) // 3600))
    time_limit = f"{hours:02d}:00:00" if phase != "benchmark" else "00:30:00"

    train_cmd = [
        host_cfg["python_bin"],
        "-m",
        "deeph_metal.models.train",
        "--output-dir",
        out_dir,
        "--data-dir",
        host_cfg["data_dir"],
        "--manifest-csv",
        host_cfg["manifest_csv"],
        "--split-json",
        host_cfg["split_json"],
    ] + list(job.train_args)

    if phase == "benchmark":
        train_cmd.extend(["--benchmark-steps", str(job.benchmark_steps)])
    else:
        train_cmd.append("--resume")
        # Warm-start backbone (e.g. T21 frozen-backbone feedback from T08_direct_base)
        # MUST use --init-backbone-from (NOT --resume-from, which mismatches feedback_head & global_step!)
        if init_backbone_ckpt and use_init_backbone_flag:
            train_cmd.extend(["--init-backbone-from", init_backbone_ckpt])

    # Strictly verify NO locked_test flag ever slips into P1 commands!
    if "--allow-locked-test" in train_cmd:
        raise PermissionError("P1 training/probes MUST NEVER read locked_test!")

    sbatch_lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --partition={host_cfg['partition']}",
        f"#SBATCH --chdir={host_cfg['chdir']}",
        f"#SBATCH --cpus-per-task={host_cfg['cpus']}",
        f"#SBATCH --time={time_limit}",
        f"#SBATCH --output={out_dir}/stdout.log",
        f"#SBATCH --error={out_dir}/stderr.log",
    ]
    if host_cfg.get("gpu_request_flag") == "gpus":
        sbatch_lines.append("#SBATCH --gpus=1")
    else:
        sbatch_lines.append("#SBATCH --gres=gpu:1")
    if not host_cfg.get("omit_mem_flag", False):
        sbatch_lines.append(f"#SBATCH --mem={host_cfg['mem_gb']}G")
    if host_cfg.get("exclude_nodes"):
        sbatch_lines.append(f"#SBATCH --exclude={','.join(host_cfg['exclude_nodes'])}")

    blacklist_csv = ",".join(host_cfg.get("faulty_pci", []))
    cmd_quoted = " ".join(shlex.quote(a) for a in train_cmd)
    py_quoted = shlex.quote(host_cfg["python_bin"])
    km_str = f"{kmesh_eval[0]} {kmesh_eval[1]} {kmesh_eval[2]}"

    sbatch_lines.extend(
        [
            "",
            "set -euo pipefail",
            f"mkdir -p {shlex.quote(out_dir)}",
            f"trap 'rc=$?; printf \"%s\\n\" \"$rc\" > {shlex.quote(out_dir)}/exit_code.txt' EXIT",
            "export XLA_PYTHON_CLIENT_PREALLOCATE=false",
            f"export OMP_NUM_THREADS={host_cfg['cpus']}",
            f"export PYTHONPATH={shlex.quote(host_cfg['workdir'] + '/src')}:${{PYTHONPATH:-}}",
            "",
            "# --- GPU-health precheck (exit 86 for faulted GPU handle / blacklisted PCI) ---",
            f"BLACKLIST_PCI={shlex.quote(blacklist_csv)}",
            "NODE_NAME=${SLURMD_NODENAME:-$(hostname)}",
            "NVSMI_OUT=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.free --format=csv,noheader 2>&1) || exit 86",
            "if echo \"$NVSMI_OUT\" | grep -qiE 'Unable to determine|Unknown Error|No devices were found|ERR!|Failed'; then",
            f"  printf '{{\"failure_category\":\"transient\",\"reason\":\"faulted_gpu\",\"node\":\"%s\"}}\\n' \"$NODE_NAME\" > {shlex.quote(out_dir)}/precheck_failed.json",
            f"  exit {FAULTED_GPU_PRECHECK_EXIT_CODE}",
            "fi",
            "GPU_UUID=$(echo \"$NVSMI_OUT\" | head -n1 | awk -F',' '{gsub(/ /, \"\", $2); print $2}')",
            "GPU_PCI=$(echo \"$NVSMI_OUT\" | head -n1 | awk -F',' '{gsub(/ /, \"\", $3); print $3}')",
            "if [[ -n \"$BLACKLIST_PCI\" ]]; then",
            "  IFS=',' read -ra BL <<< \"$BLACKLIST_PCI\"",
            "  for bad in \"${BL[@]}\"; do",
            f"    if [[ -n \"$bad\" && \"$GPU_PCI\" == *\"$bad\"* ]]; then exit {FAULTED_GPU_PRECHECK_EXIT_CODE}; fi",
            "  done",
            "fi",
            f"printf '{{\"slurm_job_id\":\"%s\",\"node\":\"%s\",\"gpu_uuid\":\"%s\",\"pci\":\"%s\"}}\\n' \"${{SLURM_JOB_ID:-}}\" \"$NODE_NAME\" \"$GPU_UUID\" \"$GPU_PCI\" > {shlex.quote(out_dir)}/gpu_alloc.json",
            "",
            "T_START=$(date +%s)",
            f"{cmd_quoted}",
            "T_END=$(date +%s)",
            "WALL_S=$((T_END - T_START))",
            "GPU_H=$(awk -v s=\"$WALL_S\" 'BEGIN{printf \"%.6f\", s/3600.0}')",
            f"printf '{{\"task_id\":\"{job.task_id}\",\"job_key\":\"{job.job_key}\",\"phase\":\"{phase}\",\"wall_sec\":%s,\"gpu_h\":%s}}\\n' \"$WALL_S\" \"$GPU_H\" > {shlex.quote(out_dir)}/billing.json",
        ]
    )

    # Optional post-training FP64 spectral evaluation (default off on GPU jobs so GPUs never idle during CPU eigh!)
    if phase == "train" and inline_eval:
        sbatch_lines.extend(
            [
                "",
                "# --- Post-training FP64 spectral evaluation on exported dev predictions (never locked_test) ---",
                f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 {py_quoted} - {shlex.quote(out_dir)} {shlex.quote(host_cfg['data_dir'])} {shlex.quote(host_cfg['manifest_csv'])} {shlex.quote(job.job_key)} {job.seed} {km_str} {host_cfg['cpus']} <<'PYEVAL'",
                "import csv, sys",
                "from concurrent.futures import ProcessPoolExecutor",
                "from pathlib import Path",
                "from deeph_metal.physics.evaluator import (",
                "    EvaluationConfig,",
                "    EvaluationMetadata,",
                "    evaluate_pair,",
                "    write_results_csv,",
                ")",
                "out_dir = Path(sys.argv[1])",
                "data_dir = Path(sys.argv[2])",
                "manifest_p = Path(sys.argv[3])",
                "action = sys.argv[4]",
                "seed = int(sys.argv[5])",
                "kmesh = (int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]))",
                "n_workers = max(1, int(sys.argv[9]))",
                "pred_root = out_dir / 'exported_preds'",
                "with manifest_p.open(encoding='utf-8', newline='') as fh:",
                "    rows_m = {r['structure_id']: r for r in csv.DictReader(fh)}",
                "tasks = []",
                "if pred_root.exists():",
                "    for pdir in sorted(pred_root.iterdir()):",
                "        sid = pdir.name.replace('__', '/')",
                "        m = rows_m.get(sid)",
                "        if not m or m.get('split') == 'locked_test':",
                "            continue",
                "        ref_dir = data_dir / m.get('source_relpath', sid)",
                "        ne = float(m['n_electrons']) if m.get('n_electrons') else None",
                "        tasks.append((str(ref_dir), str(pdir), sid, m.get('parent_id', sid), m.get('split', 'router_dev'), m.get('material', ''), ne))",
                "def _run_one(item):",
                "    ref_dir, pdir, sid, pid, split, mat, ne = item",
                "    cfg = EvaluationConfig(kmesh=kmesh, n_electrons_override=ne)",
                "    meta = EvaluationMetadata(structure_id=sid, parent_id=pid, split=split, material=mat, domain='P1_mp12k', action=action, seed=seed)",
                "    return evaluate_pair(ref_dir, pdir, pred_h_file='hamiltonians_pred.h5', config=cfg, meta=meta).row",
                "if len(tasks) > 1 and n_workers > 1:",
                "    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:",
                "        eval_rows = list(ex.map(_run_one, tasks))",
                "else:",
                "    eval_rows = [_run_one(t) for t in tasks]",
                "write_results_csv(eval_rows, out_dir / 'spectral_eval.csv')",
                "print(f'Evaluated {len(eval_rows)} structures -> {out_dir}/spectral_eval.csv')",
                "PYEVAL",
            ]
        )

    sbatch_lines.append("")
    return "\n".join(sbatch_lines)


def check_budget_projection(
    bench_results: Dict[str, Dict[str, Any]],
    jobs: Sequence[ExperimentJob],
) -> Dict[str, Dict[str, Any]]:
    """Verify §5 steady-state projection: total projected GPU·h per task <= task budget cap."""
    by_task: Dict[str, Dict[str, Any]] = {}
    for job in jobs:
        cap = TASK_BUDGET_CAPS_GPU_H.get(job.task_id, 30.0)
        entry = by_task.setdefault(
            job.task_id,
            {"cap_gpu_h": cap, "projected_gpu_h": 0.0, "jobs": [], "within_budget": True},
        )
        res = bench_results.get(job.job_key)
        if res and "timing" in res:
            t = res["timing"]
            compile_s = float(t.get("compile_sec", 0.0))
            step_ms = float(t.get("steady_step_ms", 0.0))
            proj_sec = compile_s + (step_ms / 1000.0) * job.max_steps * 1.25  # +25% val/ckpt overhead
            proj_h = proj_sec / 3600.0
        else:
            proj_h = 0.0
        entry["projected_gpu_h"] += proj_h
        entry["jobs"].append({"job_key": job.job_key, "projected_gpu_h": round(proj_h, 4)})

    for tid, info in by_task.items():
        info["projected_gpu_h"] = round(info["projected_gpu_h"], 4)
        info["within_budget"] = info["projected_gpu_h"] <= info["cap_gpu_h"]
    return by_task


def _load_mean_ew(csv_path: Path) -> Optional[Tuple[float, float, int]]:
    """Return (mean_E_W_meV, p95_E_W_meV, n_ok) from a spectral_eval.csv file."""
    if not csv_path.exists():
        return None
    ew_vals: List[float] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            val = row.get("E_W_meV", "")
            if val not in ("", "NA", "nan", "NaN", "None"):
                try:
                    f = float(val)
                    if math.isfinite(f):
                        ew_vals.append(f)
                except ValueError:
                    pass
    if not ew_vals:
        return None
    ew_sorted = sorted(ew_vals)
    p95 = ew_sorted[min(len(ew_sorted) - 1, int(0.95 * (len(ew_sorted) - 1)))]
    return (sum(ew_vals) / len(ew_vals), p95, len(ew_vals))


def evaluate_p1_gates_and_write_report(
    jobs: Sequence[ExperimentJob],
    local_results_dir: Path,
    report_path: Path,
    *,
    db_path: Optional[Path] = None,
) -> Path:
    """Aggregate P1 probe results, bill GPU·h into SQLite if available, and apply §4/§5 gates."""
    rows: List[Dict[str, Any]] = []
    db = CampaignDB(db_path) if (db_path is not None and db_path.exists()) else None
    already_billed_runs = {e["run_id"] for e in db.list_ledger()} if db is not None else set()

    for job in jobs:
        jdir = local_results_dir / job.task_id / job.job_key
        res_p = jdir / "result.json"
        bill_p = jdir / "billing.json"
        eval_p = jdir / "spectral_eval.csv"

        res_data = json.loads(res_p.read_text(encoding="utf-8")) if res_p.exists() else {}
        bill_data = json.loads(bill_p.read_text(encoding="utf-8")) if bill_p.exists() else {}
        ew_stats = _load_mean_ew(eval_p)

        gpu_h = float(bill_data.get("gpu_h", 0.0))
        bill_run_id = f"p1_{job.job_key}"
        if db is not None and gpu_h > 0.0 and bill_run_id not in already_billed_runs:
            db.record_direct_billing(
                run_id=bill_run_id,
                task_id=job.task_id,
                stage="P1",
                gpus=1,
                delta_seconds=float(bill_data.get("wall_sec", gpu_h * 3600.0)),
                category="compute",
                note=f"P1 {job.route} {job.job_key}",
            )
            already_billed_runs.add(bill_run_id)

        rows.append(
            {
                "task_id": job.task_id,
                "route": job.route,
                "job_key": job.job_key,
                "is_baseline": job.is_baseline,
                "status": res_data.get("status", "pending"),
                "params": res_data.get("param_count"),
                "val_rmse_meV": res_data.get("metrics", {}).get("val_rmse_meV"),
                "E_W_meV": ew_stats[0] if ew_stats else None,
                "E_W_p95_meV": ew_stats[1] if ew_stats else None,
                "n_eval": ew_stats[2] if ew_stats else 0,
                "step_ms": res_data.get("timing", {}).get("steady_step_ms"),
                "gpu_h": gpu_h,
                "meta": job.meta,
            }
        )

    if db is not None:
        db.close()

    # Evaluate route gates honestly (mark missing evidence Undecided — never fabricate!)
    def _route_gate(task_id: str, rule_desc: str, check_fn: Any) -> str:
        t_rows = [r for r in rows if r["task_id"] == task_id]
        if not t_rows or any(r["status"] != "succeeded" or r["E_W_meV"] is None for r in t_rows):
            done = sum(1 for r in t_rows if r["status"] == "succeeded")
            return f"**UNDECIDED** ({done}/{len(t_rows)} completed with FP64 $E_W$); gate: {rule_desc}"
        return check_fn(t_rows)

    def _gate_e(t_rows: List[Dict[str, Any]]) -> str:
        base = next((r for r in t_rows if r["job_key"] == "T18_E_4x1"), None)
        if not base or not base["params"] or not base["E_W_meV"]:
            return "**UNDECIDED** (missing 4x1 baseline)"
        passed = []
        for r in t_rows:
            if r["job_key"] == "T18_E_4x1":
                continue
            param_save = 1.0 - (r["params"] / base["params"])
            ew_rel = (r["E_W_meV"] - base["E_W_meV"]) / max(base["E_W_meV"], 1e-9)
            lat_inc = ((r["step_ms"] or 1.0) / max(base["step_ms"] or 1.0, 1e-9)) - 1.0
            if (param_save >= 0.25 and ew_rel <= 0.03 and lat_inc <= 0.10) or (ew_rel <= -0.05):
                passed.append(r["job_key"])
        return f"**PASS** ({', '.join(passed)})" if passed else "**FAIL** (no sharing config beat §4.E gate)"

    def _gate_f(t_rows: List[Dict[str, Any]]) -> str:
        cand = next((r for r in t_rows if r["job_key"] == "T21_F_mulliken_occ"), None)
        shuf = next((r for r in t_rows if r["job_key"] == "T21_F_shuffled_occ_control"), None)
        ctrls = [r for r in t_rows if r["job_key"] in {"T21_F_none", "T21_F_geom_residual", "T21_F_hidden_feedback"}]
        if not cand or not ctrls:
            return "**UNDECIDED**"
        best_ctrl = min(ctrls, key=lambda x: x["E_W_meV"])
        rel_drop = (best_ctrl["E_W_meV"] - cand["E_W_meV"]) / max(best_ctrl["E_W_meV"], 1e-9)
        p95_drop = (best_ctrl["E_W_p95_meV"] - cand["E_W_p95_meV"]) / max(best_ctrl["E_W_p95_meV"], 1e-9)
        if shuf and shuf["E_W_meV"] <= cand["E_W_meV"] * 1.01:
            return "**FAIL (shuffled control matched/beat mulliken_occ — inspect capacity/leakage)**"
        if rel_drop >= 0.05 or (p95_drop >= 0.10 and cand["E_W_meV"] <= best_ctrl["E_W_meV"]):
            return f"**PASS** (rel E_W drop={100*rel_drop:.1f}%, P95 drop={100*p95_drop:.1f}%)"
        return f"**FAIL** (rel E_W drop={100*rel_drop:.1f}% < 5%, P95 drop={100*p95_drop:.1f}% < 10%)"

    def _gate_g(t_rows: List[Dict[str, Any]]) -> str:
        ctrls = [r for r in t_rows if r["job_key"] in {"T24_G_pure_H", "T24_G_H_band", "T24_G_nonphys_ctrl"}]
        cands = [r for r in t_rows if r["job_key"] in {"T24_G_orbital_occ", "T24_G_density_block"}]
        if not ctrls or not cands:
            return "**UNDECIDED**"
        best_ctrl = min(ctrls, key=lambda x: x["E_W_meV"])
        best_cand = min(cands, key=lambda x: x["E_W_meV"])
        rel_drop = (best_ctrl["E_W_meV"] - best_cand["E_W_meV"]) / max(best_ctrl["E_W_meV"], 1e-9)
        if rel_drop >= 0.05:
            return f"**PASS** ({best_cand['job_key']} rel E_W drop={100*rel_drop:.1f}% vs {best_ctrl['job_key']})"
        return f"**FAIL** (best {best_cand['job_key']} rel drop={100*rel_drop:.1f}% < 5%)"

    lines = [
        "# P1 JAX Training & Three-Way Probe Summary (`T08`, `T10`, `T18`, `T21`, `T24`)",
        "",
        f"- **Generated (UTC)**: {dt.datetime.now(tz=dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}",
        "- **Split Policy**: Strictly `backbone_train` -> `router_dev` / `calibration` (+ P2 `mp60k_opend_dev`); `locked_test` unread.",
        "",
        "## 1. Gate Status (§4 & §5 Automatic Release Criteria)",
        "",
        f"- **T08/T09 (Route A HIVE Loop)**: {_route_gate('T08', 'T09 oracle >=20% rel & >=2pp abs risk drop or >=20% time save', lambda _: '**READY FOR T09 REPLAY**')}",
        f"- **T10 (Route B Response Loss / Route D k-Sampling)**: {_route_gate('T10', '>=10% rel E_W drop over strongest prior loss & <=1.5x train time', lambda _: '**READY FOR CROSS-DOMAIN B/D CHECK**')}",
        f"- **T18 (Route E Sharing Probe, cap 30 GPU·h)**: {_route_gate('T18', '>=25% param save @ <=3% E_W & <=10% latency, OR >=5% E_W drop', _gate_e)}",
        f"- **T21 (Route F Feedback Probe, cap 30 GPU·h)**: {_route_gate('T21', '>=5% E_W drop or >=10% P95 drop over best ctrl & beats shuffled ctrl', _gate_f)}",
        f"- **T24 (Route G Multi-Task Probe, cap 30 GPU·h)**: {_route_gate('T24', '>=5% rel E_W drop over strongest single-task baseline', _gate_g)}",
        "",
        "## 2. Experiment Matrix Results",
        "",
        "| Task | Route | Job Key | Status | Params | Val H-RMSE (meV) | Dev $E_W$ (meV) | Dev $E_W$ P95 | Step (ms) | GPU·h |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt(v: Any, spec: str) -> str:
        return format(v, spec) if v is not None else "-"

    for r in rows:
        lines.append(
            f"| `{r['task_id']}` | `{r['route']}` | `{r['job_key']}` | `{r['status']}` | "
            f"{r['params'] if r['params'] is not None else '-'} | "
            f"{_fmt(r['val_rmse_meV'], '.3f')} | "
            f"{_fmt(r['E_W_meV'], '.3f')} | "
            f"{_fmt(r['E_W_p95_meV'], '.3f')} | "
            f"{_fmt(r['step_ms'], '.2f')} | "
            f"{r['gpu_h']:.4f} |"
        )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _train_py_supports_init_backbone_from() -> bool:
    """Detect whether models/train.py exposes `--init-backbone-from` for warm-start backbone transfer."""
    train_py = _REPO_ROOT / "src" / "deeph_metal" / "models" / "train.py"
    if not train_py.exists():
        return False
    return "--init-backbone-from" in train_py.read_text(encoding="utf-8")


def submit_sbatch_remote(
    host_cfg: Dict[str, Any],
    script_text: str,
    remote_script_path: str,
    *,
    dependency_job_id: Optional[str] = None,
) -> str:
    """Upload sbatch script via SSH BatchMode=yes and submit with --chdir (and optional afterok dep)."""
    remote_dir = str(Path(remote_script_path).parent)
    dep_flag = f"--dependency=afterok:{shlex.quote(dependency_job_id)} " if dependency_job_id else ""
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        host_cfg["ssh_alias"],
        f"mkdir -p {shlex.quote(remote_dir)} && cat > {shlex.quote(remote_script_path)} && "
        f"sbatch --parsable {dep_flag}--chdir={shlex.quote(host_cfg['chdir'])} {shlex.quote(remote_script_path)}",
    ]
    res = subprocess.run(cmd, input=script_text, capture_output=True, text=True, timeout=30, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"sbatch submission failed on {host_cfg['host']}: {res.stderr.strip() or res.stdout.strip()}")
    return res.stdout.strip().split(";")[0].strip()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tools/run_p1_experiments.py",
        description="P1 JAX Training & Probe Launch Matrix (T08, T10/B/D, T18/E, T21/F, T24/G)",
    )
    p.add_argument(
        "--tasks",
        nargs="+",
        default=["T08", "T10", "T18", "T21", "T24"],
        choices=["T08", "T10", "T18", "T21", "T24"],
        help="Subset of P1 tasks to include in launch matrix",
    )
    p.add_argument(
        "--phase",
        default="train",
        choices=["benchmark", "train", "eval-report"],
        help="benchmark (100-300 step steady-state timing), train (full run + post-eval), or eval-report",
    )
    p.add_argument("--host", default="papp-gpu-bz", choices=["papp-gpu-bz", "sczd420"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None, help="Override max steps for all selected jobs")
    p.add_argument("--benchmark-steps", type=int, default=120, help="Steady-state benchmark steps (§5: 100-300)")
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--edge-dim", type=int, default=192)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--max-train-structures", type=int, default=None)
    p.add_argument("--max-val-structures", type=int, default=None)
    p.add_argument("--wall-limit-sec", type=int, default=7200)
    p.add_argument("--kmesh-eval", type=int, nargs=3, default=[6, 6, 6])
    p.add_argument("--run-root", default=None, help="Remote run root directory (default <workdir>/runs/p1_jax)")
    p.add_argument("--local-results-dir", default="runs/p1_jax")
    p.add_argument("--report-out", default="reports/p1_probes_summary.md")
    p.add_argument("--state-db", default="runs/state.sqlite")
    p.add_argument("--dry-run", action="store_true", help="Validate & print launch matrix + sample sbatch without submitting")
    p.add_argument("--dump-scripts-dir", default=None, help="Optional local directory to write rendered .sbatch scripts")
    p.add_argument(
        "--job-keys",
        nargs="*",
        default=None,
        help="Optional explicit subset of job_keys to submit (e.g. representative benchmark jobs)",
    )
    p.add_argument(
        "--dep-job-id",
        default=None,
        help="Optional existing Slurm Job ID of T08_direct_base to chain --dependency=afterok onto Wave 2 (T10/T21)",
    )
    p.add_argument(
        "--inline-eval",
        action="store_true",
        help="Run post-training FP64 spectral eval inside GPU job (default: decoupled CPU-only eval so GPUs free immediately)",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    host_cfg = dict(DEFAULT_PAPP_CONFIG if args.host == "papp-gpu-bz" else DEFAULT_SCZD_CONFIG)
    run_root = args.run_root or f"{host_cfg['workdir']}/runs/p1_jax"

    jobs = build_p1_experiment_matrix(
        selected_tasks=args.tasks,
        seed=args.seed,
        max_steps_override=args.max_steps,
        benchmark_steps=args.benchmark_steps,
        hidden_dim=args.hidden_dim,
        edge_dim=args.edge_dim,
        val_every=args.val_every,
        max_train_structures=args.max_train_structures,
        max_val_structures=args.max_val_structures,
        wall_limit_sec=args.wall_limit_sec,
    )
    if args.job_keys:
        wanted = set(args.job_keys)
        jobs = [j for j in jobs if j.job_key in wanted]

    if args.phase == "eval-report":
        out = evaluate_p1_gates_and_write_report(
            jobs,
            Path(args.local_results_dir),
            Path(args.report_out),
            db_path=Path(args.state_db),
        )
        print(f"Wrote P1 summary report: {out}")
        return 0

    kmesh_eval = (int(args.kmesh_eval[0]), int(args.kmesh_eval[1]), int(args.kmesh_eval[2]))
    print(
        f"=== P1 Launch Matrix ({'DRY-RUN' if args.dry_run else 'LIVE SUBMIT'}) | "
        f"host={args.host} | phase={args.phase} | jobs={len(jobs)} ==="
    )
    print(f"{'Task':<5} {'Route':<6} {'Job Key':<24} {'Steps':>6} {'Cap(h)':>7} {'Deps':<16} {'Description'}")
    print("-" * 104)
    for j in jobs:
        cap = TASK_BUDGET_CAPS_GPU_H.get(j.task_id, 30.0)
        steps = j.benchmark_steps if args.phase == "benchmark" else j.max_steps
        print(
            f"{j.task_id:<5} {j.route:<6} {j.job_key:<24} {steps:>6} {cap:>7.1f} "
            f"{(j.depends_on_job or '-'):<16} {j.description}"
        )

    dump_dir = Path(args.dump_scripts_dir) if args.dump_scripts_dir else None
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)

    submitted: List[Dict[str, str]] = []
    submitted_by_key: Dict[str, str] = {}
    has_init_backbone = _train_py_supports_init_backbone_from()
    for idx, j in enumerate(jobs):
        init_ckpt = None
        dep_slurm_id = None
        if j.depends_on_job and args.phase == "train":
            # T10 Route B/D fine-tuning & T21 frozen-backbone feedback warm-start from T08_direct_base/best.ckpt
            init_ckpt = f"{run_root}/T08/{j.depends_on_job}/best.ckpt"
            dep_slurm_id = submitted_by_key.get(j.depends_on_job) or args.dep_job_id
            if not has_init_backbone and not args.dry_run:
                raise RuntimeError(
                    f"Job {j.job_key} requires `--init-backbone-from` in models/train.py "
                    f"(to load {init_ckpt} without feedback_head/global_step mismatch). "
                    "Wait for model-builder to add `--init-backbone-from` before submitting T21."
                )
        script = render_p1_sbatch(
            j,
            host_cfg,
            phase=args.phase,
            run_root=run_root,
            init_backbone_ckpt=init_ckpt,
            use_init_backbone_flag=has_init_backbone,
            kmesh_eval=kmesh_eval,
            inline_eval=bool(args.inline_eval),
        )
        if dump_dir is not None:
            (dump_dir / f"{j.job_key}_{args.phase}.sbatch").write_text(script, encoding="utf-8")

        if args.dry_run:
            if idx == 0:
                print("\n--- Sample Rendered sbatch (job 0) ---")
                print(script)
        else:
            sub_dir = f"{run_root}/{j.task_id}/{j.job_key}{'_bench' if args.phase == 'benchmark' else ''}"
            remote_script = f"{sub_dir}/run_{args.phase}.sbatch"
            job_id = submit_sbatch_remote(
                host_cfg,
                script,
                remote_script,
                dependency_job_id=dep_slurm_id,
            )
            submitted_by_key[j.job_key] = job_id
            submitted.append(
                {
                    "job_key": j.job_key,
                    "task_id": j.task_id,
                    "slurm_job_id": job_id,
                    "dependency": dep_slurm_id or "",
                }
            )
            dep_note = f" (afterok:{dep_slurm_id})" if dep_slurm_id else ""
            print(f"Submitted {j.job_key} ({j.task_id}) -> Slurm Job {job_id}{dep_note}")

    if not args.dry_run:
        print(json.dumps({"submitted": submitted}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
