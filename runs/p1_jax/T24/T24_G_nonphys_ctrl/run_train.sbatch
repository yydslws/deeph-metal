#!/usr/bin/env bash
#SBATCH --job-name=dhm_T24_G_nonphys_ctrl
#SBATCH --partition=gpu
#SBATCH --chdir=/share/lws/projects/deeph-metal
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/share/lws/projects/deeph-metal/runs/p1_jax/T24/T24_G_nonphys_ctrl/stdout.log
#SBATCH --error=/share/lws/projects/deeph-metal/runs/p1_jax/T24/T24_G_nonphys_ctrl/stderr.log
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --exclude=qdd10nb24a01g1

set -euo pipefail
mkdir -p /share/lws/projects/deeph-metal/runs/p1_jax/T24/T24_G_nonphys_ctrl
trap 'rc=$?; printf "%s\n" "$rc" > /share/lws/projects/deeph-metal/runs/p1_jax/T24/T24_G_nonphys_ctrl/exit_code.txt' EXIT
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=8
export PYTHONPATH=/share/lws/projects/deeph-metal/src:${PYTHONPATH:-}

# --- GPU-health precheck (exit 86 for faulted GPU handle / blacklisted PCI) ---
BLACKLIST_PCI=0000:27:00.0
NODE_NAME=${SLURMD_NODENAME:-$(hostname)}
NVSMI_OUT=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.free --format=csv,noheader 2>&1) || exit 86
if echo "$NVSMI_OUT" | grep -qiE 'Unable to determine|Unknown Error|No devices were found|ERR!|Failed'; then
  printf '{"failure_category":"transient","reason":"faulted_gpu","node":"%s"}\n' "$NODE_NAME" > /share/lws/projects/deeph-metal/runs/p1_jax/T24/T24_G_nonphys_ctrl/precheck_failed.json
  exit 86
fi
GPU_UUID=$(echo "$NVSMI_OUT" | head -n1 | awk -F',' '{gsub(/ /, "", $2); print $2}')
GPU_PCI=$(echo "$NVSMI_OUT" | head -n1 | awk -F',' '{gsub(/ /, "", $3); print $3}')
if [[ -n "$BLACKLIST_PCI" ]]; then
  IFS=',' read -ra BL <<< "$BLACKLIST_PCI"
  for bad in "${BL[@]}"; do
    if [[ -n "$bad" && "$GPU_PCI" == *"$bad"* ]]; then exit 86; fi
  done
fi
printf '{"slurm_job_id":"%s","node":"%s","gpu_uuid":"%s","pci":"%s"}\n' "${SLURM_JOB_ID:-}" "$NODE_NAME" "$GPU_UUID" "$GPU_PCI" > /share/lws/projects/deeph-metal/runs/p1_jax/T24/T24_G_nonphys_ctrl/gpu_alloc.json

T_START=$(date +%s)
/share/lws/environments/deeph/bin/python -m deeph_metal.models.train --output-dir /share/lws/projects/deeph-metal/runs/p1_jax/T24/T24_G_nonphys_ctrl --data-dir /small_file/home/deeph/data/MP-60k/dft --manifest-csv /share/lws/projects/deeph-metal/manifests/mp12k_metals/manifest.csv --split-json /share/lws/projects/deeph-metal/manifests/mp12k_metals/split.json --task T24 --train-role backbone_train --val-role router_dev --seed 0 --hidden-dim 192 --edge-dim 192 --max-steps 4000 --val-every 1000 --log-every 20 --heartbeat-sec 60 --checkpoint-min 20 --wall-limit-sec 3600 --export-preds --max-train-structures 48 --max-val-structures 32 --mode direct --loss-type pure_H --aux-mode nonphys_matched_control --aux-weight 0.1 --resume
T_END=$(date +%s)
WALL_S=$((T_END - T_START))
GPU_H=$(awk -v s="$WALL_S" 'BEGIN{printf "%.6f", s/3600.0}')
printf '{"task_id":"T24","job_key":"T24_G_nonphys_ctrl","phase":"train","wall_sec":%s,"gpu_h":%s}\n' "$WALL_S" "$GPU_H" > /share/lws/projects/deeph-metal/runs/p1_jax/T24/T24_G_nonphys_ctrl/billing.json
