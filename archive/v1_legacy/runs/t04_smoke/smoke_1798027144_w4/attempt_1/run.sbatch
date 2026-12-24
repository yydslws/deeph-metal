#!/usr/bin/env bash
#SBATCH --job-name=dhm_t04_smoke_smoke_17980271
#SBATCH --partition=gpu
#SBATCH --chdir=/share/lws/projects/deeph-metal
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=/share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1/stdout.log
#SBATCH --error=/share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1/stderr.log
#SBATCH --mem=32G
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p /share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1
trap 'rc=$?; printf "%s\n" "$rc" > /share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1/exit_code.txt' EXIT
export DEEPH_ATTEMPT_DIR=/share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1
export DEEPH_RUN_ID=t04_smoke/smoke_1798027144_w4
export DEEPH_TASK_ID=T04
export PATH='/Users/yydslws/Library/Application Support/Antigravity/bin:/Users/yydslws/.local/bin:/Users/yydslws/.local/npm-global/bin:/Users/yydslws/.antigravity/antigravity/bin:/Users/yydslws/.local/bin:/Users/yydslws/.local/npm-global/bin:/opt/homebrew/bin:/opt/homebrew/sbin:/Library/Frameworks/Python.framework/Versions/3.12/bin:/usr/local/bin:/System/Cryptexes/App/usr/bin:/usr/bin:/bin:/usr/sbin:/sbin:/var/run/com.apple.security.cryptexd/codex.system/bootstrap/usr/local/bin:/var/run/com.apple.security.cryptexd/codex.system/bootstrap/usr/bin:/var/run/com.apple.security.cryptexd/codex.system/bootstrap/usr/appleinternal/bin:/Library/TeX/texbin:/Users/yydslws/.gemini/antigravity/bin:/Users/yydslws/Library/Application Support/Antigravity/bin:/Users/yydslws/.local/bin:/Users/yydslws/.local/npm-global/bin:/Users/yydslws/.antigravity/antigravity/bin:/Users/yydslws/miniconda3/bin:/Users/yydslws/miniconda3/condabin'

# --- GPU-health precheck (exit 86 triggers clean transient retry) ---
BLACKLIST_PCI=0000:27:00.0
FAULTY_PAIRS=qdd10nb24a01g1:1
NODE_NAME=${SLURMD_NODENAME:-$(hostname)}
if [[ -n "$FAULTY_PAIRS" && -n "${SLURM_JOB_GPUS:-}" ]]; then
  IFS=',' read -ra FP_ARR <<< "$FAULTY_PAIRS"
  IFS=',' read -ra JG_ARR <<< "${SLURM_JOB_GPUS}"
  for bad_pair in "${FP_ARR[@]}"; do
    for jg in "${JG_ARR[@]}"; do
      if [[ "${NODE_NAME}:${jg}" == "$bad_pair" ]]; then
        printf '{"failure_category":"transient","reason":"faulted_node_gpu_pair","node":"%s","gpu_idx":"%s"}\n' "$NODE_NAME" "$jg" > /share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1/precheck_failed.json
        exit 86
      fi
    done
  done
fi
NVSMI_OUT=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.free --format=csv,noheader 2>&1) || {
  printf '{"failure_category":"transient","reason":"nvidia_smi_failed","node":"%s","output":"%s"}\n' "$NODE_NAME" "$(echo "$NVSMI_OUT" | tr '\n"' ' ')" > /share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1/precheck_failed.json
  exit 86
}
if echo "$NVSMI_OUT" | grep -qiE 'Unable to determine|Unknown Error|No devices were found|ERR!|Failed'; then
  printf '{"failure_category":"transient","reason":"faulted_gpu_handle","node":"%s","output":"%s"}\n' "$NODE_NAME" "$(echo "$NVSMI_OUT" | tr '\n"' ' ')" > /share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1/precheck_failed.json
  exit 86
fi
GPU_UUID=$(echo "$NVSMI_OUT" | head -n1 | awk -F',' '{gsub(/ /, "", $2); print $2}')
GPU_PCI=$(echo "$NVSMI_OUT" | head -n1 | awk -F',' '{gsub(/ /, "", $3); print $3}')
if [[ -n "$BLACKLIST_PCI" ]]; then
  IFS=',' read -ra BL_ARR <<< "$BLACKLIST_PCI"
  for bad_pci in "${BL_ARR[@]}"; do
    if [[ -n "$bad_pci" && "$GPU_PCI" == *"$bad_pci"* ]]; then
      printf '{"failure_category":"transient","reason":"blacklisted_faulted_gpu","node":"%s","pci":"%s","uuid":"%s"}\n' "$NODE_NAME" "$GPU_PCI" "$GPU_UUID" > /share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1/precheck_failed.json
      exit 86
    fi
  done
fi
printf '{"slurm_job_id":"%s","node":"%s","gpu_uuid":"%s","pci_bus_id":"%s"}\n' "${SLURM_JOB_ID:-}" "$NODE_NAME" "$GPU_UUID" "$GPU_PCI" > /share/lws/projects/deeph-metal/runs/t04_smoke/smoke_1798027144_w4/attempt_1/gpu_alloc.json

# --- Execute task command (argv-quoted, never unescaped; trap records exit_code.txt) ---
/share/lws/environments/deeph/bin/python -c 'import json, os, socket, subprocess, sys, time
from pathlib import Path
adir = Path(os.environ['"'"'DEEPH_ATTEMPT_DIR'"'"'])
adir.mkdir(parents=True, exist_ok=True)
ckpt = adir / '"'"'last.ckpt'"'"'
start_step = json.loads(ckpt.read_text())['"'"'global_step'"'"'] if ckpt.exists() else 0
target = int(sys.argv[1])
gpu = '"'"''"'"'
alloc_p = adir / '"'"'gpu_alloc.json'"'"'
if alloc_p.exists():
    try:
        gpu = json.loads(alloc_p.read_text()).get('"'"'gpu_uuid'"'"', '"'"''"'"')
    except Exception:
        gpu = '"'"''"'"'
if not gpu:
    try:
        nv = subprocess.run(['"'"'nvidia-smi'"'"', '"'"'--query-gpu=uuid'"'"', '"'"'--format=csv,noheader'"'"'], capture_output=True, text=True, timeout=10)
        if nv.returncode == 0 and nv.stdout.strip():
            gpu = nv.stdout.strip().splitlines()[0].strip()
    except Exception:
        gpu = '"'"''"'"'
if not gpu:
    gpu = os.environ.get('"'"'DEEPH_MOCK_GPU_UUID'"'"', '"'"''"'"') or os.environ.get('"'"'CUDA_VISIBLE_DEVICES'"'"', '"'"''"'"')
for s in range(start_step + 1, target + 1):
    (adir / '"'"'heartbeat.json'"'"').write_text(json.dumps({'"'"'timestamp'"'"': time.time(), '"'"'step'"'"': s, '"'"'loss'"'"': 1.0 / s, '"'"'gpu_uuid'"'"': gpu}))
    ckpt.write_text(json.dumps({'"'"'global_step'"'"': s, '"'"'gpu_uuid'"'"': gpu, '"'"'model_state'"'"': {'"'"'ok'"'"': True}}))
    time.sleep(float(sys.argv[2]))
(adir / '"'"'result.json'"'"').write_text(json.dumps({'"'"'status'"'"': '"'"'ok'"'"', '"'"'host'"'"': socket.gethostname(), '"'"'gpu_uuid'"'"': gpu, '"'"'start_step'"'"': start_step, '"'"'end_step'"'"': target, '"'"'metrics'"'"': {'"'"'loss'"'"': 1.0 / target}}))
os.sync() if hasattr(os, '"'"'sync'"'"') else None' 2 6.0
