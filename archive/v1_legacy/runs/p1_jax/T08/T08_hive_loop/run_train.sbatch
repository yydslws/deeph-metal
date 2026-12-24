#!/usr/bin/env bash
#SBATCH --job-name=dhm_T08_hive_loop
#SBATCH --partition=gpu
#SBATCH --chdir=/share/lws/projects/deeph-metal
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop/stdout.log
#SBATCH --error=/share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop/stderr.log
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --exclude=qdd10nb24a01g1

set -euo pipefail
mkdir -p /share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop
trap 'rc=$?; printf "%s\n" "$rc" > /share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop/exit_code.txt' EXIT
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=8
export PYTHONPATH=/share/lws/projects/deeph-metal/src:${PYTHONPATH:-}

# --- GPU-health precheck (exit 86 for faulted GPU handle / blacklisted PCI) ---
BLACKLIST_PCI=0000:27:00.0
NODE_NAME=${SLURMD_NODENAME:-$(hostname)}
NVSMI_OUT=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.free --format=csv,noheader 2>&1) || exit 86
if echo "$NVSMI_OUT" | grep -qiE 'Unable to determine|Unknown Error|No devices were found|ERR!|Failed'; then
  printf '{"failure_category":"transient","reason":"faulted_gpu","node":"%s"}\n' "$NODE_NAME" > /share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop/precheck_failed.json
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
printf '{"slurm_job_id":"%s","node":"%s","gpu_uuid":"%s","pci":"%s"}\n' "${SLURM_JOB_ID:-}" "$NODE_NAME" "$GPU_UUID" "$GPU_PCI" > /share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop/gpu_alloc.json

T_START=$(date +%s)
/share/lws/environments/deeph/bin/python -m deeph_metal.models.train --output-dir /share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop --data-dir /small_file/home/deeph/data/MP-60k/dft --manifest-csv /share/lws/projects/deeph-metal/manifests/mp12k_metals/manifest.csv --split-json /share/lws/projects/deeph-metal/manifests/mp12k_metals/split.json --task T08 --train-role backbone_train --val-role router_dev --seed 0 --hidden-dim 192 --edge-dim 192 --max-steps 6000 --val-every 1500 --log-every 20 --heartbeat-sec 60 --checkpoint-min 20 --wall-limit-sec 3600 --export-preds --max-train-structures 96 --max-val-structures 48 --mode hive --loss-type pure_H --n-unique-blocks 4 --n-repeats 1 --sigma-h 2.0 --hive-k-eval 2,4,8,16 --hive-prefix-grid 8 --resume
T_END=$(date +%s)
WALL_S=$((T_END - T_START))
GPU_H=$(awk -v s="$WALL_S" 'BEGIN{printf "%.6f", s/3600.0}')
printf '{"task_id":"T08","job_key":"T08_hive_loop","phase":"train","wall_sec":%s,"gpu_h":%s}\n' "$WALL_S" "$GPU_H" > /share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop/billing.json

# --- Post-training FP64 spectral evaluation on exported dev predictions (never locked_test) ---
/share/lws/environments/deeph/bin/python - /share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop /small_file/home/deeph/data/MP-60k/dft /share/lws/projects/deeph-metal/manifests/mp12k_metals/manifest.csv T08_hive_loop 0 6 6 6 <<'PYEVAL'
import csv, sys
from pathlib import Path
from deeph_metal.physics.evaluator import (
    EvaluationConfig,
    EvaluationMetadata,
    evaluate_pair,
    write_results_csv,
)
out_dir = Path(sys.argv[1])
data_dir = Path(sys.argv[2])
manifest_p = Path(sys.argv[3])
action = sys.argv[4]
seed = int(sys.argv[5])
kmesh = (int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]))
pred_root = out_dir / 'exported_preds'
with manifest_p.open(encoding='utf-8', newline='') as fh:
    rows_m = {r['structure_id']: r for r in csv.DictReader(fh)}
eval_rows = []
if pred_root.exists():
    for pdir in sorted(pred_root.iterdir()):
        sid = pdir.name.replace('__', '/')
        m = rows_m.get(sid)
        if not m or m.get('split') == 'locked_test':
            continue
        ref_dir = data_dir / m.get('source_relpath', sid)
        ne = float(m['n_electrons']) if m.get('n_electrons') else None
        cfg = EvaluationConfig(kmesh=kmesh, n_electrons_override=ne)
        meta = EvaluationMetadata(
            structure_id=sid,
            parent_id=m.get('parent_id', sid),
            split=m.get('split', 'router_dev'),
            material=m.get('material', ''),
            domain='P1_mp12k',
            action=action,
            seed=seed,
        )
        res = evaluate_pair(ref_dir, pdir, pred_h_file='hamiltonians_pred.h5', config=cfg, meta=meta)
        eval_rows.append(res.row)
write_results_csv(eval_rows, out_dir / 'spectral_eval.csv')
print(f'Evaluated {len(eval_rows)} structures -> {out_dir}/spectral_eval.csv')
PYEVAL
