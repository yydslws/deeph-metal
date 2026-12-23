#!/bin/bash
#SBATCH -J dhm_mos2_balanced
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH -p gpu
#SBATCH -t 00:30:00
#SBATCH -o /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/logs/balanced_%j.out
#SBATCH -e /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/logs/balanced_%j.err

set -euo pipefail
export PYTHONPATH=/data/run01/sczd420/work/LiWensheng/deeph-metal/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /data/run01/sczd420/work/LiWensheng/deeph-metal

echo "=== START balanced (deeph-1.0.6) on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free --format=csv || true

/data/run01/sczd420/env/python_uv/deeph/bin/python tools/run_t05_t07_offline.py   --stage infer --version 1.0.6   --deeph-bin /data/run01/sczd420/work/Zhaobh/dftcourse/python_uv/deeph-1.0.6/bin/deeph-infer   --manifest-csv manifests/mos2_p0/manifest.csv   --split-json manifests/mos2_p0/split.json   --splits router_dev,calibration   --dft-root /data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft   --checkpoint /data/run01/sczd420/work/Dingwx/MoS2_train/outputs_balanced/2026-08-14_22-50-20/model   --action balanced --K 1 --seed 0   --batch-size 4   --work-dir /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/infer

echo "=== EVAL balanced at $(date) ==="
/data/run01/sczd420/env/python_uv/deeph/bin/python tools/run_t05_t07_offline.py   --stage eval   --manifest-csv manifests/mos2_p0/manifest.csv   --split-json manifests/mos2_p0/split.json   --splits router_dev,calibration   --dft-root /data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft   --pred-root /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/infer/balanced_K1_s0_shard00of01/outputs   --infer-meta /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/infer/balanced_K1_s0_shard00of01/infer_meta.json   --action balanced --K 1 --seed 0 --domain P0_MoS2   --kmesh 2 2 1 --smearing 0.05 --window 0.25 --tolerance-mev 10.0   --out-csv /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/results_balanced.csv   --out-json /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/results_balanced.details.json

echo "=== DONE balanced at $(date) ==="
