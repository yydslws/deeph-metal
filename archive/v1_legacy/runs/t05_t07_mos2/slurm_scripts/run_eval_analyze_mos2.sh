#!/bin/bash
#SBATCH -J dhm_mos2_eval
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH -p gpu
#SBATCH -t 00:15:00
#SBATCH -o /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/logs/eval_all_%j.out
#SBATCH -e /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/logs/eval_all_%j.err

set -euo pipefail
export PYTHONPATH=/data/run01/sczd420/work/LiWensheng/deeph-metal/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd /data/run01/sczd420/work/LiWensheng/deeph-metal

/data/run01/sczd420/env/python_uv/deeph/bin/python /data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/run_fast_eval_mos2.py

for pair in "underfit balanced" "underfit model_G" "balanced model_G" "model_E model_G"; do
  set -- $pair
  /data/run01/sczd420/env/python_uv/deeph/bin/python tools/run_t05_t07_offline.py     --stage analyze     --shard-csvs "/data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/results_all.csv"     --shard-details "/data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/results_all.details.json"     --reports-dir "/data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/reports_${1}_to_${2}"     --action-a "$1" --K-a 1 --action-b "$2" --K-b 1     --tolerance-mev 10.0 --cost-mode sequential
done
