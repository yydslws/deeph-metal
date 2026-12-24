#!/usr/bin/env bash
#SBATCH --job-name=mv2
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
# sbatch --array=0-4 --job-name=mv2_x run.sbatch args.txt : line i of args.txt holds the arguments of task i (same budget, one GPU each).
set -uo pipefail
L=/data/run01/sczd420/work/LiWensheng; R=$L/metal-v2; cd "$R" || exit 1; mkdir -p logs
export DEEPHE3_PATH=$L/envs/DeepH-E3 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_ON_NODE:-4}
A=$(sed -n "$((${SLURM_ARRAY_TASK_ID:-0}+1))p" "$1"); echo "$(hostname) $(date +%s) $A"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
eval "$L/envs/e3/bin/python -W ignore code/scripts/train_sczd/train.py $A"
