#!/usr/bin/env bash
#SBATCH --job-name=dhm_t04_4090
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:20:00
#SBATCH --chdir=/data/run01/sczd420/work/LiWensheng/deeph-metal
#SBATCH --output=/data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t04_rtx4090.out
#SBATCH --error=/data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t04_rtx4090.err

set -euo pipefail
NVSMI=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader 2>&1) || exit 86
echo "$NVSMI" | grep -qiE "Unable to determine|Unknown Error|No devices were found" && exit 86
echo "Allocated GPU: $NVSMI on $(hostname)"

SAMPLES=()
for d in /data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft/940 /data/run01/sczd420/work/LiWensheng/dftcourse/MoS2_train/inputs/dft/941; do
  if [[ -d "$d" ]]; then SAMPLES+=("$d"); fi
done

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=6
/data/run01/sczd420/env/python_uv/deeph/bin/python tools/t04_benchmark.py \
  --sample-dirs "${SAMPLES[@]}" \
  --ao-sizes 64 128 256 512 768 936 1024 1536 2048 \
  --jax-ao-sizes 64 256 512 936 1536 \
  --steps 100 \
  --n-k-bench 4 \
  --soft-vram-cap-gib 20.0 \
  --output-json reports/t04_benchmark_4090.json \
  --output-md reports/t04_benchmark_4090.md
