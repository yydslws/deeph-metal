#!/usr/bin/env bash
#SBATCH --job-name=dhm_t04_5090
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --chdir=/share/lws/projects/deeph-metal
#SBATCH --output=/share/lws/projects/deeph-metal/runs/t04_rtx5090.out
#SBATCH --error=/share/lws/projects/deeph-metal/runs/t04_rtx5090.err

set -euo pipefail
NVSMI=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader 2>&1) || exit 86
echo "$NVSMI" | grep -qiE "Unable to determine|Unknown Error|No devices were found|0000:27:00.0" && exit 86
echo "Allocated GPU: $NVSMI on $(hostname)"

SAMPLES=()
for d in /small_file/home/deeph/data/MP-60k/mp-998890 /small_file/home/deeph/data/MP-60k/mp-1059259; do
  if [[ -d "$d" ]]; then SAMPLES+=("$d"); fi
done

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=8
/share/lws/environments/deeph/bin/python tools/t04_benchmark.py \
  --sample-dirs "${SAMPLES[@]}" \
  --ao-sizes 64 128 256 512 768 936 1024 1536 2048 \
  --jax-ao-sizes 64 256 512 936 1536 \
  --steps 100 \
  --n-k-bench 4 \
  --soft-vram-cap-gib 25.0 \
  --output-json reports/t04_benchmark.json \
  --output-md reports/t04_benchmark.md
