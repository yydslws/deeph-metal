#!/usr/bin/env bash
#SBATCH --job-name=dhm_t09_hive_replay
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --chdir=/share/lws/projects/deeph-metal
#SBATCH --output=/share/lws/projects/deeph-metal/runs/t09_hive_replay_%j.out
#SBATCH --error=/share/lws/projects/deeph-metal/runs/t09_hive_replay_%j.err

set -euo pipefail
hostname
nvidia-smi --query-gpu=index,uuid,name,memory.free --format=csv,noheader || exit 86

export PYTHONPATH=/share/lws/projects/deeph-metal/src
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export XLA_PYTHON_CLIENT_PREALLOCATE=false

/share/lws/environments/deeph/bin/python /share/lws/projects/deeph-metal/tools/run_t09_hive_replay.py   --hive-ckpt /share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_hive_loop/best.ckpt   --direct-ckpt /share/lws/projects/deeph-metal/runs/p1_jax/T08/T08_direct_base/best.ckpt   --data-dir /small_file/home/deeph/data/MP-60k/dft   --split-json /share/lws/projects/deeph-metal/manifests/mp12k_metals/split.json   --manifest-csv /share/lws/projects/deeph-metal/manifests/mp12k_metals/manifest.csv   --domain-name mp12k_metals   --roles router_dev,calibration   --max-structures 24   --hive-k 1,2,4,8,16   --prefix-grid 8   --prefix-lens 1,2,4,8   --kmesh 4 4 4   --probe-kmesh 2 2 2   --smearing-eV 0.05   --window-eV 0.25   --tolerance-meV 10.0   --output-dir /share/lws/projects/deeph-metal/runs/t09_hive_replay   --out-csv /share/lws/projects/deeph-metal/reports/t09_results.csv   --out-md /share/lws/projects/deeph-metal/reports/t09_hive_replay.md   --out-json /share/lws/projects/deeph-metal/reports/t09_hive_replay.json
