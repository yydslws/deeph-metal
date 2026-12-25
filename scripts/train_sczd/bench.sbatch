#!/usr/bin/env bash
#SBATCH --job-name=mv2_bench
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
# In metal-v2/: sbatch code/scripts/train_sczd/bench.sbatch LIST . Seconds per step of every run in LIST (one pack), one after another on one node, every 8th training structure, 60 s each. The medians go into the lists as --step-time.
set -uo pipefail
L=/data/run01/sczd420/work/LiWensheng; cd "$L/metal-v2" || exit 1
export DEEPHE3_PATH=$L/envs/DeepH-E3 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; PY=$L/envs/e3/bin/python; T=$(mktemp -d "/tmp/mv2_${SLURM_JOB_ID:-x}_XXXX"); trap 'rm -rf -- "${T:?}"' EXIT; hostname
P=$(grep -vE '^ *(#|$)' "$1" | head -1 | cut -d' ' -f1); mkdir -p "$T/p"
"$PY" -c "import sys, torch; s = torch.load('packs/$P/train.pt', weights_only=False)[::8]; torch.save(s, '$T/p/train.pt'); torch.save(s[:1], '$T/p/val.pt')"
for i in 0 1 2 3 4 5 6 7; do OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$PY" -W ignore code/scripts/build_kcache.py "$T/p/train.pt" "$T/kc" --length 28 --shard $i/8 > /dev/null & done; wait
while read -r _ NAME ARGS; do echo "$NAME $(OMP_NUM_THREADS=8 "$PY" -W ignore code/scripts/train_sczd/train.py --pack "$T/p" --cache "$T/kc" --out "$T/$NAME" $ARGS --seconds 1e6 --wall 60 < /dev/null | grep median)"; done < <(grep -vE '^ *(#|$)' "$1")
