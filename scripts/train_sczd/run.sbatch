#!/usr/bin/env bash
#SBATCH --job-name=mv2
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
# In metal-v2/: sbatch --array=0-7 --job-name=mv2_w1 code/scripts/train_sczd/run.sbatch code/scripts/colab_a100/wave1.txt
# Same list as on Colab (PACK NAME arguments), one run per task. /data is a network file system, so the k cache is copied to the node disk first.
set -uo pipefail
L=/data/run01/sczd420/work/LiWensheng; R=$L/metal-v2; cd "$R" || exit 1; mkdir -p logs runs
export DEEPHE3_PATH=$L/envs/DeepH-E3 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_ON_NODE:-4}; PY=$L/envs/e3/bin/python
read -r P NAME ARGS < <(grep -vE '^ *(#|$)' "$1" | sed -n "$((${SLURM_ARRAY_TASK_ID:-0}+1))p"); T=$(mktemp -d "/tmp/mv2_${SLURM_JOB_ID:-x}_XXXX"); trap 'rm -rf -- "${T:?}"' EXIT
echo "$(hostname) $NAME $ARGS"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h "$T" | tail -1
if [ "$NAME" = cache ]; then for i in 0 1 2; do "$PY" -W ignore code/scripts/build_kcache.py "packs/$P/train.pt" "$T/kc" --length 28 --shard $i/3 & J[$i]=$!; done; for i in 0 1 2; do wait "${J[$i]}" || exit 1; done; mkdir -p kcache && tar -cf "kcache/$P.tmp" -C "$T/kc" . && mv "kcache/$P.tmp" "kcache/$P.tar"; exit; fi
if [ "$NAME" = eval ]; then "$PY" -W ignore code/scripts/evaluate.py "packs/$P/test.pt" "eval/$P" --ckpt runs/"$P"_*/last.pt $ARGS; exit; fi
case "$ARGS" in *"--arm L0"*) ;; *) mkdir "$T/kc"; t=$(date +%s); tar -xf "kcache/$P.tar" -C "$T/kc" || exit 1; echo "cache copied in $(( $(date +%s)-t )) s";; esac
"$PY" -W ignore code/scripts/train_sczd/train.py --pack "packs/$P" --cache "$T/kc" --out "runs/$NAME" $ARGS
