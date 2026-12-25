#!/usr/bin/env bash
#SBATCH --job-name=mv2
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
# In metal-v2/: sbatch --array=0-6 --job-name=mv2_c1 code/scripts/train_sczd/run.sbatch code/projects/occupation-loss/jobs/c1.txt
# Same list as on Colab (PACK NAME arguments), one run per task; the line "PACK eval arguments" evaluates all runs named PACK_* on the test set.
# The k cache is built on the node disk in every job: about 10 min for 500 structures, faster than copying it over the network file system.
set -uo pipefail
L=/data/run01/sczd420/work/LiWensheng; R=$L/metal-v2; cd "$R" || exit 1; mkdir -p logs runs
export DEEPHE3_PATH=$L/envs/DeepH-E3 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1; n=${SLURM_CPUS_ON_NODE:-8}; PY=$L/envs/e3/bin/python
read -r P NAME ARGS < <(grep -vE '^ *(#|$)' "$1" | sed -n "$((${SLURM_ARRAY_TASK_ID:-0}+1))p"); T=$(mktemp -d "/tmp/mv2_${SLURM_JOB_ID:-x}_XXXX"); trap 'rm -rf -- "${T:?}"' EXIT
echo "$(hostname) $NAME $ARGS"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h "$T" | tail -1
if [ "$NAME" = eval ]; then OMP_NUM_THREADS=$n "$PY" -W ignore code/scripts/evaluate.py "packs/$P/test.pt" "eval/$P" --ckpt runs/"$P"_*/last.pt $ARGS; exit; fi
case "$ARGS" in *"--arm L0"*) ;; *)  # one thread per process: 3 x 8 threads on 8 cores were 20 times slower
  t=$(date +%s); for ((i=0; i<n; i++)); do OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$PY" -W ignore code/scripts/build_kcache.py "packs/$P/train.pt" "$T/kc" --length 28 --shard $i/$n > "$T/$i.log" & J[$i]=$!; done
  for i in "${!J[@]}"; do wait "${J[$i]}" || { tail -3 "$T/$i.log"; exit 1; }; done; echo "k cache $(du -sh "$T/kc" | cut -f1) in $(( $(date +%s)-t )) s";;
esac
OMP_NUM_THREADS=$n "$PY" -W ignore code/scripts/train_sczd/train.py --pack "packs/$P" --cache "$T/kc" --out "runs/$NAME" $ARGS
