#!/bin/bash
# bash code/scripts/colab_a100/run.sh code/projects/<project>/jobs/<list>.txt [/content/drive/MyDrive/deeph_v2_runs]   (one line of the list: PACK NAME train.py-arguments)
# Random access stays on the instance disk: packs and k caches (20-33 GB per set). Checkpoints, logs and tables go to the mounted Drive.
# After a disconnect: unpack the bundle, run the same command. Finished runs are skipped, the interrupted one resumes from last.pt.
set -uo pipefail
HERE=$(cd "$(dirname "$0")/../../.." && pwd); LIST=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); OUT=${2:-/content/drive/MyDrive/deeph_v2_runs}; KC=${KCACHE:-/content/kcache}; cd "$HERE" || exit 1
case "$OUT" in /content/drive/*) [ -d /content/drive/MyDrive ] || { echo "Drive is not mounted"; exit 1; };; esac
if [ -z "${PY:-}" ]; then  # own environment: e3nn 0.5.1 does not import under the newest PyTorch
  PY=$HERE/env/bin/python; [ -x "$PY" ] || { pip -q install uv; uv venv -q --python 3.11 env; uv pip install -q --python "$PY" torch==2.4.1 numpy scipy h5py e3nn==0.5.1; }
fi
export DEEPHE3_PATH=$HERE/DeepH-E3 PYTHONUNBUFFERED=1; mkdir -p "$OUT" "$KC"; "$PY" -c "import torch; print(torch.__version__, torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu')"; df -h "$KC" | tail -1; free -g 2>/dev/null | sed -n 2p
grep -vE '^ *(#|$)' "$LIST" | while read -r P NAME ARGS; do
  [ -f "$OUT/$NAME/done" ] && { echo "$NAME finished"; continue; }
  case "$ARGS" in *"--arm L0"*) ;; *) n=$(nproc); for ((i=0; i<n; i++)); do OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$PY" -W ignore code/scripts/build_kcache.py "packs/$P/train.pt" "$KC/$P" --length "${LENGTH:-28}" --shard $i/$n > "$KC/$P.$i.log" 2>&1 < /dev/null & done; wait; du -sh "$KC/$P";; esac
  echo "$(date +%T) $NAME: $ARGS"; "$PY" -W ignore code/scripts/train_sczd/train.py --pack "packs/$P" --cache "$KC/$P" --out "$OUT/$NAME" $ARGS < /dev/null 2>&1 | tee -a "$OUT/$NAME.log" | grep --line-buffered -vE '^step .*[13579]00 '
done
if [ -f packs/A/test.pt ]; then  # site-potential profiles of the long cells, no diagonalisation
  C=$(grep -E '^A ' "$LIST" | awk '{print $2}' | while read -r n; do [ -f "$OUT/$n/done" ] && echo "$OUT/$n/last.pt"; done); [ -z "$C" ] || "$PY" -W ignore code/scripts/evaluate.py packs/A/test.pt "$OUT/A_test_potential" --no-bands --ckpt $C
fi
