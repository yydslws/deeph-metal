#!/usr/bin/env bash
#SBATCH --job-name=scr_full
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=06:30:00
#SBATCH --output=logs/%x_%A_%a.out
# In metal-screening/ on sczd: sbatch --array=0-3 lanes.sbatch a_full.txt
# The account may hold 20 submitted jobs in total, so 13 runs do not fit as 13 tasks. Every lane takes the next run of the list that no lane has claimed;
# the lane that finishes the last run also does the evaluation (last line of the list). To redo a run: rmdir lanes/LIST/<index>.claim, submit again (training resumes from last.pt).
set -uo pipefail
cd /data/run01/sczd420/work/LiWensheng/metal-screening || exit 1
LIST=$1; S=lanes/$(basename "$LIST" .txt); mkdir -p "$S" logs; N=$(grep -cvE '^ *(#|$)' "$LIST"); one() { SLURM_ARRAY_TASK_ID=$1 bash code/scripts/train_sczd/run.sbatch "$LIST"; }
for ((i=0; i<N-1; i++)); do
  mkdir "$S/$i.claim" 2>/dev/null || continue
  echo "=== $i start $(date '+%F %T')"; one "$i"; r=$?; echo "=== $i exit $r $(date '+%F %T')"; [ $r = 0 ] && touch "$S/$i.done"
done
[ "$(ls "$S" | grep -c '\.done$')" = $((N-1)) ] && mkdir "$S/eval.claim" 2>/dev/null && { one $((N-1)) && touch "$S/eval.done"; echo "=== eval $(date '+%F %T')"; }
exit 0
