#!/usr/bin/env bash
# Run one condition over the Task 9 language settings (paraphrase, typo, empty), one setting at a time,
# with $SHARDS parallel processes each. Safe to stop and rerun: finished episodes are skipped.
#
# usage: bash evaluation/run_language.sh <condition> <step> <checkpoint> [<checkpoint> ...]
#   e.g. bash evaluation/run_language.sh single1 80000 ~/checkpoints/SEED_0
#        bash evaluation/run_language.sh ensemble 80000 M0 M1 M2 M3 M4
# optional environment variables:
#   SHARDS=3                       parallel processes per setting
#   SETTINGS="empty typo"          subset/order of: paraphrase typo empty
#   OUT_DIR=outputs/eval_ensemble
#   DRY_RUN=1                      print the commands instead of running them
# paraphrase and typo read the frozen files evaluation/instructions/{paraphrases,typos}.json.
# Run it inside tmux, in the activated octo env, with the rendering variables set (start_octo does both).
set -u
if [ $# -lt 3 ]; then sed -n '2,15p' "$0"; exit 1; fi
COND="$1"; STEP="$2"; shift 2
CKPTS=("$@")
SHARDS="${SHARDS:-3}"
SETTINGS="${SETTINGS:-paraphrase typo empty}"
OUT_DIR="${OUT_DIR:-outputs/eval_ensemble}"
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs

for setting in $SETTINGS; do
  case "$setting" in
    paraphrase) extra=(--instruction-setting paraphrase --instructions-file evaluation/instructions/paraphrases.json) ;;
    typo)       extra=(--instruction-setting typo --instructions-file evaluation/instructions/typos.json) ;;
    empty)      extra=(--instruction-setting empty) ;;
    *) echo "unknown setting: $setting"; exit 1 ;;
  esac
  echo "[$(date '+%F %T')] $COND  $setting"
  pids=()
  for ((i = 0; i < SHARDS; i++)); do
    cmd=(python evaluation/eval_ensemble.py --condition "$COND" --checkpoints "${CKPTS[@]}" --step "$STEP"
         "${extra[@]}" --shard "$i/$SHARDS" --out-dir "$OUT_DIR")
    if [ -n "${DRY_RUN:-}" ]; then echo "  ${cmd[*]}"; continue; fi
    "${cmd[@]}" > "logs/${COND}_${setting}_$i.log" 2>&1 &
    pids+=($!)
  done
  if [ ${#pids[@]} -gt 0 ]; then
    for p in "${pids[@]}"; do wait "$p" || echo "WARNING: a shard exited with an error; see logs/${COND}_${setting}_*.log"; done
  fi
done
echo "[$(date '+%F %T')] finished"
