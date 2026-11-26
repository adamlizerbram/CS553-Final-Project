#!/usr/bin/env bash
# Run one condition over the Task 8 image-corruption settings, one setting at a time,
# with $SHARDS parallel processes per setting. Safe to stop and rerun: finished episodes are skipped.
#
# usage: bash evaluation/run_corruptions.sh <condition> <step> "<severities>" <checkpoint> [<checkpoint> ...]
#   e.g. bash evaluation/run_corruptions.sh single1 80000 "2 4" ~/checkpoints/SEED_0
#        bash evaluation/run_corruptions.sh single5 80000 "2"   ~/checkpoints/SEED_0
#        bash evaluation/run_corruptions.sh ensemble 80000 "2 4" M0 M1 M2 M3 M4
# optional environment variables:
#   SHARDS=3                    parallel processes per setting (3 is the most this PC should run)
#   CORRUPTIONS="motion_blur"   subset of: gaussian_noise motion_blur jpeg_compression occlusion
#   OUT_DIR=outputs/eval_ensemble
#   DRY_RUN=1                   print the commands instead of running them
# Severity is the OUTER loop, so every severity-2 setting finishes before any severity-4 one starts.
# Run it inside tmux, in the activated octo env, with the rendering variables set (start_octo does both).
set -u
if [ $# -lt 4 ]; then sed -n '2,17p' "$0"; exit 1; fi
COND="$1"; STEP="$2"; SEVS="$3"; shift 3
CKPTS=("$@")
SHARDS="${SHARDS:-3}"
CORRS="${CORRUPTIONS:-gaussian_noise motion_blur jpeg_compression occlusion}"
OUT_DIR="${OUT_DIR:-outputs/eval_ensemble}"
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs

for sev in $SEVS; do
  for corr in $CORRS; do
    echo "[$(date '+%F %T')] $COND  $corr  severity $sev"
    pids=()
    for ((i = 0; i < SHARDS; i++)); do
      cmd=(python evaluation/eval_ensemble.py --condition "$COND" --checkpoints "${CKPTS[@]}" --step "$STEP"
           --corruption "$corr" --severity "$sev" --shard "$i/$SHARDS" --out-dir "$OUT_DIR")
      if [ -n "${DRY_RUN:-}" ]; then echo "  ${cmd[*]}"; continue; fi
      "${cmd[@]}" > "logs/${COND}_${corr}_sev${sev}_$i.log" 2>&1 &
      pids+=($!)
    done
    if [ ${#pids[@]} -gt 0 ]; then
      for p in "${pids[@]}"; do wait "$p" || echo "WARNING: a shard exited with an error; see logs/${COND}_${corr}_sev${sev}_*.log"; done
    fi
  done
done
echo "[$(date '+%F %T')] finished"
