#!/usr/bin/env bash
# Run one condition over the Task 8 image-corruption settings, one setting at a time,
# with $SHARDS parallel processes per setting. Safe to stop and rerun: finished episodes are skipped.
#
# usage: bash evaluation/run_corruptions.sh <condition> <step> "<severities>" <checkpoint> [<checkpoint> ...]
#   e.g. bash evaluation/run_corruptions.sh single1 80000 "2 4" ~/checkpoints/SEED_0
#        bash evaluation/run_corruptions.sh single5 80000 "2"   ~/checkpoints/SEED_0
#        bash evaluation/run_corruptions.sh ensemble 80000 "2 4" M0 M1 M2 M3 M4
# optional environment variables:
#   SHARDS=3                    parallel processes per setting (3 is the most a 12-core PC should run)
#   CAMERAS="main wrist both"   which camera(s) to corrupt; any subset/order of: main wrist both
#   CORRUPTIONS="motion_blur"   subset of: gaussian_noise motion_blur jpeg_compression occlusion
#   OUT_DIR=outputs/eval_ensemble
#   DRY_RUN=1                   print the commands instead of running them
# Full set = 3 cameras x 4 corruptions x the severities you pass (24 settings for "2 4").
# Order: severity is the OUTERMOST loop (all severity-2 settings finish before any severity-4 one starts),
# then camera, then corruption, so a partial run still gives a complete severity-2 comparison.
# Run it inside tmux, in the activated octo env, with the rendering variables set (start_octo does both).
set -u
if [ $# -lt 4 ]; then sed -n '2,19p' "$0"; exit 1; fi
COND="$1"; STEP="$2"; SEVS="$3"; shift 3
CKPTS=("$@")
SHARDS="${SHARDS:-3}"
CAMS="${CAMERAS:-main wrist both}"
CORRS="${CORRUPTIONS:-gaussian_noise motion_blur jpeg_compression occlusion}"
OUT_DIR="${OUT_DIR:-outputs/eval_ensemble}"
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs

for sev in $SEVS; do
  for cam in $CAMS; do
    for corr in $CORRS; do
      echo "[$(date '+%F %T')] $COND  camera=$cam  $corr  severity $sev"
      pids=()
      for ((i = 0; i < SHARDS; i++)); do
        cmd=(python evaluation/eval_ensemble.py --condition "$COND" --checkpoints "${CKPTS[@]}" --step "$STEP"
             --corruption "$corr" --severity "$sev" --camera "$cam" --shard "$i/$SHARDS" --out-dir "$OUT_DIR")
        if [ -n "${DRY_RUN:-}" ]; then echo "  ${cmd[*]}"; continue; fi
        "${cmd[@]}" > "logs/${COND}_${cam}_${corr}_sev${sev}_$i.log" 2>&1 &
        pids+=($!)
      done
      if [ ${#pids[@]} -gt 0 ]; then
        for p in "${pids[@]}"; do wait "$p" || echo "WARNING: a shard exited with an error; see logs/${COND}_${cam}_${corr}_sev${sev}_*.log"; done
      fi
    done
  done
done
echo "[$(date '+%F %T')] finished"
