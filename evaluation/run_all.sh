#!/usr/bin/env bash
# The whole study for ONE condition, in one command: clean, then (single only) the corruption-effect
# diagnostic, then the Task 9 language settings, then the Task 8 image corruptions on the main camera,
# the wrist camera and both. Each step is resumable, so if anything stops just rerun the same command.
#
# usage: bash evaluation/run_all.sh <condition> <step> <checkpoint> [<checkpoint> ...]
#   e.g. bash evaluation/run_all.sh single1 80000 ~/checkpoints/SEED_0
#        bash evaluation/run_all.sh single5 80000 ~/checkpoints/SEED_0
#        bash evaluation/run_all.sh ensemble 80000 M0 M1 M2 M3 M4
# optional environment variables (same meaning as in run_corruptions.sh / run_language.sh):
#   SHARDS=3  OUT_DIR=outputs/eval_ensemble  DRY_RUN=1
#   SEVERITIES="2 4"            which severities to run
#   CAMERAS="main wrist both"   which cameras to corrupt
#   SKIP="clean diagnostic language corruptions"   steps to skip (any of those four words)
# The diagnostic (check_corruption_effect.py, about 2 minutes) only runs for single1 and uses the first
# checkpoint; its output goes to logs/corruption_effect_<step>.log.
# A failing step prints a warning and the chain moves on, so read the final summary lines.
set -u
set -o pipefail
if [ $# -lt 3 ]; then sed -n '2,17p' "$0"; exit 1; fi
COND="$1"; STEP="$2"; shift 2
CKPTS=("$@")
SHARDS="${SHARDS:-3}"
OUT_DIR="${OUT_DIR:-outputs/eval_ensemble}"
SEVERITIES="${SEVERITIES:-2 4}"
SKIP="${SKIP:-}"
export SHARDS OUT_DIR
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
skip() { case " $SKIP " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
say() { echo; echo "[$(date '+%F %T')] ===== $* ====="; }

if ! skip clean; then
  say "$COND clean"
  pids=()
  for ((i = 0; i < SHARDS; i++)); do
    cmd=(python evaluation/eval_ensemble.py --condition "$COND" --checkpoints "${CKPTS[@]}" --step "$STEP"
         --shard "$i/$SHARDS" --out-dir "$OUT_DIR")
    if [ -n "${DRY_RUN:-}" ]; then echo "  ${cmd[*]}"; continue; fi
    "${cmd[@]}" > "logs/${COND}_clean_$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]+"${pids[@]}"}"; do wait "$p" || echo "WARNING: a clean shard exited with an error; see logs/${COND}_clean_*.log"; done
fi

if [ "$COND" = "single1" ] && ! skip diagnostic; then
  say "corruption-effect diagnostic"
  cmd=(python evaluation/check_corruption_effect.py --checkpoint "${CKPTS[0]}" --step "$STEP" --task 7 --states 10)
  if [ -n "${DRY_RUN:-}" ]; then echo "  ${cmd[*]}"; else "${cmd[@]}" 2>&1 | tee "logs/corruption_effect_${STEP}.log" || echo "WARNING: diagnostic failed"; fi
fi

if ! skip language; then
  say "$COND language settings"
  bash evaluation/run_language.sh "$COND" "$STEP" "${CKPTS[@]}"
fi

if ! skip corruptions; then
  say "$COND image corruptions (severities: $SEVERITIES)"
  bash evaluation/run_corruptions.sh "$COND" "$STEP" "$SEVERITIES" "${CKPTS[@]}"
fi

say "all steps done. Episode files per setting:"
if [ -d "$OUT_DIR" ]; then
  for d in "$OUT_DIR"/*/*/; do [ -d "$d" ] && echo "$(ls "$d" | grep -c '\.json$')  $d"; done | sort -k2
fi
