#!/usr/bin/env bash
# Downloads LIBERO-Goal (OpenVLA's preprocessed RLDS version, about 1.8 GB) for training.
# From the repo root, inside the octo env:
#   bash data/download_libero.sh                         # into data/libero_rlds/
#   bash data/download_libero.sh /data2/<you>/libero_rlds # elsewhere, linked to data/libero_rlds
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."  # run from the repo root wherever this is called from

REPO=openvla/modified_libero_rlds
REVISION=6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551  # pinned so everyone gets identical data
SUITE=libero_goal_no_noops
LINK=data/libero_rlds
DEST="${1:-$LINK}"

hf download "$REPO" \
    --repo-type dataset \
    --revision "$REVISION" \
    --include "$SUITE/*" \
    --local-dir "$DEST"

# If downloaded elsewhere, link it into data/ so code always finds it at the same path
if [ "$DEST" != "$LINK" ]; then
    ln -sfn "$(realpath "$DEST")" "$LINK"
fi

NUM_FILES=$(ls "$LINK/$SUITE/1.0.0/"*.tfrecord-* | wc -l)
if [ "$NUM_FILES" -eq 16 ]; then
    echo "[PASS] $SUITE ready in $LINK ($NUM_FILES TFRecord files)"
else
    echo "[FAIL] expected 16 TFRecord files in $LINK/$SUITE/1.0.0, found $NUM_FILES"
    exit 1
fi
