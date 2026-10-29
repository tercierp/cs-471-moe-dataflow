#!/bin/bash
# Refresh access/modification times of everything under /scratch/$USER so old
# files (weights, image) are not picked up by scratch cleanup.
#   bash slurm/touch_scratch.sh            # touch everything
#   bash slurm/touch_scratch.sh --dry-run  # only count what would be touched
set -euo pipefail

ROOT=$(realpath "/scratch/$USER")
[[ $ROOT == /scratch/$USER && -d $ROOT && -O $ROOT ]] || { echo "refusing: $ROOT is not your scratch"; exit 1; }

if [[ ${1:-} == --dry-run ]]; then
    echo "$(find "$ROOT" -xdev -user "$USER" | wc -l) entries under $ROOT would be touched"
    exit 0
fi

# -xdev: stay on the scratch filesystem; -h: touch symlinks themselves, never their targets.
find "$ROOT" -xdev -user "$USER" -print0 | xargs -0 -r touch -h -c
echo "touched $(find "$ROOT" -xdev -user "$USER" | wc -l) entries under $ROOT at $(date -Is)"
