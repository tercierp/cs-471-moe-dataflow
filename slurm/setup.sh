#!/bin/bash
# Build scratch from scratch.lock: the pinned vLLM image and model revision.
# Safe to rerun; finished steps are skipped and downloads resume.
#   bash slurm/setup.sh [image|weights|verify|all]
# On a login node the image step submits slurm/build_image.sbatch, because
# compressing the image there takes hours; the weights download runs here.
set -euo pipefail
source "$(dirname "$0")/env.sh"

step=${1:-all}
mkdir -p "$PROJECT_SCRATCH"/{images,hf,apptainer-cache,apptainer-tmp}

# Pinned hf CLI in a venv on scratch; 1.8.0 is the newest for the login
# node's system Python 3.9.
HF=$PROJECT_SCRATCH/venv/bin/hf
if [[ $step != image && ! -x $HF ]]; then
    /usr/bin/python3 -m venv "$PROJECT_SCRATCH/venv"
    "$PROJECT_SCRATCH/venv/bin/pip" install -q "huggingface_hub==$HF_HUB_VERSION"
fi

if [[ $step == image || $step == all ]]; then
    if [[ -f $SIF ]]; then
        echo "image exists: $SIF"
    elif [[ -z ${SLURM_JOB_ID:-} ]]; then
        sbatch --chdir="$REPO" "$REPO/slurm/build_image.sbatch"
    else
        apptainer build --mksquashfs-args "-processors ${SLURM_CPUS_PER_TASK:-4}" "$SIF" "$VLLM_IMAGE"
    fi
fi

if [[ $step == weights || $step == all ]]; then
    "$HF" download "$MODEL" --revision "$MODEL_REVISION" --max-workers 16
fi

if [[ $step == verify || $step == all ]]; then
    "$HF" cache verify "$MODEL" --revision "$MODEL_REVISION"
    echo "weights match scratch.lock ($MODEL_REVISION)"
    if [[ -f $SIF ]]; then
        echo "image present: $SIF"
    else
        echo "image not built yet: check squeue -u $USER for build-image"
    fi
fi
