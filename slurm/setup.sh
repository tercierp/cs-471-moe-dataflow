#!/bin/bash
# Build scratch from scratch.lock: the pinned vLLM image and model revision.
# Safe to rerun; finished steps are skipped and downloads resume.
#   bash slurm/setup.sh [image|weights|nccl|verify|all]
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

# nccl-tests against the image's NCCL, so the communication baseline measures
# the library vLLM uses. nvhpc provides nvcc and the MPI for multi-node runs.
if [[ $step == nccl || $step == all ]]; then
    if [[ -x $NCCL_TESTS/build/all_reduce_perf ]]; then
        echo "nccl-tests exists: $NCCL_TESTS"
    elif [[ ! -f $SIF ]]; then
        echo "nccl-tests needs the image: rerun 'bash slurm/setup.sh nccl' once it is built"
    else
        nccl=$NCCL_TESTS/image-nccl
        rm -rf "$NCCL_TESTS"
        git -c advice.detachedHead=false clone -q --depth 1 --branch "$NCCL_TESTS_VERSION" https://github.com/NVIDIA/nccl-tests.git "$NCCL_TESTS"
        mkdir -p "$nccl"/{include,lib}
        apptainer exec --bind /scratch "$SIF" sh -c "cp -r $IMAGE_NCCL/include/. '$nccl/include/' && cp $IMAGE_NCCL/lib/libnccl.so.2 '$nccl/lib/'"
        ln -s libnccl.so.2 "$nccl/lib/libnccl.so"
        module load "$NVHPC_MODULE"
        # nvhpc sets CC/CXX to nvc/nvc++; nvcc needs the system g++ as host compiler.
        env -u CC -u CXX make -C "$NCCL_TESTS" -j 16 MPI=1 MPI_HOME="$OPAL_PREFIX" \
            CUDA_HOME="$NVHPC_ROOT/Linux_x86_64/24.7/cuda/12.5" NCCL_HOME="$nccl" \
            NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"
    fi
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
