# Shared paths and settings; source from every script.
# Versions come from scratch.lock; paths can be overridden in the environment.

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$REPO/scratch.lock"
export MODEL MODEL_REVISION VLLM_IMAGE_DIGEST HF_HUB_VERSION

export PROJECT_SCRATCH=${PROJECT_SCRATCH:-/scratch/$USER/moe-dataflow}
export VLLM_IMAGE=docker://vllm/vllm-openai@$VLLM_IMAGE_DIGEST
# Digest in the file name: a new lock entry never reuses a stale image.
export SIF=$PROJECT_SCRATCH/images/vllm-${VLLM_IMAGE_DIGEST:7:12}.sif

export HF_HOME=$PROJECT_SCRATCH/hf
export APPTAINER_CACHEDIR=$PROJECT_SCRATCH/apptainer-cache
export APPTAINER_TMPDIR=$PROJECT_SCRATCH/apptainer-tmp

export SLURM_ACCOUNT=${SLURM_ACCOUNT:-cs471}
export SLURM_QOS=${SLURM_QOS:-cs471}
export SLURM_PARTITION=${SLURM_PARTITION:-h100}

# Run a command inside the vLLM container with GPUs and scratch mounted.
vllm_exec() {
    apptainer exec --nv \
        --bind /scratch \
        --env HF_HOME=$HF_HOME,HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} \
        "$SIF" "$@"
}
