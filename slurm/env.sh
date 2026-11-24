# Shared paths and settings; source from every script.
# Versions come from scratch.lock; paths can be overridden in the environment.

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$REPO/scratch.lock"
export MODEL MODEL_REVISION VLLM_IMAGE_DIGEST HF_HUB_VERSION NCCL_TESTS_VERSION NVHPC_MODULE SPEED_BENCH_REVISION

export PROJECT_SCRATCH=${PROJECT_SCRATCH:-/scratch/$USER/moe-dataflow}
export VLLM_IMAGE=docker://vllm/vllm-openai@$VLLM_IMAGE_DIGEST
# Digest in the file name: a new lock entry never reuses a stale image.
export SIF=$PROJECT_SCRATCH/images/vllm-${VLLM_IMAGE_DIGEST:7:12}.sif

export NCCL_TESTS=$PROJECT_SCRATCH/nccl-tests-$NCCL_TESTS_VERSION
# NCCL shipped in the image; nccl-tests links against a copy of it.
export IMAGE_NCCL=/usr/local/lib/python3.12/dist-packages/nvidia/nccl
export HF_HOME=$PROJECT_SCRATCH/hf
export APPTAINER_CACHEDIR=$PROJECT_SCRATCH/apptainer-cache
# Unpacking an image restores extended attributes, which GPFS /scratch refuses
# (unpriv.lsetxattr: invalid argument): unpack on the node-local disk.
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-/tmp/$USER-apptainer}

export SLURM_ACCOUNT=${SLURM_ACCOUNT:-cs471}
export SLURM_QOS=${SLURM_QOS:-cs471}
export SLURM_PARTITION=${SLURM_PARTITION:-h100}

# FlashInfer's JIT cache, one copy per node and job, on node-local /tmp. Ranks on
# different nodes building the same module into one shared directory race: the
# file lock FlashInfer takes does not hold across nodes on /home or /scratch, so a
# rank loads a half-written .so (job 5035120 hung) or the link fails (5035321).
# Seeded from the home cache on first use on each node; read inside the container.
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    export FLASHINFER_WORKSPACE_BASE=/tmp/$USER-flashinfer-$SLURM_JOB_ID
fi

# JIT_CACHE (set by serve.sbatch for COLD_CACHE and CACHE_FROM, the stall test): every
# compile and autotune cache in one directory on scratch instead of the defaults under
# $HOME, so a job can start with none of them, or with exactly those of an earlier job.
# FlashInfer's stays node-local (above) and is seeded from $JIT_CACHE/flashinfer.
if [[ -n ${JIT_CACHE:-} ]]; then
    export TRITON_CACHE_DIR=$JIT_CACHE/triton
    export VLLM_CACHE_ROOT=$JIT_CACHE/vllm
    export TORCHINDUCTOR_CACHE_DIR=$JIT_CACHE/inductor
    export DG_JIT_CACHE_DIR=$JIT_CACHE/deep_gemm
fi

seed_flashinfer_cache() {
    [[ -n ${FLASHINFER_WORKSPACE_BASE:-} ]] || return 0
    mkdir -p "$(dirname "$FLASHINFER_WORKSPACE_BASE")"
    # mkdir is atomic: only the first caller on this node copies.
    if mkdir "$FLASHINFER_WORKSPACE_BASE" 2>/dev/null; then
        mkdir -p "$FLASHINFER_WORKSPACE_BASE/.cache"
        cp -a "${JIT_CACHE:-$HOME/.cache}/flashinfer" "$FLASHINFER_WORKSPACE_BASE/.cache/" 2>/dev/null || true
        touch "$FLASHINFER_WORKSPACE_BASE/.seeded"
    fi
    for _ in $(seq 120); do [[ -e $FLASHINFER_WORKSPACE_BASE/.seeded ]] && return 0; sleep 1; done
}

# Run a command inside the vLLM container with GPUs and scratch mounted.
vllm_exec() {
    seed_flashinfer_cache
    apptainer exec --nv \
        --bind /scratch \
        --env HF_HOME=$HF_HOME,HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} \
        "$SIF" "$@"
}

# Which running jobs share this job's nodes. Partial-node jobs (4x2) share NICs
# with whatever else is on the node. Never fails the job.
log_node_sharing() {
    {
        echo "--- running jobs on these nodes at $(date -Is)"
        squeue --nodelist="$SLURM_JOB_NODELIST" --states=RUNNING --noheader --format='%i %u gpus=%b nodes=%N'
    } >> "$1" 2>&1 || true
}

# Record where a job ran. Inter-node bandwidth differs between runs on Kuma, so
# every result directory carries this. Never fails the job.
log_job_env() {
    local out=$1
    mkdir -p "$(dirname "$out")"
    {
        echo "job=$SLURM_JOB_ID name=$SLURM_JOB_NAME nodes=$SLURM_JOB_NODELIST gpus/node=$SLURM_GPUS_ON_NODE"
        echo "model=$MODEL@$MODEL_REVISION image=$VLLM_IMAGE_DIGEST"
        echo "--- switch topology"
        scontrol show topology
        echo "--- GPUs and InfiniBand ports per node"
        timeout 120 srun --overlap --label -N "$SLURM_NNODES" --ntasks-per-node=1 bash -c '
            hostname -s
            nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader
            ibstat | grep -E "^CA |State:|Rate:"'
    } >> "$out" 2>&1 || true
    log_node_sharing "$out"
}
