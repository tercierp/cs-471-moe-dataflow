#!/bin/bash
# Find an NCCL setting that gets past the cross-node hang, in minutes instead of
# the 30 a full serve job takes to fail. Same layout as TP8: 2 nodes x 4 GPUs.
#   sbatch slurm/nccl_probe.sbatch
#SBATCH --job-name=nccl-probe
#SBATCH --account=cs471
#SBATCH --qos=cs471
#SBATCH --partition=h100
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-cpu=5800M
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
export MASTER_ADDR=${NODES[0]}
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET

probe() {
    local name=$1; shift
    export MASTER_PORT=$((29600 + RANDOM % 100))
    export NCCL_DEBUG_FILE=$SLURM_SUBMIT_DIR/logs/nccl-probe-$SLURM_JOB_ID-$name.%h.%p.log
    echo "=== $name: ${*:-defaults} ==="
    if env "$@" timeout -k 10 180 srun --kill-on-bad-exit=1 bash -c '
        source "$SLURM_SUBMIT_DIR/slurm/env.sh"
        vllm_exec python3 "$SLURM_SUBMIT_DIR/slurm/nccl_probe.py"
    '; then
        echo "RESULT $name PASS"
    else
        echo "RESULT $name FAIL"
    fi
}

probe baseline
probe socket NCCL_NET=Socket
probe single-hca NCCL_IB_HCA==mlx5_2:1
probe no-gdr NCCL_NET_GDR_LEVEL=LOC
probe single-hca-no-gdr NCCL_IB_HCA==mlx5_2:1 NCCL_NET_GDR_LEVEL=LOC
