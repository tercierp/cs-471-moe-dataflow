#!/bin/bash
# T7: 64 MiB all-reduce back to back, after a GEMM, and after an idle spin (benchmarks/ar_interleave.py).
#   sbatch --nodes=4 --ntasks-per-node=2 --gres=gpu:2 slurm/ar_interleave.sbatch    # 4x2
#   sbatch slurm/ar_interleave.sbatch                                                # 2x4
# Results: results/nccl/<job>-<nodes>x<gpus>-interleave.jsonl
#
# T7, LAUNCH_TEST=1: the probe in both process layouts, one after the other on
# the same nodes: one task per GPU (as above and in nccl-tests), then one task per node that
# spawns one process per GPU (as vLLM starts its workers, with the server's srun options).
# Each prints the cores every rank may use; NCCL logs its CPU affinity, rings and NICs.
# Results: results/nccl/<job>-<nodes>x<gpus>-launch.jsonl and -launch-nccl/{task,spawn}/,
# named apart so that the T7 probe summary (analysis/repeat_stats.py) leaves them out.
#SBATCH --job-name=ar-interleave
#SBATCH --account=cs471
#SBATCH --qos=cs471
#SBATCH --partition=h100
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-cpu=5800M
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
OUT=$SLURM_SUBMIT_DIR/results/nccl/$SLURM_JOB_ID-${SLURM_NNODES}x$SLURM_GPUS_ON_NODE-interleave.jsonl
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1) MASTER_PORT=29511
export VLLM_ALLREDUCE_USE_SYMM_MEM=0 NCCL_DEBUG=WARN
if [[ -n ${LAUNCH_TEST:-} ]]; then
    OUT=${OUT%-interleave.jsonl}-launch.jsonl
    export VLLM_ALLREDUCE_USE_FLASHINFER=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
    log_job_env "${OUT%.jsonl}.env.txt"
    : > "$OUT"
    port=29511
    # LAUNCH_ORDER: the layouts and their order, e.g. "spawn_pinned spawn task" (default "task spawn").
    for launch in ${LAUNCH_ORDER:-task spawn}; do
        mkdir -p "${OUT%.jsonl}-nccl/$launch"
        export NCCL_DEBUG_FILE=${OUT%.jsonl}-nccl/$launch/%h-%p.log MASTER_PORT=$((port++)) LAUNCH=$launch
        if [[ $launch == task ]]; then step=(); else step=(--ntasks="$SLURM_NNODES" --ntasks-per-node=1); fi
        srun --kill-on-bad-exit=1 "${step[@]}" bash -c 'source "$SLURM_SUBMIT_DIR/slurm/env.sh"
            vllm_exec python3 "$SLURM_SUBMIT_DIR/benchmarks/ar_interleave.py" --launch "$LAUNCH"' >> "$OUT"
    done
    cat "$OUT"
    log_node_sharing "${OUT%.jsonl}.env.txt"
    exit 0
fi
log_job_env "${OUT%.jsonl}.env.txt"
srun --kill-on-bad-exit=1 bash -c 'source "$SLURM_SUBMIT_DIR/slurm/env.sh"
    vllm_exec python3 "$SLURM_SUBMIT_DIR/benchmarks/ar_interleave.py"' > "$OUT"
cat "$OUT"
log_node_sharing "${OUT%.jsonl}.env.txt"
