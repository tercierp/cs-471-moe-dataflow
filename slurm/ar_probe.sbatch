#!/bin/bash
# T7: why 64 MiB all-reduces on 4x2 run 18-30% slower inside the server than in nccl-tests.
# nccl-tests all_reduce (1-128 MiB, BF16) on the server's 8 GPUs under each condition:
#   default            the clean baseline again, with NCCL's tuning log (algorithm, protocol, channels)
#   ring / tree        NCCL_ALGO forced, as in the serve runs of T7
#   ch8                NCCL_MIN_NCHANNELS=8 (the server's communicators use 2 channels)
#   cpu4 ... cpu32     4, 8, 16 or 32 busy loops per node (32 = the job's cores): GPUs reach the
#                      NICs through host memory (no GPUDirect RDMA), so NCCL's CPU proxy threads
#                      move every byte, and vLLM keeps several cores busy launching kernels.
#                      cores.txt lists the cores the test ranks and the loops may run on, and
#                      cpu-/threads-/procs-<node>.csv the load during the job (windows.csv: when
#                      each condition ran; analysis/cpu_load.py)
#   gemm               a BF16 GEMM loop on every GPU at the same time
#   sbatch --nodes=4 --ntasks-per-node=2 --gres=gpu:2 slurm/ar_probe.sbatch
# Results: results/nccl/<job>-4x2-t7/all_reduce-<condition>.txt (+ nccl-<condition>-*.log).
#SBATCH --job-name=ar-probe
#SBATCH --account=cs471
#SBATCH --qos=cs471
#SBATCH --partition=h100
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-cpu=5800M
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
module load "$NVHPC_MODULE"

GPN=$SLURM_GPUS_ON_NODE
OUT=$SLURM_SUBMIT_DIR/results/nccl/$SLURM_JOB_ID-${SLURM_NNODES}x$GPN-t7
mkdir -p "$OUT"
BUILD=$NCCL_TESTS/build
TESTS_LIBS=$NCCL_TESTS/image-nccl/lib:$NVHPC_ROOT/Linux_x86_64/24.7/cuda/12.5/lib64:${LD_LIBRARY_PATH:-}
export NCCL_NET_PLUGIN=none
log_job_env "$OUT/env.txt"

LAUNCH=(srun --mpi=pmix -N "$SLURM_NNODES" --ntasks-per-node "$GPN")
if ! LD_LIBRARY_PATH=$TESTS_LIBS timeout 120 srun --mpi=pmix -N1 -n2 "$BUILD/all_reduce_perf" -b 8 -e 8 -g 1 >/dev/null 2>&1; then
    echo "srun --mpi=pmix failed, using mpirun"
    LAUNCH=(mpirun --bind-to none -x LD_LIBRARY_PATH -x NCCL_ALGO -x NCCL_MIN_NCHANNELS -x NCCL_DEBUG
            -x NCCL_DEBUG_SUBSYS -x NCCL_DEBUG_FILE -x NCCL_NET_PLUGIN -x NCCL_SET_THREAD_NAME -np $((SLURM_NNODES * GPN))
            --map-by "ppr:$GPN:node")
fi

# One all_reduce_perf run; extra arguments are NAME=VALUE environment settings.
run() {
    local cond=$1; shift
    echo "=== $cond $*"
    local start=$(date +%s.%N)
    env "$@" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,TUNING NCCL_DEBUG_FILE="$OUT/nccl-$cond-%h-%p.log" \
        LD_LIBRARY_PATH=$TESTS_LIBS timeout 600 "${LAUNCH[@]}" "$BUILD/all_reduce_perf" \
        -b 1M -e 128M -f 2 -g 1 -w 20 -n 100 -d bfloat16 > "$OUT/all_reduce-$cond.txt" 2>&1
    echo "$cond,$start,$(date +%s.%N)" >> "$OUT/windows.csv"
    grep -E '67108864|Avg bus bandwidth' "$OUT/all_reduce-$cond.txt" || echo "FAILED, see $OUT/all_reduce-$cond.txt"
}

# Load on every node for the next run only: started, given 20 s to settle, then killed.
cpu_load() {
    srun --overlap -N "$SLURM_NNODES" --ntasks-per-node=1 bash -c '
        echo "$(hostname -s) cpu'"$1"' loops: nproc=$(nproc) $(grep Cpus_allowed_list /proc/self/status)"
        for i in $(seq '"$1"'); do timeout 300 bash -c "while :; do :; done" & done; wait' >> "$OUT/cores.txt" &
    LOAD=$!; sleep 20
}
gpu_load() {
    srun --overlap -N "$SLURM_NNODES" --ntasks-per-node=1 bash -c '
        source "$SLURM_SUBMIT_DIR/slurm/env.sh"
        for g in $(seq 0 $((SLURM_GPUS_ON_NODE - 1))); do
            CUDA_VISIBLE_DEVICES=$g vllm_exec python3 -c "
import time, torch
a = torch.randn(8192, 8192, device=\"cuda\", dtype=torch.bfloat16)
end = time.time() + 300
while time.time() < end:
    for _ in range(20): b = a @ a
    torch.cuda.synchronize()" &
        done; wait' > "$OUT/gpu_load.txt" 2>&1 &
    LOAD=$!; sleep 60   # container start and CUDA init
}
stop_load() { kill $LOAD 2>/dev/null; wait $LOAD 2>/dev/null; sleep 5; }

echo "name,start_epoch,end_epoch" > "$OUT/windows.csv"
# Where the test ranks may run, with the launcher the runs use.
timeout 120 "${LAUNCH[@]}" bash -c 'echo "$(hostname -s) rank ${SLURM_PROCID:-${OMPI_COMM_WORLD_RANK:-?}}: nproc=$(nproc) $(grep Cpus_allowed_list /proc/self/status)"' \
    > "$OUT/cores.txt" 2>&1
srun --overlap -N "$SLURM_NNODES" --ntasks-per-node=1 bash -c '
    sample="$SLURM_SUBMIT_DIR/benchmarks/cpu_sample.py"
    if command -v python3 >/dev/null; then exec python3 "$sample" "$0"; fi
    source "$SLURM_SUBMIT_DIR/slurm/env.sh"; vllm_exec python3 "$sample" "$0"' "$OUT" &
SAMPLER=$!
export NCCL_SET_THREAD_NAME=1

run default
run ring NCCL_ALGO=Ring
run tree NCCL_ALGO=Tree
run ch8 NCCL_MIN_NCHANNELS=8
cpu_load 4;  run cpu4;  stop_load
cpu_load 8;  run cpu8;  stop_load
cpu_load 16; run cpu16; stop_load
cpu_load 32; run cpu32; stop_load
gpu_load;    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader > "$OUT/gpu_util_during_gemm.txt"
             run gemm;  stop_load
run default_again
kill $SAMPLER 2>/dev/null
log_node_sharing "$OUT/env.txt"
echo "results in $OUT"
