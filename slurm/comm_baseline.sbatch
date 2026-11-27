#!/bin/bash
# Communication baseline with nccl-tests, plus a check that Nsight Systems and
# Nsight Compute can read GPU counters here (needed for the Eq. 1 breakdown).
#   sbatch slurm/comm_baseline.sbatch                                        # 2x4
#   sbatch --nodes=4 --ntasks-per-node=2 --gres=gpu:2 slurm/comm_baseline.sbatch   # 4x2
# Results go to results/nccl/<job>-<nodes>x<gpus>/.
#SBATCH --job-name=comm-baseline
#SBATCH --account=cs471
#SBATCH --qos=cs471
#SBATCH --partition=h100
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-cpu=5800M
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
module load "$NVHPC_MODULE"

GPN=$SLURM_GPUS_ON_NODE
OUT=$SLURM_SUBMIT_DIR/results/nccl/$SLURM_JOB_ID-${SLURM_NNODES}x$GPN
mkdir -p "$OUT"
PROFILERS=$NVHPC_ROOT/Linux_x86_64/24.7/profilers
BUILD=$NCCL_TESTS/build
# Only for the nccl-tests binaries: inside the image it would shadow torch's CUDA libraries.
TESTS_LIBS=$NCCL_TESTS/image-nccl/lib:$NVHPC_ROOT/Linux_x86_64/24.7/cuda/12.5/lib64:${LD_LIBRARY_PATH:-}
# GRAPH: the rings and trees NCCL builds and the NICs they use. TUNING: the algorithm
# and protocol it picks for each message size. Both, to compare 2x4 with 4x2.
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,TUNING NCCL_DEBUG_FILE=$OUT/nccl-%h-%p.log
# nvhpc puts HPC-X's NCCL net plugin on the path; vLLM in the image uses NCCL's own IB transport.
export NCCL_NET_PLUGIN=none

{
    echo "nodes=$SLURM_JOB_NODELIST gpus/node=$GPN nccl-tests=$NCCL_TESTS_VERSION image=$VLLM_IMAGE_DIGEST"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1
    nvidia-smi topo -m
    grep -i profiling /proc/driver/nvidia/params
} > "$OUT/env.txt" 2>&1
log_job_env "$OUT/env.txt"

# --- Profiler check: one GPU, inside the serving image, as the sweeps will run.
check() {
    local name=$1; shift
    if timeout 300 srun -N1 -n1 --gres=gpu:1 apptainer exec --nv --bind /scratch,/ssoft "$SIF" "$@" \
        > "$OUT/profcheck-$name.txt" 2>&1; then
        echo "PROFCHECK $name PASS"
    else
        echo "PROFCHECK $name FAIL (see $OUT/profcheck-$name.txt)"
    fi
}
WORKLOAD='import torch; a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
for _ in range(50): b = a @ a
torch.cuda.synchronize()'
check nsys "$PROFILERS/Nsight_Systems/bin/nsys" profile -t cuda,nvtx --gpu-metrics-device=0 \
    -o "$OUT/profcheck" --force-overwrite true python3 -c "$WORKLOAD"
check nsys-no-metrics "$PROFILERS/Nsight_Systems/bin/nsys" profile -t cuda,nvtx \
    -o "$OUT/profcheck-no-metrics" --force-overwrite true python3 -c "$WORKLOAD"
check ncu "$PROFILERS/Nsight_Compute/ncu" -c 3 \
    --metrics dram__bytes_read.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed python3 -c "$WORKLOAD"
grep -lE 'ERR_NVGPUCTRPERM|insufficient privilege|not supported' "$OUT"/profcheck-*.txt 2>/dev/null \
    | sed 's/^/counter permission problem in /'

# --- nccl-tests. srun starts the MPI ranks through PMIx; fall back to mpirun.
LAUNCH=(srun --mpi=pmix)
if ! LD_LIBRARY_PATH=$TESTS_LIBS timeout 120 srun --mpi=pmix -N1 -n2 "$BUILD/all_reduce_perf" -b 8 -e 8 -g 1 >/dev/null 2>&1; then
    echo "srun --mpi=pmix failed, using mpirun"
    LAUNCH=(mpirun --bind-to none -x LD_LIBRARY_PATH)
fi

run() {
    local test=$1 scope=$2 nodes=$3 per_node=$4
    local args=(-b 8 -e 128M -f 2 -g 1 -w 20 -n 100)
    [[ $test == sendrecv ]] || args+=(-d bfloat16)
    if [[ ${LAUNCH[0]} == srun ]]; then
        launch=("${LAUNCH[@]}" -N "$nodes" --ntasks-per-node "$per_node")
    else
        launch=("${LAUNCH[@]}" -np $((nodes * per_node)) --map-by "ppr:$per_node:node")
    fi
    echo "=== $test $scope (${nodes}x$per_node)"
    LD_LIBRARY_PATH=$TESTS_LIBS timeout 600 "${launch[@]}" "$BUILD/${test}_perf" "${args[@]}" > "$OUT/$test-$scope.txt" 2>&1
    grep -E 'Avg bus bandwidth|Out of bounds' "$OUT/$test-$scope.txt" || echo "FAILED, see $OUT/$test-$scope.txt"
}

for test in all_reduce all_gather reduce_scatter sendrecv; do
    run $test intra 1 "$GPN"                     # NVLink only
    run $test all "$SLURM_NNODES" "$GPN"         # the 8 GPUs a layout spans
done
for test in all_reduce sendrecv; do
    run $test pair 2 1                           # one GPU per node: the inter-node link alone
done
# TP groups of the PP layouts that the scopes above do not cover.
for test in all_reduce all_gather; do
    if [[ $GPN == 4 ]]; then
        run $test tp2 1 2                        # TP2 inside a node
    else
        run $test tp4 2 2                        # TP4 across two nodes
    fi
done
log_node_sharing "$OUT/env.txt"
echo "results in $OUT"
