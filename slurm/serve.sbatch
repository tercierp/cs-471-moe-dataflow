#!/bin/bash
# Bring up GLM-5.3-Flash with one layout across nodes and run a smoke request.
#   sbatch slurm/serve.sbatch TP8          # 2 nodes x 4 GPUs (default)
#   sbatch --nodes=4 --gres=gpu:2 slurm/serve.sbatch TP4xPP2
#   SWEEP=grid sbatch --time=06:00:00 slurm/serve.sbatch TP8   # then run benchmarks/sweep.py
#   ROUTER_LOG=1 SWEEP=smoke sbatch slurm/serve.sbatch TP8     # expert routing only: eager, timings invalid
#   NSYS=1 SWEEP=trace sbatch slurm/serve.sbatch TP8           # Nsight Systems CUDA trace of each measured run
#   TORCH_PROFILE=1 SWEEP=trace sbatch slurm/serve.sbatch TP8  # PyTorch profiler trace per rank (analysis/trace_breakdown.py)
# Layouts: TP8, TEP8, TP4xPP2, TP2xPP4. Total GPUs must be 8 (cs471 QoS limit).
#SBATCH --job-name=moe-serve
#SBATCH --account=cs471
#SBATCH --qos=cs471
#SBATCH --partition=h100
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-cpu=5800M
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"

[[ -z ${ROUTER_LOG:-} || -n ${SWEEP:-} ]] || { echo "ROUTER_LOG needs SWEEP to generate requests"; exit 1; }

LAYOUT=${1:-TP8}
case $LAYOUT in
    TP8)     PAR="--tensor-parallel-size 8" ;;
    TEP8)    PAR="--tensor-parallel-size 8 --enable-expert-parallel" ;;
    TP4xPP2) PAR="--tensor-parallel-size 4 --pipeline-parallel-size 2" ;;
    TP2xPP4) PAR="--tensor-parallel-size 2 --pipeline-parallel-size 4" ;;
    *) echo "unknown layout $LAYOUT"; exit 1 ;;
esac

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
export MASTER_ADDR=${NODES[0]}
export MASTER_PORT=29500
export PORT=8000

# Router logging hooks Python modules, which only run per step when the server is eager.
COMPILATION_CONFIG='{"pass_config":{"fuse_allreduce_rms":false}}'
# Interventions on the findings (run directories get a suffix, so the T4 analysis skips them):
#   CG_MAX=1024    capture CUDA graphs up to 1024 tokens (default stops at 2 x max-num-seqs = 256)
#   CG_MODE=FULL   full graphs for mixed prefill+decode steps too (default FULL_AND_PIECEWISE)
#   EPLB=1         expert-parallel load balancing (TEP8 only); EPLB_REDUNDANT=16 adds replicas
if [[ -n ${CG_MAX:-} || -n ${CG_MODE:-} ]]; then
    [[ -z ${ROUTER_LOG:-} ]] || { echo "CG_MAX/CG_MODE need CUDA graphs, ROUTER_LOG runs eager"; exit 1; }
    COMPILATION_CONFIG="{\"pass_config\":{\"fuse_allreduce_rms\":false}${CG_MAX:+,\"max_cudagraph_capture_size\":$CG_MAX}${CG_MODE:+,\"cudagraph_mode\":\"$CG_MODE\"}}"
fi
[[ -n ${ROUTER_LOG:-} ]] && COMPILATION_CONFIG='{"mode":"NONE","cudagraph_mode":"NONE"}'
VARIANT=${CG_MAX:+-cg$CG_MAX}${CG_MODE:+-cg${CG_MODE,,}}
# T7: NCCL settings reach the workers through the environment (apptainer passes it on).
#   T7=1 (suffix -t7, also for the default repeat)  NCCL_ALGO=Ring|Tree  NCCL_MIN_NCHANNELS=8
#   NCCL_DEBUG_SUBSYS=INIT,TUNING logs the algorithm and channels NCCL picks
ALGO=${NCCL_ALGO:-}
ALGO=${ALGO#allreduce:}
VARIANT+=${T7:+-t7}${NCCL_ALGO:+-nccl${ALGO,,}}${NCCL_MIN_NCHANNELS:+-ch$NCCL_MIN_NCHANNELS}
# Expert kernels forced to DeepGEMM (VLLM_USE_DEEP_GEMM=1 VLLM_MOE_USE_DEEP_GEMM=1): TP8 picks Triton by default.
VARIANT+=${VLLM_MOE_USE_DEEP_GEMM:+-deepgemm}
# CPU_LOG=1 (T7): CPU load per core and per thread on every node during the
# sweep (benchmarks/cpu_sample.py; analysis/cpu_load.py), with NCCL's threads named.
if [[ -n ${CPU_LOG:-} ]]; then
    [[ -n ${SWEEP:-} ]] || { echo "CPU_LOG needs SWEEP"; exit 1; }
    export NCCL_SET_THREAD_NAME=1
    VARIANT+=-cpulog
fi
# SWEEP=ttft (T5): vLLM's log with millisecond times (slurm/vllm_logging_ms.json,
# otherwise vLLM's format), and one line per request when it reaches the engine, after
# tokenization, to place each request's first token among the engine steps.
if [[ ${SWEEP:-} == ttft ]]; then
    export VLLM_LOGGING_CONFIG_PATH=$SLURM_SUBMIT_DIR/slurm/vllm_logging_ms.json
    TTFT_ARGS="--enable-log-requests --max-log-len 0"
    VARIANT+=-ttft
fi
if [[ -n ${EPLB:-} ]]; then
    [[ $LAYOUT == TEP8 ]] || { echo "EPLB needs TEP8"; exit 1; }
    # Rebalance every 1000 steps from the last 1000: the first rebalance falls in the
    # first T5 point's warm-up. Balancedness is logged every 100 steps.
    PAR+=" --enable-eplb --eplb-config {\"window_size\":1000,\"step_interval\":1000,\"num_redundant_experts\":${EPLB_REDUNDANT:-0},\"log_balancedness\":true,\"log_balancedness_interval\":100}"
    VARIANT+=-eplb${EPLB_REDUNDANT:+$EPLB_REDUNDANT}
fi
# Stall test (SWEEP=stall; report, Limitations): which kernel compiles the first time a shape occurs.
#   COLD_CACHE=1      every compile and autotune cache starts empty, in
#                     $PROJECT_SCRATCH/jit-cache/<this job> (suffix -cold)
#   CACHE_FROM=<job>  starts from the caches that COLD_CACHE job left (suffix -warm)
# Both log what compiles: Triton autotuning, torch.compile recompiles, DeepGEMM's JIT
# (FlashInfer logs its JIT builds anyway). Check these variables exist in the image.
if [[ -n ${COLD_CACHE:-} || -n ${CACHE_FROM:-} ]]; then
    [[ -z ${COLD_CACHE:-} || -z ${CACHE_FROM:-} ]] || { echo "COLD_CACHE or CACHE_FROM, not both"; exit 1; }
    export JIT_CACHE=$PROJECT_SCRATCH/jit-cache/${CACHE_FROM:-$SLURM_JOB_ID}
    [[ -z ${CACHE_FROM:-} || -d $JIT_CACHE ]] || { echo "no cache from job $CACHE_FROM at $JIT_CACHE"; exit 1; }
    mkdir -p "$JIT_CACHE"
    export TRITON_PRINT_AUTOTUNING=1 TORCH_LOGS=recompiles DG_JIT_DEBUG=1
    VARIANT+=${COLD_CACHE:+-cold}${CACHE_FROM:+-warm}
    # A cold start compiles everything again: allow more than the watchdog's usual 45 min.
    STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-5400}
fi

# Benchmark-oriented settings: no MTP, no prefix caching, text only,
# limits raised to cover the sweep (32K input + 1K output, batch 128).
# Hopper: BF16 KV cache and no FlashInfer autotune (recipe).
export SERVE_ARGS="$MODEL --revision $MODEL_REVISION $PAR \
    --nnodes $SLURM_NNODES --master-addr $MASTER_ADDR --master-port $MASTER_PORT \
    --max-model-len ${MAX_MODEL_LEN:-34816} \
    --max-num-seqs ${MAX_NUM_SEQS:-128} \
    --max-num-batched-tokens ${MAX_BATCHED_TOKENS:-8192} \
    --gpu-memory-utilization 0.90 \
    --no-enable-prefix-caching \
    --no-enable-flashinfer-autotune \
    --limit-mm-per-prompt {\"image\":0,\"video\":0} \
    --compilation-config $COMPILATION_CONFIG \
    --port $PORT"
# Sweeps log every engine step: the batch it carried and its duration.
[[ -n ${SWEEP:-} ]] && SERVE_ARGS+=" --enable-logging-iteration-details"
[[ -n ${TTFT_ARGS:-} ]] && SERVE_ARGS+=" $TTFT_ARGS"

# Nsight Systems: every vllm serve runs under nsys, which records nothing until a
# worker calls cudaProfilerStart (the bench client's /start_profile). Each measured
# run becomes one report per node, cut at NSYS_ITERS engine steps.
if [[ -n ${NSYS:-} ]]; then
    [[ -n ${SWEEP:-} ]] || { echo "NSYS needs SWEEP to generate requests"; exit 1; }
    # Only the nsys path: the module's environment (CC=nvc, CUDA paths) would reach the
    # container and break FlashInfer's JIT builds.
    NVHPC_ROOT=$(set +u; module load "$NVHPC_MODULE" >/dev/null 2>&1; echo "$NVHPC_ROOT")
    export NSYS_BIN=$NVHPC_ROOT/Linux_x86_64/24.7/profilers/Nsight_Systems/bin/nsys
    [[ -x $NSYS_BIN ]] || { echo "nsys not found at $NSYS_BIN"; exit 1; }
    export APPTAINER_BIND=/ssoft${APPTAINER_BIND:+,$APPTAINER_BIND}
    SERVE_ARGS+=" --profiler-config {\"profiler\":\"cuda\",\"max_iterations\":${NSYS_ITERS:-50}}"
fi

# Kuma nodes talk over InfiniBand, not NVLink. FlashInfer all-reduce auto-selects
# its multi-node NVLink backend, so use NCCL. The symmetric memory rendezvous
# deadlocks across nodes: ranks 3 and 7 pass it, the rest block until the 30 min
# Gloo timeout kills startup.
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
# DeepGEMM compiles each FP8 GEMM kernel on first use, its tile configuration chosen by
# the step's token count. The default warm-up (relax) builds only some, so the first step
# of a new size could stall about 10 s, in some runs and not others (report, Limitations).
# full builds every token count up to the step limit, for every weight shape, at startup.
export VLLM_DEEP_GEMM_WARMUP=${VLLM_DEEP_GEMM_WARMUP:-full}
export HF_HUB_OFFLINE=1
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}

echo "layout=$LAYOUT nodes=${NODES[*]} gpus/node=$SLURM_GPUS_ON_NODE"
mkdir -p "$SLURM_SUBMIT_DIR/logs"

# The -router suffix keeps eager timings out of analysis/predict_comm.py.
# -nsys and -torchprof likewise: profiled timings are perturbed.
export SWEEP_OUT=$SLURM_SUBMIT_DIR/results/sweeps/$SLURM_JOB_ID-$LAYOUT-${SLURM_NNODES}x$SLURM_GPUS_ON_NODE$VARIANT${ROUTER_LOG:+-router}${NSYS:+-nsys}${TORCH_PROFILE:+-torchprof}
# PyTorch profiler (CUPTI kernel activity, no GPU counters): each worker writes its
# own trace of the measured run, cut at PROFILE_ITERS engine steps, CPU stacks off.
# Started inside every worker, so unlike nsys it does not depend on following
# vLLM's process tree.
if [[ -n ${TORCH_PROFILE:-} ]]; then
    [[ -n ${SWEEP:-} && -z ${NSYS:-} ]] || { echo "TORCH_PROFILE needs SWEEP and excludes NSYS"; exit 1; }
    # Traces are ~300 MB per run: keep them on scratch (home quota), linked from the run.
    mkdir -p "$PROJECT_SCRATCH/torch/$SLURM_JOB_ID" "$SWEEP_OUT"
    [[ -e $SWEEP_OUT/torch ]] || ln -s "$PROJECT_SCRATCH/torch/$SLURM_JOB_ID" "$SWEEP_OUT/torch"
    SERVE_ARGS+=" --profiler-config {\"profiler\":\"torch\",\"torch_profiler_dir\":\"$SWEEP_OUT/torch\",\"torch_profiler_with_stack\":false,\"ignore_frontend\":true,\"max_iterations\":${PROFILE_ITERS:-30}}"
fi
if [[ -n ${ROUTER_LOG:-} ]]; then
    export PYTHONPATH=$SLURM_SUBMIT_DIR/profiling/router_log${PYTHONPATH:+:$PYTHONPATH}
    # Router records run to GBs: keep them on scratch (home quota), linked from the run.
    export MOE_ROUTER_LOG_DIR=$PROJECT_SCRATCH/router/$SLURM_JOB_ID
    mkdir -p "$MOE_ROUTER_LOG_DIR" "$SWEEP_OUT"
    ln -sfn "$MOE_ROUTER_LOG_DIR" "$SWEEP_OUT/router"
fi
ENV_OUT=$SLURM_SUBMIT_DIR/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID.env.txt
[[ -n ${SWEEP:-} ]] && ENV_OUT=$SWEEP_OUT/env.txt
log_job_env "$ENV_OUT"
# The analysis counts only runs with full warm-up, and T4 only t4 sweeps (analysis/run_filter.py).
echo "sweep=${SWEEP:-} deep_gemm_warmup=$VLLM_DEEP_GEMM_WARMUP" >> "$ENV_OUT"
if [[ -n ${SWEEP:-} ]]; then
    mkdir -p "$SWEEP_OUT"
    # GPU activity on every node for the whole job, 1 s samples. NVML GPM needs no
    # profiler permission (Kuma restricts those counters to admins). Metrics: graphics,
    # SM activity, SM occupancy, tensor activity, DRAM activity, NVLink RX, NVLink TX.
    srun --overlap --ntasks-per-node=1 bash -c '
        nvidia-smi dmon -d 1 -o DT --format csv,nounit --gpm-metrics 1,2,3,5,10,60,61 \
            > "$0/gpm-$(hostname -s).csv"' "$SWEEP_OUT" &
    GPM=$!
    # Achievable HBM bandwidth on one GPU: the reference for the DRAM activity readings.
    srun --overlap -N1 -n1 bash -c '
        source "$SLURM_SUBMIT_DIR/slurm/env.sh"
        vllm_exec python3 "$SLURM_SUBMIT_DIR/benchmarks/hbm_peak.py"' > "$SWEEP_OUT/hbm_peak.jsonl" \
        || echo "hbm_peak failed"
fi

# Rank 0 serves the API; the other nodes run headless workers.
srun --overlap --kill-on-bad-exit=1 bash -c '
    source "$SLURM_SUBMIT_DIR/slurm/env.sh"
    extra=""
    [[ $SLURM_NODEID != 0 ]] && extra="--headless"
    prof=""
    if [[ -n ${NSYS:-} ]]; then
        mkdir -p "$SWEEP_OUT/nsys"
        prof="$NSYS_BIN profile -t cuda,nvtx --cuda-graph-trace=node --trace-fork-before-exec=true
            --capture-range=cudaProfilerApi --capture-range-end=repeat --sample=none --cpuctxsw=none
            -o $SWEEP_OUT/nsys/$(hostname -s) --force-overwrite true"
    fi
    vllm_exec $prof vllm serve $SERVE_ARGS --node-rank $SLURM_NODEID $extra
' &
SERVER=$!

# Watchdog: about 1 in 4 startups hangs at the first CUDA graph capture until the
# time limit (GPUs busy, no error). Healthy startups took 7-19 min, so past
# STARTUP_TIMEOUT the job resubmits itself, same arguments and size, at most
# MAX_RETRIES times, and exits. The new job keeps the excluded nodes and the job name,
# and a named queue (moe-4x2) stays one job at a time.
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-2700}
RETRY=${RETRY:-0}
until curl -sf "http://$MASTER_ADDR:$PORT/health" >/dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "server exited"; exit 1; }
    if (( SECONDS > STARTUP_TIMEOUT )); then
        echo "server not ready after ${SECONDS}s: startup hang (retry $RETRY)"
        kill $SERVER 2>/dev/null || true
        [[ -z ${GPM:-} ]] || kill $GPM 2>/dev/null || true
        if (( RETRY < ${MAX_RETRIES:-2} )); then
            again=(--job-name="$SLURM_JOB_NAME")
            exc=$(scontrol show job "$SLURM_JOB_ID" | grep -o 'ExcNodeList=[^ ]*' | cut -d= -f2 || true)
            if [[ -n $exc && $exc != "(null)" ]]; then again+=(--exclude="$exc"); fi
            if [[ $SLURM_JOB_NAME != moe-serve ]]; then again+=(--dependency=singleton); fi
            RETRY=$((RETRY + 1)) sbatch --export=ALL --nodes="$SLURM_NNODES" \
                --gres=gpu:"$SLURM_GPUS_ON_NODE" --time="$(squeue -h -j "$SLURM_JOB_ID" -o %l)" \
                "${again[@]}" "$SLURM_SUBMIT_DIR/slurm/serve.sbatch" "$LAYOUT"
        fi
        exit 1
    fi
    sleep 30
done
echo "server ready after ${SECONDS}s"

curl -s "http://$MASTER_ADDR:$PORT/v1/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"$MODEL\", \"prompt\": \"The capital of Switzerland is\", \"max_tokens\": 16, \"temperature\": 0}"
echo

if [[ -n ${CPU_LOG:-} ]]; then
    srun --overlap --ntasks-per-node=1 bash -c '
        sample="$SLURM_SUBMIT_DIR/benchmarks/cpu_sample.py"
        if command -v python3 >/dev/null; then exec python3 "$sample" "$0"; fi
        source "$SLURM_SUBMIT_DIR/slurm/env.sh"; vllm_exec python3 "$sample" "$0"' "$SWEEP_OUT" &
    CPU=$!
fi
if [[ -n ${SWEEP:-} ]]; then
    vllm_exec python3 "$SLURM_SUBMIT_DIR/benchmarks/sweep.py" "$SWEEP" --layout "$LAYOUT" \
        --base-url "http://$MASTER_ADDR:$PORT" \
        --server-log "$SLURM_SUBMIT_DIR/logs/$SLURM_JOB_NAME-$SLURM_JOB_ID.out" \
        --out "$SWEEP_OUT" ${NSYS:+--profile} ${TORCH_PROFILE:+--profile} \
        || echo "sweep failed"   # still shut the server down below
fi
[[ -z ${CPU:-} ]] || kill $CPU 2>/dev/null || true

log_node_sharing "$ENV_OUT"

# Keep the server up for interactive use when KEEP_ALIVE=1.
[[ ${KEEP_ALIVE:-0} == 1 ]] && wait $SERVER
if [[ -n ${NSYS:-} ]]; then
    # nsys writes its reports only once vllm serve exits, and srun's kill would cut it
    # off. Interrupt vllm serve on every node, then let nsys finish (minutes for 8 GPUs).
    srun --overlap --ntasks-per-node=1 bash -c '
        pgrep -af "bin/vllm serve" | cut -c1-120; pkill -INT -f "bin/vllm serve"' || true
    timeout 1200 bash -c "while kill -0 $SERVER 2>/dev/null; do sleep 10; done" \
        || echo "nsys still writing after 20 min"
    ls -la "$SWEEP_OUT/nsys"
fi
kill $SERVER 2>/dev/null || true
# COLD_CACHE: keep this node's FlashInfer builds (node-local) for a later CACHE_FROM job.
if [[ -n ${COLD_CACHE:-} ]]; then
    cp -a "$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer" "$JIT_CACHE/" 2>/dev/null || true
fi
[[ -z ${GPM:-} ]] || kill $GPM 2>/dev/null || true
