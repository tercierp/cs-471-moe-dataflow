#!/bin/bash
# Bring up GLM-5.3-Flash with one layout across nodes and run a smoke request.
#   sbatch slurm/serve.sbatch TP8          # 2 nodes x 4 GPUs (default)
#   sbatch --nodes=4 --gres=gpu:2 slurm/serve.sbatch TP4xPP2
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
    --compilation-config {\"pass_config\":{\"fuse_allreduce_rms\":false}} \
    --port $PORT"

# Kuma nodes talk over InfiniBand, not NVLink. FlashInfer all-reduce auto-selects
# its multi-node NVLink backend, so use NCCL. The symmetric memory rendezvous
# deadlocks across nodes: ranks 3 and 7 pass it, the rest block until the 30 min
# Gloo timeout kills startup.
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HF_HUB_OFFLINE=1
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}

echo "layout=$LAYOUT nodes=${NODES[*]} gpus/node=$SLURM_GPUS_ON_NODE"
mkdir -p "$SLURM_SUBMIT_DIR/logs"

# Rank 0 serves the API; the other nodes run headless workers.
srun --kill-on-bad-exit=1 bash -c '
    source "$SLURM_SUBMIT_DIR/slurm/env.sh"
    extra=""
    [[ $SLURM_NODEID != 0 ]] && extra="--headless"
    vllm_exec vllm serve $SERVE_ARGS --node-rank $SLURM_NODEID $extra
' &
SERVER=$!

until curl -sf "http://$MASTER_ADDR:$PORT/health" >/dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "server exited"; exit 1; }
    sleep 30
done
echo "server ready after ${SECONDS}s"

curl -s "http://$MASTER_ADDR:$PORT/v1/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"$MODEL\", \"prompt\": \"The capital of Switzerland is\", \"max_tokens\": 16, \"temperature\": 0}"
echo

# Keep the server up for interactive use when KEEP_ALIVE=1.
[[ ${KEEP_ALIVE:-0} == 1 ]] && wait $SERVER
kill $SERVER
