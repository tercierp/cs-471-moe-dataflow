#!/bin/bash
# Achievable FP8/BF16 GEMM throughput on one GPU (roofline ceiling P), plus HBM peak.
#   sbatch slurm/gemm_peak.sbatch
# Results: results/gemm/<job>-<node>.jsonl
#SBATCH --job-name=gemm-peak
#SBATCH --account=cs471
#SBATCH --qos=cs471
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-cpu=5800M
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"

OUT=$SLURM_SUBMIT_DIR/results/gemm
mkdir -p "$OUT"
NAME=$SLURM_JOB_ID-$(hostname -s)
vllm_exec python3 "$SLURM_SUBMIT_DIR/benchmarks/gemm_peak.py" > "$OUT/$NAME.jsonl"
# Same-GPU bandwidth reference, so P and B come from one device.
vllm_exec python3 "$SLURM_SUBMIT_DIR/benchmarks/hbm_peak.py" > "$OUT/$NAME.hbm.jsonl"
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.sm,power.limit --format=csv > "$OUT/$NAME.gpu.csv"
