#!/bin/bash
# Can a normal user read GPU activity on Kuma without profiler counters? Samples
# NVML GPM metrics (nvidia-smi dmon) while one GPU runs a memory-bound copy, then a
# compute-bound matmul.
#   sbatch slurm/gpm_check.sbatch
#SBATCH --job-name=gpm-check
#SBATCH --account=cs471
#SBATCH --qos=cs471
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-cpu=5800M
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"

nvidia-smi dmon --help 2>&1 | grep -iA30 'gpm' | head -40
which dcgmi && dcgmi discovery -l 2>&1 | head -5

# GPM ids: 1 graphics activity, 2 SM activity, 5 any tensor activity, 10 DRAM bandwidth.
nvidia-smi dmon -i 0 -d 1 -o T --gpm-metrics 1,2,5,10 -c 40 > "$SLURM_SUBMIT_DIR/logs/gpm-$SLURM_JOB_ID.txt" 2>&1 &
DMON=$!
sleep 3
vllm_exec python3 -c '
import time, torch
x = torch.empty(2**30, dtype=torch.uint8, device="cuda"); y = torch.empty_like(x)
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
for name, op in [("copy", lambda: y.copy_(x)), ("matmul", lambda: a @ a)]:
    start = time.time(); n = 0
    while time.time() - start < 12:
        op(); n += 1
    torch.cuda.synchronize()
    print(name, "done after", n, "iterations at", time.strftime("%H:%M:%S"), flush=True)
    time.sleep(3)
' 2>&1 | grep -v -i triton
wait $DMON
cat "$SLURM_SUBMIT_DIR/logs/gpm-$SLURM_JOB_ID.txt"
