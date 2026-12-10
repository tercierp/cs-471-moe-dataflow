# moe-dataflow

CS471 project (EPFL): data-movement and communication overheads of serving a
large Mixture-of-Experts LLM across multiple GPU nodes.

Model: **GLM-5.3-Flash** (320B total / 18B active, FP8, 328 GB checkpoint).
Its 45 layers mix 34 Kimi Delta Attention (KDA) layers with 11 sparse MLA
layers, and each MoE layer routes a token to 8 of 288 experts. The weights fit
on one 4-GPU node but leave only about 3 GB of cache per GPU
(`analysis/feasibility.py`), too little for the sweep, so every run uses 8 GPUs
across nodes.

Cluster: **SCITAS Kuma**, H100 nodes (4 GPUs, 64 cores, 380 GB RAM, InfiniBand).
The `cs471` QoS allows 8 GPUs per job, 3 days per job, and 32 GPUs for the
whole class.

Authors: Paul Tercier, Saransh Chopra, Simon Schranz.

## Questions and answers

- **H1**: prefill and decode are limited by different resources
  (compute vs. HBM bandwidth and communication). **Holds**: decode is memory-bound
  up to batch 128; prefill moves toward compute as passes grow, but its routed
  experts stay below the ridge within vLLM's 8192-token pass, and on 8 GPUs a long
  pass spends as long on all-reduce transfer as on computation.
- **H2**: no single layout (TP8, TEP8) is fastest everywhere; the best one
  depends on phase, batch or pass size, context and topology (2 nodes x 4 GPUs
  vs 4 nodes x 2 GPUs). **Holds, narrowly**: TP8 has a 6-8% shorter TPOT at batch 1
  and 6-9% more throughput at small batches; TEP8 has a 1-3% shorter TTFT for long
  single prompts. Topology matters far more: 4x2 costs up to 43% of throughput,
  almost all of it all-reduce transfer. vLLM does not run pipeline parallelism for
  this model.

Results, method and limitations are in the report draft
(`submisisons/final_report_draft.tex`) and the poster (`submisisons/poster/`).

## Getting started

```bash
bash slurm/setup.sh                      # submits image build job, downloads + verifies weights (scratch.lock)
bash slurm/setup.sh nccl                 # once the image job has finished: builds nccl-tests
bash slurm/setup.sh prompts              # T5 real prompts: SPEED-Bench at the revision in scratch.lock
python3 analysis/feasibility.py           # which sweep points fit in HBM
```

Paths and SLURM settings live in [slurm/env.sh](slurm/env.sh). The serving
image is the `vllm/vllm-openai:glm53-flash-x86_64-cu129` build, pinned by digest
in [scratch.lock](scratch.lock): Kuma's driver (CUDA 12.6) cannot run the default
CUDA 13.0 image.

## Running

```bash
E=--exclude=kh026     # every run on kh026 was about twice as slow at large prefill
# 4x2 jobs share a name and run one at a time: two serve jobs on one node clash on
# ports 29500 and 8000, and a probe must not share nodes with our own serve jobs.
Q4="--nodes=4 --gres=gpu:2 --job-name=moe-4x2 --dependency=singleton"

# Ceilings and the T6 communication baseline (results/gemm/, results/nccl/)
sbatch $E slurm/gemm_peak.sbatch
sbatch $E slurm/comm_baseline.sbatch                                   # 2x4
sbatch $E $Q4 --ntasks-per-node=2 slurm/comm_baseline.sbatch           # 4x2

# Serving runs (results/sweeps/); SWEEP is a set in benchmarks/sweep.py. Add $Q4 for 4x2.
TORCH_PROFILE=1 SWEEP=t2 sbatch $E slurm/serve.sbatch TP8          # T2 kernel traces
SWEEP=t3 sbatch $E slurm/serve.sbatch TP8                          # T3 prefill sizes, co-location
SWEEP=t4 sbatch $E slurm/serve.sbatch TEP8                         # T4 grid, 5 runs per layout and topology
SWEEP=o1024 sbatch $E slurm/serve.sbatch TP8                       # T4 with 1024 output tokens
SWEEP=t5 sbatch $E slurm/serve.sbatch TP8                          # T5 real prompts vs random
SWEEP=ttft sbatch $E slurm/serve.sbatch TP8                        # T5 TTFT order, ms-stamped vLLM log
CG_MAX=1024 [CG_MODE=FULL] SWEEP=t3 sbatch $E slurm/serve.sbatch TP8          # T7 CUDA graphs
EPLB=1 [EPLB_REDUNDANT=16] SWEEP=t5 sbatch $E slurm/serve.sbatch TEP8         # T7 expert load balancing
# T8 traces (the T7=1 switch and the -t7 folder suffix predate the renumbering)
T7=1 TORCH_PROFILE=1 [NCCL_ALGO=Ring|allreduce:tree] [NCCL_MIN_NCHANNELS=8] SWEEP=trace sbatch $E $Q4 slurm/serve.sbatch TP8
CPU_LOG=1 SWEEP=trace sbatch $E $Q4 slurm/serve.sbatch TP8         # T8 CPU load per core
ROUTER_LOG=1 SWEEP=smoke sbatch $E slurm/serve.sbatch TP8          # expert routing: eager, timings invalid
# Every job builds all DeepGEMM kernels at startup (VLLM_DEEP_GEMM_WARMUP=full, the
# default in serve.sbatch): otherwise the first step of a new size can stall about 10 s
# while one compiles (report, Limitations). The analysis counts only these runs.

# T8 probes outside the server (results/nccl/)
sbatch $E --job-name=moe-4x2 --dependency=singleton slurm/ar_probe.sbatch     # nccl-tests on 4x2: NCCL settings, busy CPU loops
sbatch $E slurm/ar_interleave.sbatch                                          # PyTorch all-reduce after GEMM / idle, 2x4
sbatch $E $Q4 --ntasks-per-node=2 slurm/ar_interleave.sbatch                  # the same on 4x2
LAUNCH_TEST=1 sbatch $E slurm/ar_interleave.sbatch                            # one process per GPU vs spawned (as vLLM), 2x4
LAUNCH_TEST=1 sbatch $E $Q4 --ntasks-per-node=2 slurm/ar_interleave.sbatch    # the same on 4x2

# Analysis: reads the runs in results/sweeps/first-runs/ and results/nccl/first-runs/ (the report's
# data); jobs write to results/sweeps/ and results/nccl/, so move a new run there to include it.
python3 analysis/parse_nccl.py && python3 analysis/predict_comm.py  # all-reduce model: results/nccl/first-runs/, results/predictions/
python3 analysis/roofline.py                                     # results/roofline/families.csv; on Kuma (reads the checkpoint)
python3 analysis/aggregate_runs.py                               # T4 grid: results/sweeps/first-runs/aggregate.csv, comparisons.csv
#   (exits 1 while it reports job 5116470's stalled point, left out and rerun in a sixth job)
python3 analysis/repeat_stats.py                                 # EPLB, 1024 output, T8, ceilings, stall check
python3 analysis/figures.py                                      # report figures: submisisons/figures/; on Kuma (the roofline reads the checkpoint)
python3 analysis/poster_figures.py                               # poster-only figures (p_*)
python3 analysis/routing_sim.py                                  # TEP8 imbalance under random routing
python3 analysis/stalls.py results/sweeps/first-runs/<run>       # engine stalls and first sizes in one run
python3 analysis/ttft_order.py results/sweeps/first-runs/<run>-ttft   # where real prompts gain TTFT
python3 analysis/cpu_load.py results/sweeps/first-runs/<run>-cpulog --window i8192
python3 analysis/trace_breakdown.py results/sweeps/first-runs/<run>-torchprof   # kernel time per family, on Kuma
python3 analysis/router_stats.py results/sweeps/first-runs/<run>-router   # experts per pass, on Kuma
```

Baseline and sweep jobs write `env.txt` to their result directory: the nodes,
GPUs, InfiniBand link state, the other jobs sharing those nodes, the sweep set and
the DeepGEMM warm-up mode. `analysis/run_filter.py` uses it to pick the measured runs.

Kuma restricts GPU performance counters to admins, which rules out Nsight Compute
and nsys GPU metrics. Kernel timing comes from vLLM's PyTorch-profiler traces,
which need no counters.

## Layout

| Path | Contents |
|------|----------|
| `submisisons/` | Proposal, status report, final report draft and poster (LaTeX), figures |
| `configs/` | Sweep matrix |
| `slurm/` | Setup, serving, sweep, probe and communication-baseline job scripts |
| `benchmarks/` | `sweep.py` (sweep against a running server), `hbm_peak.py` and `gemm_peak.py` (ceilings), `ar_interleave.py` (PyTorch all-reduce probe), `real_prompts.py`, `cpu_sample.py` |
| `profiling/` | `router_log/`: vLLM plugin that records expert routing |
| `analysis/` | Feasibility, NCCL parsing and communication model, run selection, statistics, traces, roofline, figures |
| `results/` | Outputs and summaries (`nccl/`, `sweeps/`, `predictions/`, `roofline/`, `gemm/`, `excluded/`); `nccl/` and `sweeps/` split into `first-runs/` (the report's data) and `validation-runs/`; traces and router logs stay on scratch |
| `logs/` | SLURM job output (not tracked) |

Weights and the container image live under `/scratch/$USER/moe-dataflow`,
not in this repo.
