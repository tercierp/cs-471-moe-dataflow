# moe-dataflow

CS471 project (EPFL): data-movement and communication overheads of serving a
large Mixture-of-Experts LLM across multiple GPU nodes.

Model: **GLM-5.3-Flash** (321B total / 18B active, FP8, 328 GB checkpoint).
Its 45 layers mix 34 Kimi Delta Attention (KDA) layers with 11 sparse MLA
layers, and each MoE layer routes a token to 8 of 288 experts. The weights fit
on one 4-GPU node but leave only about 3 GB of cache per GPU
(`analysis/feasibility.py`), too little for the sweep, so every run uses 8 GPUs
across nodes.

Cluster: **SCITAS Kuma**, H100 nodes (4 GPUs, 64 cores, 380 GB RAM, InfiniBand).
The `cs471` QoS allows 8 GPUs per job, 3 days per job, and 32 GPUs for the
whole class.

Authors: Paul Tercier, Saransh Chopra, Simon Schranz.

## Questions

- **H1**: prefill and decode are limited by different resources
  (compute vs. HBM bandwidth and communication).
- **H2**: no single layout (TP8, TEP8) is fastest everywhere; the best one
  depends on phase, batch or pass size, context and topology (2 nodes x 4 GPUs
  vs 4 nodes x 2 GPUs). vLLM does not run pipeline parallelism for this model.

Results, method and limitations are in the report draft
(`submisisons/final_report_draft.tex`); what is left to do is in [PLAN.md](PLAN.md),
and what is still open in [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md).

## Getting started

```bash
bash slurm/setup.sh                      # submits image build job, downloads + verifies weights (scratch.lock)
bash slurm/setup.sh nccl                 # once the image job has finished: builds nccl-tests
bash slurm/setup.sh prompts              # T5 real prompts: SPEED-Bench at the revision in scratch.lock
python analysis/feasibility.py           # which sweep points fit in HBM
```

Paths and SLURM settings live in [slurm/env.sh](slurm/env.sh). The serving
image is the `vllm/vllm-openai:glm53-flash-x86_64-cu129` build, pinned by digest
in [scratch.lock](scratch.lock): Kuma's driver (CUDA 12.6) cannot run the default
CUDA 13.0 image.

## Running

```bash
# Communication baseline (results/nccl/)
sbatch --exclude=kh026 slurm/comm_baseline.sbatch                                              # 2x4
sbatch --exclude=kh026 --nodes=4 --ntasks-per-node=2 --gres=gpu:2 slurm/comm_baseline.sbatch   # 4x2

# Sweeps (results/sweeps/); SWEEP is one of the sets in benchmarks/sweep.py (t4, t3, t5, trace, ...)
SWEEP=t4 sbatch --exclude=kh026 slurm/serve.sbatch TP8                              # 2x4
SWEEP=t4 sbatch --exclude=kh026 --nodes=4 --gres=gpu:2 slurm/serve.sbatch TEP8      # 4x2
# Every job builds all DeepGEMM kernels at startup (VLLM_DEEP_GEMM_WARMUP=full, the
# default in serve.sbatch): otherwise the first step of a new size can stall about 10 s
# while one compiles (report, Limitations). The analysis counts only these runs.

# Expert routing (results/sweeps/<job>-<layout>-<NxG>-router/). The server runs
# eagerly so that Python hooks fire on every step: its timings are not valid.
ROUTER_LOG=1 SWEEP=smoke sbatch --exclude=kh026 slurm/serve.sbatch TP8

# Analysis
python analysis/parse_nccl.py                                   # results/nccl/nccl_tidy.csv, nccl_fits.csv
python analysis/predict_comm.py                                 # results/predictions/
python analysis/aggregate_runs.py                               # T4 grid: results/sweeps/aggregate.csv, comparisons.csv
python analysis/repeat_stats.py                                 # T3, T5, T6, T7 and roofline ceilings over repeated runs
python analysis/stalls.py results/sweeps/<run>                  # engine stalls and first sizes in one run
python analysis/trace_breakdown.py results/sweeps/<run>-torchprof   # kernel time per family, on Kuma
python analysis/router_stats.py results/sweeps/<run>-router     # experts per pass, on Kuma
```

Baseline and sweep jobs write `env.txt` to their result directory: the nodes,
GPUs, InfiniBand link state, the other jobs sharing those nodes, and the DeepGEMM
warm-up mode. Node kh026 is excluded: every run on it was about twice as slow at
large prefill.

Kuma restricts GPU performance counters to admins, which rules out Nsight Compute
and nsys GPU metrics. Kernel timing comes from vLLM's PyTorch-profiler traces,
which need no counters.

## Layout

| Path | Contents |
|------|----------|
| `submisisons/` | Proposal, status report, final report draft and poster (LaTeX) |
| `configs/` | Sweep matrix |
| `slurm/` | Setup, serving, sweep, probe and communication-baseline job scripts |
| `benchmarks/` | `sweep.py` (sweep against a running server), `hbm_peak.py` and `gemm_peak.py` (ceilings), `ar_interleave.py` (PyTorch all-reduce probe), `real_prompts.py`, `cpu_sample.py` |
| `profiling/` | `router_log/`: vLLM plugin that records expert routing |
| `analysis/` | Feasibility, NCCL parsing and communication model, run selection, statistics, traces, roofline, figures |
| `results/` | Outputs and summaries (`nccl/`, `sweeps/`, `predictions/`, `roofline/`, `gemm/`, `excluded/`); traces and router logs stay on scratch |
| `logs/` | SLURM job output (not tracked) |

Weights and the container image live under `/scratch/$USER/moe-dataflow`,
not in this repo.
