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
  (compute vs. HBM bandwidth / collective latency).
- **H2**: no single layout (TP8, TEP8, TP4xPP2, TP2xPP4) is fastest
  everywhere; the best one depends on phase, batch / pass size, context and
  topology (2 nodes x 4 GPUs vs 4 nodes x 2 GPUs).

Step time is broken down as
`t_step = t_comp + t_HBM + t_intra + t_inter + t_CPU` (proposal, Eq. 1).

## Report findings

- **Pipeline parallelism does not run for this model.** TP4×PP2 fails at model
  load: workers of the second pipeline stage raise
  `KeyError: 'layers.11.self_attn.fused_qkv_a_proj.weight'`. vLLM's GLM-5.3-Flash
  implementation states that pipeline parallelism is gated off, so PP layouts
  cannot run without patching vLLM. TP2×PP4 was not run, but the same model code
  applies.

## Getting started

```bash
bash slurm/setup.sh                      # submits image build job, downloads + verifies weights (scratch.lock)
bash slurm/setup.sh nccl                 # once the image job has finished: builds nccl-tests
python analysis/feasibility.py           # which sweep points fit in HBM
```

Paths and SLURM settings live in [slurm/env.sh](slurm/env.sh). The serving
image is the `vllm/vllm-openai:glm53-flash-x86_64-cu129` build, pinned by digest
in [scratch.lock](scratch.lock): Kuma's driver (CUDA 12.6) cannot run the default
CUDA 13.0 image.

## Running

```bash
# Bring-up and one smoke request
sbatch slurm/serve.sbatch TP8                              # 2x4
sbatch --nodes=4 --gres=gpu:2 slurm/serve.sbatch TP4xPP2   # 4x2

# Communication baseline (results/nccl/)
sbatch slurm/comm_baseline.sbatch                                              # 2x4
sbatch --nodes=4 --ntasks-per-node=2 --gres=gpu:2 slurm/comm_baseline.sbatch   # 4x2

# Sweeps (results/sweeps/); SWEEP is smoke, grid, prefill or all
SWEEP=smoke sbatch slurm/serve.sbatch TP8
SWEEP=grid sbatch --time=06:00:00 slurm/serve.sbatch TP8

# Expert routing (results/sweeps/<job>-<layout>-<NxG>-router/). The server runs
# eagerly so that Python hooks fire on every step: its timings are not valid.
ROUTER_LOG=1 SWEEP=smoke sbatch slurm/serve.sbatch TP8

# Analysis
python analysis/parse_nccl.py                                   # results/nccl/nccl_tidy.csv, nccl_fits.csv
python analysis/predict_comm.py                                 # results/predictions/
python analysis/gpm_windows.py results/sweeps/<sweep>           # GPU activity per sweep point, on Kuma
python analysis/router_stats.py results/sweeps/<sweep>-router   # experts per pass, on Kuma
```

Baseline and sweep jobs write `env.txt` to their result directory: the nodes,
GPUs, InfiniBand link state and the other jobs sharing those nodes. Inter-node
bandwidth differs between runs on Kuma, so check it when comparing results.

Kuma restricts GPU performance counters to admins, which rules out Nsight Compute
and nsys GPU metrics. The Eq. 1 breakdown relies on nsys timelines and NVML GPM
activity sampling instead.

## Layout

| Path | Contents |
|------|----------|
| `proposal/` | LaTeX source of the proposal |
| `configs/` | Sweep matrix |
| `slurm/` | Setup, serving, sweep and communication-baseline job scripts |
| `benchmarks/` | `sweep.py` (sweep against a running server), `hbm_peak.py` (achievable HBM bandwidth) |
| `profiling/` | `router_log/`: vLLM plugin that records expert routing |
| `analysis/` | Feasibility estimate, NCCL parsing, per-layout communication prediction, GPM and routing summaries |
| `results/` | Outputs and summaries (`nccl/`, `sweeps/`, `predictions/`, `profiles/`); large files (`*.bin`, `*.nsys-rep`) are not tracked |
| `logs/` | SLURM job output (not tracked) |

Weights and the container image live under `/scratch/$USER/moe-dataflow`,
not in this repo.
