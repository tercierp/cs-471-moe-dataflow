# moe-dataflow

CS471 project (EPFL): data-movement and communication overheads of serving a
large Mixture-of-Experts LLM across multiple GPU nodes.

Model: **GLM-5.3-Flash** (321B total / 18B active, FP8, 328 GB checkpoint).
Its 45 layers mix 34 Kimi Delta Attention (KDA) layers with 11 sparse MLA
layers, and each MoE layer routes a token to 8 of 288 experts. The weights do
not fit on one 4-GPU node, so every run crosses nodes.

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

## Getting started

```bash
bash slurm/setup.sh                      # submits image build job, downloads + verifies weights (scratch.lock)
sbatch slurm/serve.sbatch TP8            # 2x4 bring-up and smoke request
sbatch --nodes=4 --gres=gpu:2 slurm/serve.sbatch TP4xPP2   # 4x2 topology
python analysis/feasibility.py           # which sweep points fit in HBM
```

Paths and SLURM settings live in [slurm/env.sh](slurm/env.sh). The serving
image is `vllm/vllm-openai:glm53-flash`, as the vLLM recipe requires for
NVIDIA until support reaches the standard image.

## Layout

| Path | Contents |
|------|----------|
| `proposal/` | LaTeX source of the proposal |
| `configs/` | Sweep matrix |
| `slurm/` | Setup, serving and sweep job scripts |
| `benchmarks/` | Offline fixed-batch runs and serving-path co-location test |
| `profiling/` | Nsight Systems / Nsight Compute wrappers, router logging |
| `analysis/` | Feasibility estimate and scripts turning results into the Eq. 1 breakdown |
| `results/` | Raw outputs (`nccl/`, `sweeps/`, `profiles/`); large files stay on scratch |
| `logs/` | SLURM job output (not tracked) |

Weights and the container image live under `/scratch/$USER/moe-dataflow`,
not in this repo.
