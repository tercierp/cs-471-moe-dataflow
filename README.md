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

## Results

Status on 2026-11-09. TP8 and TEP8 on both topologies, 3 runs per configuration
(4 for TEP8 2x4 prefill). Regenerate the numbers with
`python analysis/aggregate_runs.py`.

No run shared its nodes with another job when it started or ended (the
snapshots in each `env.txt`). Some configurations repeated on the same nodes: all
four TEP8 2x4 prefill runs ran on kh[021,078], two of the three TP8 2x4 prefill
runs on kh[021,030], and the three TEP8 4x2 prefill runs on kh011–013 plus one
other node, so their ranges leave out node-to-node variation.

Each cell is the median over runs of each run's median, with the min–max over
runs in brackets; throughput uses the harmonic mean. A single value is one run.
Runs on node kh026 are left out (see Platform findings). "Predicted comm" is the
time of the 90 all-reduces in a forward pass from `analysis/predict_comm.py`; the
model adds collectives one after the other and ignores any overlap with compute.

**Decode step**, preliminary runs (`SWEEP=smoke`), 512 input and 128 output tokens:

| Configuration | Runs | Batch 1 (ms) | Batch 8 (ms) | Batch 8 throughput (tokens/s) | Predicted comm share, batch 1 / 8 |
|---|---|---|---|---|---|
| TP8 2x4 | 3 | 9.45 (9.38–9.49) | 14.31 (14.30–14.34) | 441 (428–459) | 26% / 28% |
| TEP8 2x4 | 3 | 10.24 (10.24–10.36) | 15.84 (15.77–15.89) | 413 (406–423) | 24% / 25% |
| TP8 4x2 | 3 | 11.01 (10.58–11.23) | 15.90 (15.44–16.16) | 394 (389–400) | 37% / 36% |
| TEP8 4x2 | 3 | 11.94 (11.71–11.94) | 17.41 (17.20–17.52) | 364 (360–366) | 34% / 33% |

**Prefill step**, batch 1, output 1, in ms:

| Pass tokens | Predicted comm 2x4 | TP8 2x4 (3 runs) | TEP8 2x4 (4 runs) | Predicted comm 4x2 | TP8 4x2 (3 runs) | TEP8 4x2 (3 runs) |
|---|---|---|---|---|---|---|
| 512 | 31 | 138 (127–140) | 124 (122–125) | 32 | 136 (129–142) | 123 (121–125) |
| 2048 | 68 | 152 (149–153) | 147 (145–148) | 104 | 207 (205–208) | 201 (200–202) |
| 4096 | 111 | 254 (253–254) | 250 (248–252) | 201 | 386 (382–391) | 382 (378–387) |
| 8192 | 200 | 456 (456–457) | 453 (451–455) | 399 | 750 (745–762) | 751 (746–762) |

**NCCL all-reduce over 8 GPUs**, two runs per topology, excluding the run on kh026:

| Topology | 128 MB time (ms) | Fitted bandwidth (GB/s) | Small-message overhead (µs) |
|---|---|---|---|
| 2x4 | 4.2 | 34 | 21 |
| 4x2 | 8.8–9.6 | 14–15 | 35 |

**Expert routing**, TP8 2x4 router run (288 experts; timings of that run are not
valid, but routing is). Imbalance is the busiest of 8 GPUs under TEP8 relative to
an even share.

| Pass tokens | Distinct experts (mean) | Imbalance |
|---|---|---|
| 1 | 8 | 2.57 |
| 8 | 46 | 1.55 |
| 512 | 209 | 1.12 |
| 3074 | 269 | 1.04 |

Other measurements: achievable HBM bandwidth on one GPU is 2.0 TB/s (copy) and
2.28 TB/s (read); the KV cache holds 3.44M tokens under TP8 and 3.41M under TEP8.

### Initial insights

"Separated" means no run of one configuration overlaps any run of the other. With
3 vs 3 runs that happens by chance with probability 0.1 (0.06 for 3 vs 4), so
these are indications, not significance tests.

- **Communication is a large minority of a decode step:** a predicted 26–28% for
  TP8 on 2x4 and 36–37% on 4x2.
- **4x2 is slower than 2x4, and the model fits decode better than prefill.** TP8
  decode takes 11–17% longer on 4x2 (+1.6 ms measured, +1.7 ms predicted).
  Prefill from 2048 tokens up takes 1.36–1.64× as long (+293 ms measured at 8192
  tokens, +199 ms predicted). TEP8 behaves the same way. All of these are
  separated in all runs.
- **Prefill is not only communication.** Predicted communication is 44–46% of the
  step on 2x4 and 50–53% on 4x2 from 2048 tokens up. The remainder is about
  90–110 ms at 512 tokens and grows with pass size, to about 255 ms at 8192 tokens
  on 2x4. On 4x2 it is 95–100 ms larger at 8192 tokens although the computation
  is the same, so the model underestimates inter-node cost for large messages there.
- **TEP8 is 8–11% slower than TP8 in decode on both topologies,** separated in all
  runs, although its collective schedule is the same. From 2048 prefill tokens up
  it is within 4% of TP8. Falling expert imbalance fits the prefill result, but the
  decode penalty does not shrink from batch 1 to 8 (8% to 11% on 2x4) while
  imbalance falls from 2.57 to 1.55, so the cause is still open. At 512 tokens
  TEP8 is about 10% faster in the prefill runs but within 3% in the preliminary
  runs, so we make no claim there.
- **HBM bandwidth does not look like the decode limit:** GPU DRAM activity averages
  4–6% in decode sweep points (1 s samples, idle time included).
- **Decode touches few experts and prefill most of them:** 16% of the 288 at batch 8,
  against 73% at 512 tokens and 93% at 3074.

### Platform findings

- **Pipeline parallelism does not run for this model.** TP4×PP2 fails at model
  load: workers of the second pipeline stage raise
  `KeyError: 'layers.11.self_attn.fused_qkv_a_proj.weight'`. vLLM's GLM-5.3-Flash
  implementation states that pipeline parallelism is gated off, so PP layouts
  cannot run without patching vLLM. TP2×PP4 was not run, but the same model code
  applies.
- **Node kh026 slows large transfers.** All 5 prefill runs that included it were
  slow and all 13 without it were fast (TP8 2x4 at 8192 tokens: 886–897 vs 456–457 ms).
  The gap grows with pass size and is absent at 512 tokens. The NCCL run that was
  2.8× slower also included kh026. The cause is unknown and its links report full
  speed. We noticed this after the runs, so `aggregate_runs.py` excludes these 6
  runs explicitly and prints them; new jobs use `--exclude=kh026`. Four later
  TEP8 2x4 runs on other nodes took 451–455 ms at 8192 tokens, against 885–887 ms
  for the two that included kh026.
- **Serve jobs sometimes hang until the time limit:** 8 of 35 repeat jobs (6 of 17
  on 4x2, 2 of 18 on 2x4). The log we read stops at the first of 35 CUDA graph
  captures during startup, and hung jobs write no measurements. A fixed set of
  GPUs stays at 100% and the rest at 0%. There are no NCCL warnings, no single
  node explains it, and the cause is not established. Finished jobs took about
  20 minutes at most, so these sweeps use `--time=00:30:00`.

### Failed and excluded runs

Every job that failed or was left out of the tables above. Jobs cancelled before
they started are not listed. "Preliminary" is `SWEEP=smoke`.

| Jobs | Run | What happened | Data used |
|---|---|---|---|
| 4847579 | NCCL baseline, 4x2 | 2.8× slower than the other two 4x2 baselines; included kh026 | No; the predictions use 4861763 |
| 4861750 | TEP8 2x4, preliminary | Cancelled after 4 minutes | None produced |
| 4861752, 4861764, 4861766, 4861767, 4861769 | Preliminary (TP8 and TEP8, both topologies) and the first router run | Every point failed: the benchmark client could not load the tokenizer offline because the Hugging Face cache lacked `refs/main`. Fixed on Kuma | None produced |
| 4861768 | TP4xPP2 2x4, preliminary | `KeyError` at model load (pipeline parallelism, above) | None produced |
| 4861883, 4861884 | TP8 and TEP8 4x2, preliminary | Ran at the same time on the same nodes and clashed on port 29500; rerun one at a time as 4861948 and 4861949 | None produced |
| 4861880 | TEP8 2x4, preliminary | Completed, on kh026 | Excluded |
| 4865786, 4865787, 4865788, 4865790, 4865792 | Prefill: TEP8 2x4 (2), TEP8 4x2, TP8 2x4 (2) | Completed, on kh026; about 2× slower at large prefill | Excluded |
| 4865758, 4865760, 4865764, 4874530 | Preliminary: TP8 4x2, TEP8 4x2 (3) | Hung at startup until the time limit | None produced |
| 4865789, 4865791, 4865794, 4874524 | Prefill: TP8 4x2, TEP8 4x2, TEP8 2x4, TP8 2x4 | Hung at startup until the time limit | None produced |
| 4998264, 5035121, 5035189, 5036924, 5036925, 5090902, 5090905, 5090906, 5109711 | Grid, T3 and T5 | One engine step of 10-11 s in 11 points: DeepGEMM compiling a kernel on first use | Grid and T5 points left out (`results/sweeps/stalls.csv`); the T3 probe enters only through a median of 12 |
| 5044857 | EPLB with 16 replicas | CUDA error before serving | None produced |
| 5045190, 5090921, 5090923 | EPLB with 16 replicas | Server crashed at the 32K point, which is logged as ok with no requests | All points but 32K |
| 5090913, 5090914, 5090920, 5090921, 5090922, 5090923 | T5 and EPLB | Every real-prompt point failed: the prompt files were on another user's scratch | Random-token points only |
| 5046410 | T7 probe, 4x2 | Shared its nodes with other jobs | Excluded |
| 5109642, 5109643, 5109644, 5109645 | Grid reruns, TP8 2x4 | Cancelled 1-5 minutes after starting | None produced |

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
# Bring-up and one smoke request
sbatch slurm/serve.sbatch TP8                              # 2x4
sbatch --nodes=4 --gres=gpu:2 slurm/serve.sbatch TP4xPP2   # 4x2

# Communication baseline (results/nccl/)
sbatch slurm/comm_baseline.sbatch                                              # 2x4
sbatch --nodes=4 --ntasks-per-node=2 --gres=gpu:2 slurm/comm_baseline.sbatch   # 4x2

# Sweeps (results/sweeps/); SWEEP is smoke, grid, prefill or all
SWEEP=smoke sbatch slurm/serve.sbatch TP8
SWEEP=grid sbatch --time=06:00:00 slurm/serve.sbatch TP8
# Every job builds all DeepGEMM kernels at startup (VLLM_DEEP_GEMM_WARMUP=full, the
# default in serve.sbatch): otherwise the first step of a new size can stall about 10 s
# while one compiles (report, Limitations). The analysis counts only these runs.

# Expert routing (results/sweeps/<job>-<layout>-<NxG>-router/). The server runs
# eagerly so that Python hooks fire on every step: its timings are not valid.
ROUTER_LOG=1 SWEEP=smoke sbatch slurm/serve.sbatch TP8

# Analysis
python analysis/parse_nccl.py                                   # results/nccl/nccl_tidy.csv, nccl_fits.csv
python analysis/predict_comm.py                                 # results/predictions/
python analysis/aggregate_runs.py                               # repeated runs: results/sweeps/aggregate.csv, comparisons.csv; points with a step over 5 s go to stalls.csv
python analysis/repeat_stats.py                                 # EPLB, T7 and roofline ceilings over repeated runs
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
