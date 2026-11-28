# Plan for the final report

Paul's T2-T7 runs and the draft in `submisisons/final_report_draft.tex` cover the
original plan. This is what is left, in the order we do it: 1 first, 6 last. Item 1's
jobs need no new code, so they go into the queue first and run while we write the code
for items 2-5. Each item ends with what to update in the draft.
[OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) has the background.

| # | Item | New code | Jobs |
|---|---|---|---|
| 1 | Repeat runs: at least 3 runs everywhere, 5 for the T4 grid | Done; reruns for stalls and T5 prompts | 36 + 7 |
| 2 | Stalls: which kernel compiles the first time a shape occurs | Done; kernel name from the log | 2 |
| 3 | Decode traces at batch 32 and 128 | Two lines | 4 |
| 4 | 4x2 all-reduce in the server's process layout | Yes | 3 |
| 5 | TTFT order with real prompts at 32K | Yes, small | 2 |
| 6 | 1024 output tokens (optional) | One line | 2-6 |

## Setup

On Kuma, in the repository, after pulling the code an item needs:

```bash
cd ~/cs-471-moe-dataflow && git pull
E=--exclude=kh026
# 4x2 jobs share a name and run one at a time: two serve jobs on one node clash on
# ports 29500 and 8000, and a probe must not share nodes with our own serve jobs.
Q4="--nodes=4 --gres=gpu:2 --job-name=moe-4x2 --dependency=singleton"
# Optional, so repeats differ in nodes: the nodes earlier runs of a configuration used.
#   E=--exclude=kh026,$(used TP8-2x4)
used() { grep -m1 -ho 'nodes=kh[^ ]*' results/sweeps/*-"$1"/env.txt | sed 's/^nodes=//' | sort -u | paste -sd, -; }
```

- A job takes 30-45 min with startup, within the default 1 h limit.
- When the watchdog resubmits a hung job, the new job loses `--exclude`, the job name
  and the dependency. Check its `env.txt`; `aggregate_runs.py` drops runs on kh026.
- Running analysis locally needs `matplotlib` for `analysis/figures.py`. Trace and
  routing analysis runs on Kuma, where the traces live on scratch.

## 1. Repeat runs

**Settles:** the error bars. Most experiments ran once or twice, so claims below about
3% rest on single runs:
- EPLB "1-2% longer";
- T7's Ring, Tree and 8-channel differences;
- TP8's 4-7% lead at the 2-run grid points.

| Experiment | Runs now | Add |
|---|---|---|
| T4 grid, 4 configurations | 5 at batch 1 and 8 with 512 inputs, 2 elsewhere | 3 per configuration (12) |
| T5 real prompts | 2 per layout | 1 per layout (2) |
| T3 co-location | 1, plus the T6 default run | 1 |
| T6 graphs to 1024 tokens | 2 | 1 |
| T6 full graphs requested | 1 | 2 |
| T6 EPLB, without and with 16 replicas | 1 each | 2 each (4) |
| T7 server, default / Ring / Tree / 8 channels (4x2) | 2 / 1 / 1 / 1 | 1 / 2 / 2 / 2 (7) |
| T7 `nccl-tests` probe (4x2) | 1 alone on its nodes | 2 |
| T7 PyTorch probe | 2 on 4x2, 1 on 2x4 | 1 on 4x2, 2 on 2x4 (3) |
| FP8 GEMM ceiling | 1 GPU (kh028) | 2 on other nodes |

**Code for the analysis (written, not yet committed):**
- `analysis/aggregate_runs.py` keeps only random-token rows. Before the fix,
  rerunning it counted the T5 jobs as T4 runs, and each T5 job's real-prompt row
  overwrote its random row for TTFT, TPOT and throughput. The committed
  `aggregate.csv` predates T5, so it is clean. With the fix, T5's random rows count as
  T4 runs (same points, same seed).
- `analysis/figures.py`:
  - Finds T3 and T6 runs by folder name (`<job>-TP8-2x4`, `-cg1024`,
    `-cg1024-cgfull`), so new runs need no edits.
  - Plots T3 and T6 as the median over runs with min-max error bars. T3 now also
    counts 5044858, a default-settings run that so far only appeared in T6.
- `analysis/poster_figures.py`: finds the T5 jobs and the T5 routing run by folder.
  The draft's T5 table comes from its `p_t5.csv`.
- New `analysis/repeat_stats.py` prints the medians and ranges the draft quotes
  without a figure: EPLB, the T7 server settings and probes, and the GEMM and HBM
  ceilings. It leaves out probes that shared their nodes.

**Submit:**

```bash
# T4 grid: 3 more runs per configuration (12)
for run in 1 2 3; do
  for L in TP8 TEP8; do
    SWEEP=t4 sbatch $E slurm/serve.sbatch $L
    SWEEP=t4 sbatch $E $Q4 slurm/serve.sbatch $L
  done
done

# T5 real prompts: 1 more per layout (2)
for L in TP8 TEP8; do SWEEP=t5 sbatch $E slurm/serve.sbatch $L; done

# T3 and T6 CUDA graphs, TP8 2x4 (4)
SWEEP=t3 sbatch $E slurm/serve.sbatch TP8
CG_MAX=1024 SWEEP=t3 sbatch $E slurm/serve.sbatch TP8
for i in 1 2; do CG_MAX=1024 CG_MODE=FULL SWEEP=t3 sbatch $E slurm/serve.sbatch TP8; done

# T6 EPLB, TEP8 2x4 (4)
for i in 1 2; do
  EPLB=1 SWEEP=t5 sbatch $E slurm/serve.sbatch TEP8
  EPLB=1 EPLB_REDUNDANT=16 SWEEP=t5 sbatch $E slurm/serve.sbatch TEP8
done

# T7 server traces, TP8 4x2 (7)
T7=1 TORCH_PROFILE=1 SWEEP=trace sbatch $E $Q4 slurm/serve.sbatch TP8
for i in 1 2; do
  T7=1 TORCH_PROFILE=1 SWEEP=trace NCCL_ALGO=Ring sbatch $E $Q4 slurm/serve.sbatch TP8
  T7=1 TORCH_PROFILE=1 SWEEP=trace NCCL_ALGO=allreduce:tree sbatch $E $Q4 slurm/serve.sbatch TP8
  T7=1 TORCH_PROFILE=1 SWEEP=trace NCCL_MIN_NCHANNELS=8 sbatch $E $Q4 slurm/serve.sbatch TP8
done

# T7 probes (5): nccl-tests on 4x2, PyTorch probe on 4x2 and 2x4
for i in 1 2; do sbatch $E --job-name=moe-4x2 --dependency=singleton slurm/ar_probe.sbatch; done
sbatch $E --nodes=4 --ntasks-per-node=2 --gres=gpu:2 --job-name=moe-4x2 --dependency=singleton slurm/ar_interleave.sbatch
for i in 1 2; do sbatch $E slurm/ar_interleave.sbatch; done

# FP8 GEMM ceiling on two more nodes (2); results/gemm/<job>-<node>.jsonl names the node
for i in 1 2; do sbatch --exclude=kh026,kh028 slurm/gemm_peak.sbatch; done
```

**Analyse, on Kuma:**

```bash
python3 analysis/aggregate_runs.py           # after the fix above
# New runs only: Paul's have trace_summary.csv already, and their torch links point to his scratch.
for d in results/sweeps/*-t7*-torchprof; do [[ -e $d/trace_summary.csv ]] || python3 analysis/trace_breakdown.py "$d"; done
# Keep only probe runs alone on their nodes: no other job under "running jobs".
grep -A3 'running jobs' results/nccl/*-4x2-t7/env.txt results/nccl/*-interleave.env.txt
git add results && git commit -m "data: repeat runs" && git push
```

In 5046410, a serve job started on two of the probe's nodes partway through. Every
condition after Tree then ran far slower than in the clean run (the repeated default:
27.2 against 4.5 ms per 64 MiB).

**Then, locally:**

```bash
git pull && python3 analysis/figures.py && python3 analysis/poster_figures.py
python3 analysis/repeat_stats.py     # EPLB, T7 and ceilings: medians and ranges for the text
```

Update the numbers and run counts in the draft. Call a T4 winner only where all ranges
separate.

**Results (Nov 28).** All 36 jobs ran (the first attempt failed at `serve.sbatch`'s
unguarded `NCCL_ALGO`, fixed). Two problems:
- *Stalls.* 8 points in 6 TP8 jobs contain an engine stall (about 10.3 s), including 4 of
  the 8 TP8 2x4 runs at b128_i512. `aggregate_runs.py` now leaves a point out when one of
  its steps exceeds 5 s (no step falls between 2 and 9 s) and lists it in
  `results/sweeps/stalls.csv`. Three TP8 cells keep 4 stall-free runs: b128_i512 on both
  topologies and b32_i4096 on 4x2.
- *Real prompts.* Every real-prompt point failed in the 2 new T5 jobs and the 4 EPLB jobs:
  the prompt files and pandas were only on Paul's scratch. Their random-token rows are
  valid and count (T4 runs, EPLB baseline). Real-text results stay at 2 runs per layout.
- Both new GEMM ceiling runs landed on kh054, so the ceiling covers two GPUs, not three.

**Still to run:**

```bash
# T4: stall-free TP8 runs; half of the TP8 2x4 runs stalled at b128_i512, so 3 there (5)
for i in 1 2 3; do SWEEP=t4 sbatch $E slurm/serve.sbatch TP8; done
for i in 1 2; do SWEEP=t4 sbatch $E $Q4 slurm/serve.sbatch TP8; done

# T5: our own prompt files, once, on the login node (downloads SPEED-Bench at the
# revision pinned in scratch.lock; if the dataset is gated, `hf auth login` first)
git pull && bash slurm/setup.sh prompts
for L in TP8 TEP8; do SWEEP=t5 sbatch $E slurm/serve.sbatch $L; done          # (2)
```

The files match Paul's without comparing them: SPEED-Bench has not changed since
Nov 4 (v1.1, now pinned), Paul cut his prompts on Nov 23, and the image, the tokenizer
revision and the script are the same. A check for free: the new runs' real-minus-random
decode steps should fall in the ranges of Table T5.

`stalls.csv` after these runs shows whether a cell needs one more.

## 2. Stalls: which kernel compiles the first time a shape occurs

**Settles:** the cause of the 10-11 s engine steps (Limitations). The step logs show
that each stall was the first step of its size in its job and that no repeated size
stalled, so it is a one-time compile or autotune. Not yet known:
- which kernel;
- whether a disk cache keeps it across jobs. Later T3 runs did not stall.

A clue from the existing runs: the first 257-token mixed step stalled in T3 run
5035121 (11 s) but not in the later run 5044858, which points to a disk cache.

**Code (written, not yet committed):**
- `benchmarks/sweep.py`: a `stall` set. It runs b128_i512_o128 and b32_i4096_o128
  twice in a row on the same server (`_pass1`, `_pass2`), and also keeps each
  warm-up's steps (`<name>.warmup.steps.csv`), in case the compile falls there.
- `slurm/serve.sbatch` and `slurm/env.sh`:
  - `COLD_CACHE=1` starts every compile and autotune cache empty, in
    `$PROJECT_SCRATCH/jit-cache/<job>`: Triton, vLLM, Inductor and DeepGEMM there,
    FlashInfer node-local and seeded from there. The run folder gets `-cold`. At the
    end of the job, node 0's FlashInfer builds are copied there.
  - `CACHE_FROM=<job>` starts from that job's caches. The run folder gets `-warm`.
  - Both turn on `TRITON_PRINT_AUTOTUNING=1`, `TORCH_LOGS=recompiles` and
    `DG_JIT_DEBUG=1`, and raise the startup watchdog to 90 min, since a cold start
    recompiles everything. Check in the first job's log that the image honours these
    variables.
  - `aggregate_runs.py` skips both suffixes.
- New `analysis/stalls.py`: steps over 5 s, whether each was the first of its size,
  and with `--log` the server log lines just before each stalled step. On the existing
  runs it reproduces the draft's numbers.

**Submit, TP8 2x4:**

```bash
# Job A: empty caches; expect a stall in pass 1 (or its warm-up) and none in pass 2
A=$(COLD_CACHE=1 SWEEP=stall sbatch --parsable --time=02:00:00 $E slurm/serve.sbatch TP8)
# Job B: job A's caches; shows whether the stall is gone in a new job
CACHE_FROM=$A SWEEP=stall sbatch --time=02:00:00 $E --dependency=afterok:$A slurm/serve.sbatch TP8
```

If the watchdog resubmits job A, job B never starts (`afterok`). Cancel it and submit
it again with `CACHE_FROM=<the new A>`.

**Analyse, on Kuma:**

```bash
python3 analysis/stalls.py results/sweeps/$A-TP8-2x4-cold --log logs/moe-serve-$A.out
python3 analysis/stalls.py results/sweeps/<B>-TP8-2x4-warm --log logs/moe-serve-<B>.out
```

**Then:** name the kernel in Limitations. If a warm cache removes the stall, say that
the benchmark's warm-up did not cover every mixed shape. The two stall-flagged T4
cells get clean runs from item 1.

**Results (Nov 28), jobs 5091690 (cold) and 5091702 (warm), TP8 2x4, kh[003,020]:**
- Cold: 8 steps of 1.0-3.7 s, all the first of their size: 6 of the 17 first mixed sizes
  over 256 tokens, and the first single prefills in the warm-ups. None of 192 repeated
  sizes. Pass 2: none.
- Warm, from the cold job's caches: no step over 1 s.
- The cold job's long steps have the same sizes as the 10.3 s stalls of T4 job 5090902
  (624, 728, 1159 and 413 tokens). So the stall is a compile on the first use of a step
  size, cached on disk. Why it takes 2 s with the caches on scratch and 10 s in normal
  runs (caches in `$HOME` and node-local `/tmp`) is not known.
- Still open: which kernel. One command, no job:

```bash
python3 analysis/stalls.py results/sweeps/5091690-TP8-2x4-cold --ms 1000 --log logs/moe-serve-5091690.out
```

## 3. Decode traces at batch 32 and 128

**Settles:** H1 for decode at every batch we test, measured rather than inferred from
step times, and TEP8's waiting at large batches. Removes a limitation.

**Code:**
- Add `(32, 512, 128)` and `(128, 512, 128)` to the `trace` set in
  `benchmarks/sweep.py`.
- Add the two points to `POINTS` in `analysis/figures.py`.
- Check that the 30 profiled steps fall on full-batch decode steps at batch 128.

**Submit:**

```bash
for L in TP8 TEP8; do
  TORCH_PROFILE=1 SWEEP=trace sbatch $E slurm/serve.sbatch $L
  TORCH_PROFILE=1 SWEEP=trace sbatch $E $Q4 slurm/serve.sbatch $L
done
```

These also re-trace the four existing points. `figures.py` uses the newest trace per
configuration.

**Analyse, on Kuma, then locally:**

```bash
for d in results/sweeps/<new jobs>-*-torchprof; do python3 analysis/trace_breakdown.py "$d"; done
python3 analysis/roofline.py
git add results && git commit -m "data: decode traces at batch 32 and 128" && git push
# locally
git pull && python3 analysis/figures.py
```

**Then:** the breakdown and roofline figures, and the H1 text. Drop the "decode traces
at batch 32 and 128 were left out" limitation.

## 4. 4x2 all-reduce in the server's process layout

**Settles:** why the server's 64 MiB all-reduces on 4x2 take 5.6 ms against
4.4-4.5 ms in every isolated test (24-29% more per pass).
- T7 ruled out: NCCL's settings, alternation with compute, vLLM's NCCL wrapper, memory
  pressure.
- Busy CPUs are back in. With 32 busy loops per node, `nccl-tests` took 5.90 and 5.63 ms
  per 64 MiB all-reduce in the two new runs (5083029, 5083030, both on
  kh[018,027,035,054]), against 4.5 ms idle. In Paul's run on other nodes they slowed only
  sizes below 16 MiB. With 4 loops: no change in any run. This is the only isolated test
  that reproduces the server's 5.6-5.7 ms.
- `cpu_load` starts its loops in a one-task `srun` step, so Slurm may confine all 32 to one
  or two cores, and the test ranks may be pinned the same way. "32 busy cores" may in fact
  be loops sharing a core with NCCL's proxy threads. Nothing recorded which cores either
  could use.
- Untested: the process layout. Every isolated test starts one SLURM task per GPU; the
  server starts one task per node and vLLM spawns the GPU workers, so CPU binding and
  process layout differ.

**Code for the CPU load (written, not yet committed):**
- `slurm/ar_probe.sbatch`: adds 8 and 16 busy loops (`cpu8`, `cpu16`). Writes `cores.txt`
  (the cores each test rank and each node's loops may use), `windows.csv` (when each
  condition ran), and names NCCL's threads (`NCCL_SET_THREAD_NAME=1`).
- New `benchmarks/cpu_sample.py`, started on every node by the probe and by `CPU_LOG=1`
  serve runs (during the sweep, suffix `-cpulog`). It samples once per second: busy cores
  per node, our busy time, our threads over 0.2 of a core with the core each ran on, and the
  cores each of our processes may use. Host Python, outside the container.
- New `analysis/cpu_load.py`: per measured run or probe condition and node, busy cores,
  the busiest threads (worker main threads, NCCL's proxy threads), where they ran and
  where they could run.
- Tested on a fake `/proc` only: the first real run shows whether host `python3` exists on
  the compute nodes (if not, it falls back to the container).

**Code for the process layout (not written):** `benchmarks/ar_interleave.py` and
`slurm/ar_interleave.sbatch`:
- A mode that starts one task per node and spawns one process per GPU, as vLLM does,
  with the server's NCCL environment.
- The job runs both modes, so both use the same nodes.
- Both modes log `NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH` to
  `results/nccl/<job>-<NxG>-interleave-nccl/`, which shows CPU affinity, rings and
  the NIC of each channel.

**Submit:**

Already submitted on Nov 27, before the code above: 2 probe runs off
kh[018,027,035,054] (no `cpu8`/`cpu16`, no core lists):
`sbatch --exclude=kh026,kh018,kh027,kh035,kh054 --job-name=moe-4x2 --dependency=singleton slurm/ar_probe.sbatch`.

```bash
# CPU load: the probe with 8 and 16 busy loops, core lists and the sampler (2)
for i in 1 2; do sbatch $E --job-name=moe-4x2 --dependency=singleton slurm/ar_probe.sbatch; done
# CPU load of the server during an 8192-token pass, untraced (the profiler adds CPU work),
# on 4x2 and on 2x4, where the model holds (2)
CPU_LOG=1 SWEEP=trace sbatch $E $Q4 slurm/serve.sbatch TP8
CPU_LOG=1 SWEEP=trace sbatch $E slurm/serve.sbatch TP8

# the probe in both layouts on 4x2, and on 2x4 to compare NCCL's rings
sbatch $E --nodes=4 --ntasks-per-node=2 --gres=gpu:2 --job-name=moe-4x2 --dependency=singleton slurm/ar_interleave.sbatch
sbatch $E slurm/ar_interleave.sbatch
# a server trace that logs NCCL's setup, to compare with the probe's
NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,TUNING T7=1 TORCH_PROFILE=1 SWEEP=trace sbatch $E $Q4 slurm/serve.sbatch TP8
```

**Analyse, on Kuma:**

```bash
# CPU load
python3 analysis/repeat_stats.py                     # nccl-tests cpu4/8/16/32, all probe runs
python3 analysis/cpu_load.py results/nccl/<probe job>-4x2-t7 --window cpu
python3 analysis/cpu_load.py results/sweeps/<job>-TP8-4x2-cpulog --window i8192
python3 analysis/cpu_load.py results/sweeps/<job>-TP8-2x4-cpulog --window i8192
grep -m1 -E 'b1_i8192_o1' results/sweeps/<job>-TP8-4x2-cpulog/summary.csv   # pass still slow?

cat results/nccl/<job>-4x2-interleave.jsonl     # all-reduce time per layout
P='Setting affinity|NET/IB : Using|via NET|Ring 00'
grep -h -E "$P" results/nccl/<job>-4x2-interleave-nccl/*.log
grep -h -E "$P" logs/moe-4x2-<server job>.out
```

The GRAPH logs on both topologies also show how much of each ring stays on NVLink,
which the draft gives as the reason 2x4 all-reduces are faster.

**Then:**
- CPU load: if the server keeps as many cores busy as the loops that slowed
  `nccl-tests`, or a worker thread shares a core with NCCL's proxy threads (same core in
  `ran on`, or a narrow `allowed` list), CPU contention is the cause: say so in T7, and
  test it by giving the server's step more cores (`srun --cpu-bind=none`). If the server
  keeps few cores busy and NCCL's threads run alone, CPU load stays ruled out. Either way,
  fix the draft's "busy loops on all 32 cores" if `cores.txt` shows fewer.
- If the server's layout reproduces 5.6 ms, vary the CPU binding to find the part
  that matters (`srun --cpu-bind=none`, `cores`, `map_ldom`), and give the cause in T7.
- If it does not, the draft's "unexplained" stands.

## 5. TTFT order with real prompts at 32K

**Settles:** why TTFT is 7-11% shorter with real prompts at batch 8 with 32K inputs.
The GPU work is the same, and only the order of first tokens differs.

**Code:**
- `benchmarks/sweep.py`:
  - `--save-detailed` on `vllm bench serve`, for per-request TTFT.
  - The log timestamp of each engine step in the steps CSV.
  - A `ttft32k` set with only b8_i32768_o128, random then real on the same server, as
    in T5. Run folders get `-ttft`.
- New `analysis/ttft_order.py`: per request, TTFT with random tokens and with real
  text, against the engine steps by log time.

**Submit:**

```bash
for L in TP8 TEP8; do SWEEP=ttft32k sbatch $E slurm/serve.sbatch $L; done
```

**Analyse:**

```bash
python3 analysis/ttft_order.py results/sweeps/<job>-TP8-2x4-ttft
python3 analysis/ttft_order.py results/sweeps/<job>-TEP8-2x4-ttft
```

**Then:** say in the T5 paragraph which requests start earlier with real text and why.

## 6. 1024 output tokens (optional)

**Settles:** the "output length" limitation: whether TPOT and TP8's small-batch lead
hold when decode makes up most of each request.

**Code:** an `o1024` set with `(b, 512, 1024)` for b = 1, 8, 32, 128 in
`benchmarks/sweep.py`.

**Submit (1 run per layout; repeat 3 times for error bars):**

```bash
for L in TP8 TEP8; do SWEEP=o1024 sbatch $E slurm/serve.sbatch $L; done
```

**Analyse:** `python3 analysis/aggregate_runs.py`. The points are part of the
configured grid (output 1024), so they aggregate like T4.

The first item to cut.
