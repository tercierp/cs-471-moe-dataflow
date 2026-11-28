# Plan for the final report

Paul's T2-T7 runs and the draft in `submisisons/final_report_draft.tex` cover the
original plan. This is what is left, in the order we do it: 1 first, 5 last. Each item
ends with what to update in the draft. [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) has the
background.

| # | Item | Status | Jobs left |
|---|---|---|---|
| 1 | Repeat runs: at least 3 runs everywhere, 5 for the T4 grid | 36 jobs ran; reruns for stalls and T5 prompts | 7 |
| 2 | Decode traces at batch 32 and 128 | Code: two lines | 4 |
| 3 | 4x2 all-reduce in the server's process layout | CPU-load code written; layout code not | 7 |
| 4 | TTFT order with real prompts at 32K | Code: small | 2 |
| 5 | 1024 output tokens (optional) | Code: one line | 2-6 |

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

**Settles:** the error bars (EPLB's 1-2%, T7's Ring, Tree and 8-channel differences,
TP8's lead in the T4 grid).

**Done (Nov 28):** all 36 jobs: T4 grid (12), T5 (2), T3 and T6 graphs (4), EPLB (4), T7
server (7) and probes (5), GEMM ceiling (2). `repeat_stats.py`, `aggregate.csv` and the
T3, T4 and T6 figures are up to date with them. Three things are left:
- *Stalls.* 8 points in 6 TP8 jobs contain an engine stall (about 10.3 s), including 4 of
  the 8 TP8 2x4 runs at b128_i512. `aggregate_runs.py` leaves a point out when one of its
  steps exceeds 5 s and lists it in `results/sweeps/stalls.csv` (the report's Limitations
  documents them). Three TP8 cells keep 4 stall-free runs: b128_i512 on both topologies
  and b32_i4096 on 4x2.
- *Real prompts.* Every real-prompt point failed in the 2 new T5 jobs and the 4 EPLB jobs:
  the prompt files and pandas were only on Paul's scratch. Their random-token rows are
  valid and count (T4 runs, EPLB baseline). Real-text results stay at 2 runs per layout.
- Both new GEMM ceiling runs landed on kh054, so the ceiling covers two GPUs, not three.

**Still to run:**

The stalls are DeepGEMM compiling a kernel on first use (report, Limitations). The image's vLLM can
compile them all at startup instead: `VLLM_DEEP_GEMM_WARMUP=full`, where the default
`relax` (checked in `envs.py`) picks shapes by a heuristic without guarantee. This changes
when kernels compile, not which kernels run, so the reruns stay comparable with the other
runs. The first start compiles more, so allow 90 min. A stall in these runs would mean
the warm-up misses kernels, which the report should then say.

```bash
# T4: stall-free TP8 runs; half of the TP8 2x4 runs stalled at b128_i512, so 3 there (5)
W="VLLM_DEEP_GEMM_WARMUP=full STARTUP_TIMEOUT=5400"
for i in 1 2 3; do env $W SWEEP=t4 sbatch --time=02:00:00 $E slurm/serve.sbatch TP8; done
for i in 1 2; do env $W SWEEP=t4 sbatch --time=02:00:00 $E $Q4 slurm/serve.sbatch TP8; done

# T5: our own prompt files, once, on the login node (downloads SPEED-Bench at the
# revision pinned in scratch.lock; if the dataset is gated, `hf auth login` first)
bash slurm/setup.sh prompts
for L in TP8 TEP8; do SWEEP=t5 sbatch $E slurm/serve.sbatch $L; done          # (2)
```

The prompt files match Paul's without comparing them: SPEED-Bench has not changed since
Nov 4 (v1.1, now pinned), Paul cut his prompts on Nov 23, and the image, the tokenizer
revision and the script are the same. A check for free: the new runs' real-minus-random
decode steps should fall in the ranges of Table T5.

**Analyse:**

```bash
# on Kuma, after the jobs
git add results && git commit -m "data: stall-free reruns and T5" && git push
# locally
git pull && python3 analysis/aggregate_runs.py      # stalls.csv: does a cell still need a run?
python3 analysis/repeat_stats.py                      # EPLB baseline, T7, ceilings
python3 analysis/poster_figures.py
# figures.py stops at the roofline locally (the checkpoint is on Kuma): the other figures
cd analysis && python3 -c "import figures; figures.t4(); figures.t4_winner(); figures.t3(); figures.t6()"; cd ..
# on Kuma: python3 analysis/figures.py, for the roofline with P = 1.45 PFLOP/s
```

**Then:** one pass over the report, poster and README with every item-1 number: the T4
section and its run counts, T3/T6, EPLB (3 runs each; 16 replicas crashed at 32K in all
three), T7 (model 395-411 ms, gap 24-31%, Tree, 8 channels, busy CPU), the ceilings
(P = 1.45, ridge 637) and Table T5. In `poster_figures.py`, update the roofline's
hard-coded P and `MODEL_MS`.

## 2. Decode traces at batch 32 and 128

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

## 3. 4x2 all-reduce in the server's process layout

**Settles:** why the server's 64 MiB all-reduces on 4x2 take 5.6 ms against
4.4-4.5 ms in most isolated tests (24-31% more per pass).
- T7 ruled out: NCCL's settings, alternation with compute, vLLM's NCCL wrapper, memory
  pressure.
- Busy CPUs are back in. With 32 busy loops per node, `nccl-tests` took 4.79-5.90 ms per
  64 MiB all-reduce in 4 of 5 runs (5083029, 5083030 on kh[018,027,035,054]; 5090970,
  5090971 on kh[021,073,078-079]), against 4.5 ms idle. In Paul's run (5046932) they
  slowed only sizes below 16 MiB. With 4 loops: no change in any run. This is the only
  isolated test that reproduces the server's 5.6-5.7 ms.
- `cpu_load` starts its loops in a one-task `srun` step, so Slurm may confine all 32 to one
  or two cores, and the test ranks may be pinned the same way. "32 busy cores" may in fact
  be loops sharing a core with NCCL's proxy threads. Nothing recorded which cores either
  could use.
- Untested: the process layout. Every isolated test starts one SLURM task per GPU; the
  server starts one task per node and vLLM spawns the GPU workers, so CPU binding and
  process layout differ.

**Code for the CPU load (written):**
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

## 4. TTFT order with real prompts at 32K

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

## 5. 1024 output tokens (optional)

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
