# Plan for the final report

Paul's T2-T7 runs and the draft in `submisisons/final_report_draft.tex` cover the
original plan. This is what is left, in the order we do it: 1 first, 4 last. Each item
ends with what to update in the draft. [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) has the
background.

| # | Item | Status | Jobs left |
|---|---|---|---|
| 1 | Decode traces at batch 32 and 128 | Code: two lines | 4 |
| 2 | 4x2 all-reduce in the server's process layout | CPU-load code written; layout code not | 7 |
| 3 | TTFT order with real prompts at 32K | Code: small | 2 |
| 4 | 1024 output tokens (optional) | Code: one line | 2-6 |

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

## 1. Decode traces at batch 32 and 128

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

## 2. 4x2 all-reduce in the server's process layout

**Settles:** why the server's 64 MiB all-reduces on 4x2 take 5.6 ms against
4.4-4.5 ms in most isolated tests (21-31% more per pass).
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
  keeps few cores busy and NCCL's threads run alone, CPU load is ruled out. Either way,
  fix the draft's "busy loops on all 32 cores" if `cores.txt` shows fewer.
- If the server's layout reproduces 5.6 ms, vary the CPU binding to find the part
  that matters (`srun --cpu-bind=none`, `cores`, `map_ldom`), and give the cause in T7.
- If it does not, the draft's "unexplained" stands.

## 3. TTFT order with real prompts at 32K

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

## 4. 1024 output tokens (optional)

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
