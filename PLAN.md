# Plan for the final report

What is left for the draft in `submisisons/final_report_draft.tex`, in order: 1 first,
5 last. Each item ends with what to update in the draft.
[OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) has the background.

| # | Item | Status | Jobs left |
|---|---|---|---|
| 1 | Every vLLM experiment again, with full DeepGEMM warm-up | Running; next: analyse | 0 |
| 2 | Traces, at batch 32 and 128 too (replaces the deleted T2 traces) | Code written; next: submit | 4 |
| 3 | 4x2 all-reduce in the server's process layout | Code written; next: submit | 7 |
| 4 | TTFT order with real prompts at 32K | Code written; next: submit | 2 |
| 5 | 1024 output tokens (optional) | Code: one line | 2-6 |

## Setup

On Kuma, in the repository, after pulling the code an item needs:

```bash
cd ~/cs-471-moe-dataflow && git pull
E=--exclude=kh026
# 4x2 jobs share a name and run one at a time: two serve jobs on one node clash on
# ports 29500 and 8000, and a probe must not share nodes with our own serve jobs.
Q4="--nodes=4 --gres=gpu:2 --job-name=moe-4x2 --dependency=singleton"
```

- A job takes 30-45 min with startup, within the default 1 h limit.
- When the watchdog resubmits a hung job, the new job keeps `--exclude` and the job
  name, and a `moe-4x2` job stays one at a time.
- Running analysis locally needs `matplotlib` for `analysis/figures.py`. Trace and
  routing analysis runs on Kuma, where the traces live on scratch.

## 1. Every vLLM experiment again, with full DeepGEMM warm-up

**Why:** every vLLM number in the report from one configuration, with 5 runs per T4 point
and layout and 3 per other setting. The 62 jobs from 5116430 are submitted. Only runs in
`results/sweeps` with full warm-up recorded count (`analysis/run_filter.py`).

**Next:**

1. While they run: if a run fails a point, submit one more of that setting (Setup's `$E`,
   and `$Q4` on 4x2). The first runs by job ID count.

2. Analyse, once all jobs are done (not before: the analysis would find partial data).

   ```bash
   # on Kuma
   for d in results/sweeps/*-TP8-4x2-t7*-torchprof; do   # the 12 new T7 traces
     grep -qs deep_gemm_warmup=full "$d/env.txt" && python3 analysis/trace_breakdown.py "$d"
   done
   git add results && git commit -m "data: warm-up reruns" && git push
   # locally
   git pull && python3 analysis/aggregate_runs.py && python3 analysis/repeat_stats.py
   python3 analysis/poster_figures.py
   cd analysis && python3 -c "import figures; figures.t4(); figures.t4_winner(); figures.t3(); figures.t6()"; cd ..
   # the new 4x2 baselines are the only 4x2 ones in results/nccl: Table 1 and the model
   python3 analysis/parse_nccl.py && python3 analysis/predict_comm.py
   ```

3. Replace the report's and poster's numbers (T3 to T7, Table 1, abstract, conclusion,
   T5's caption) and remove the red pending note in the Measurement protocol.

## 2. Traces at batch 32 and 128 too, replacing the T2 traces

**Settles:** the breakdown and roofline figures, which need traces again: the T2 traces
are deleted. Also H1 for decode at every batch we test, measured rather than inferred
from step times, and TEP8's waiting at large batches. Removes a limitation.

**Code (written):** a `t2` set in `benchmarks/sweep.py` (the `trace` set's four points
plus decode at batch 32 and 128; T7 keeps `trace`). `analysis/figures.py` takes the T2
traces by their `t2` record, the first run per point, and plots all six points. The
profiler keeps 30 steps per point: 26 and 20 of them are full-batch decode at batch 32
and 128 (checked on the T4 runs), enough for the summary.

**Submit:**

```bash
for L in TP8 TEP8; do
  TORCH_PROFILE=1 SWEEP=t2 sbatch $E slurm/serve.sbatch $L
  TORCH_PROFILE=1 SWEEP=t2 sbatch $E $Q4 slurm/serve.sbatch $L
done
```

These trace the four T2 points again, with full warm-up, and the two new ones. They can
go in while item 1 runs: the 4x2 ones queue behind item 1's 4x2 jobs.

**Analyse, on Kuma, then locally:**

```bash
for d in $(ls -d results/sweeps/*-torchprof | grep -v -- -t7); do python3 analysis/trace_breakdown.py "$d"; done
python3 analysis/roofline.py
cd analysis && python3 -c "import figures; figures.roofline()"; cd ..   # the checkpoint is on Kuma
git add results && git commit -m "data: traces at batch 32 and 128" && git push
# locally
git pull && python3 analysis/figures.py
```

**Then:** the breakdown and roofline figures, the T2 and roofline numbers, and the H1
text. Drop the "decode traces at batch 32 and 128 were left out" limitation.

## 3. 4x2 all-reduce in the server's process layout

**Settles:** why the server's 64 MiB all-reduces on 4x2 take 5.6 ms against 4.4-4.5 ms
in isolated tests (open question 3): busy CPUs, or the process layout.
- The CPU-load probe ran its loops in a one-task `srun` step, so Slurm may have confined
  them to one or two cores; nothing recorded which cores the loops or NCCL's threads used.
- Every isolated test starts one SLURM task per GPU; the server starts one task per node
  and vLLM spawns the GPU workers.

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

**Code for the process layout (written):** `LAUNCH_TEST=1` on `slurm/ar_interleave.sbatch`
runs the probe twice on the same nodes: one task per GPU (`--launch task`), then one task
per node that spawns one process per GPU, as vLLM starts its workers (`--launch spawn`).
- Each prints the cores every rank may use, and NCCL logs its CPU affinity, rings and NICs
  (`INIT,NET,GRAPH`) per process.
- Results: `results/nccl/<job>-<NxG>-launch.jsonl` and `-launch-nccl/{task,spawn}/`. The
  name keeps them out of item 1's probe summary, and without `LAUNCH_TEST` the probe runs as
  before, so item 1's queued probes are unchanged.
- Tested with a stubbed `torch` only (rank numbering, core lists); the first run is the
  real test.

**Submit:**

```bash
# CPU load: the probe with 8 and 16 busy loops, core lists and the sampler (2)
for i in 1 2; do sbatch $E --job-name=moe-4x2 --dependency=singleton slurm/ar_probe.sbatch; done
# CPU load of the server during an 8192-token pass, untraced (the profiler adds CPU work),
# on 4x2 and on 2x4, where the model holds (2)
CPU_LOG=1 SWEEP=trace sbatch $E $Q4 slurm/serve.sbatch TP8
CPU_LOG=1 SWEEP=trace sbatch $E slurm/serve.sbatch TP8

# the probe in both layouts on 4x2, and on 2x4 to compare NCCL's rings
LAUNCH_TEST=1 sbatch $E --nodes=4 --ntasks-per-node=2 --gres=gpu:2 --job-name=moe-4x2 --dependency=singleton slurm/ar_interleave.sbatch
LAUNCH_TEST=1 sbatch $E slurm/ar_interleave.sbatch
# a server trace that logs NCCL's setup, to compare with the probe's
NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,TUNING T7=1 TORCH_PROFILE=1 SWEEP=trace sbatch $E $Q4 slurm/serve.sbatch TP8
```

**Analyse, on Kuma:**

```bash
# CPU load
python3 analysis/repeat_stats.py                     # the "with CPU sampler" lines: cpu4/8/16/32
for d in $(dirname results/nccl/*-4x2-t7/cores.txt); do python3 analysis/cpu_load.py "$d" --window cpu; done
for d in results/sweeps/*-cpulog; do python3 analysis/cpu_load.py "$d" --window i8192; done
grep -m1 -E 'b1_i8192_o1' results/sweeps/*-TP8-4x2-cpulog/summary.csv   # pass still slow?

# process layout: all-reduce time and cores per layout; compare spawn's cores with the
# server's in the CPU_LOG runs
for f in results/nccl/*-launch.jsonl; do echo "== $f"; grep '^{' "$f"; done
P='Setting affinity|NET/IB : Using|via NET|Ring 00'
for d in results/nccl/*-launch-nccl; do
  for l in task spawn; do echo "== ${d##*/} $l"; grep -h -E "$P" "$d/$l"/*.log; done
done
# the server trace that logged NCCL's setup: the only 4x2 job log with NCCL's GRAPH lines
# ("crossNic"); the probes and baselines write NCCL's logs to files of their own
srv=$(grep -l crossNic logs/moe-4x2-*.out); echo "$srv"   # one log
grep -h -E "$P" $srv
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

## 4. TTFT order with real prompts at 32K

**Settles:** why TTFT is 7-11% shorter with real prompts at batch 8 with 32K inputs.
The GPU work is the same, and only the order of first tokens differs.

**Code (written):** `SWEEP=ttft` serves b8_i32768_o128 with random then real text on one
server, as T5 does (run folders `-ttft`).
- `slurm/serve.sbatch`: for this set only, vLLM logs with millisecond times
  (`slurm/vllm_logging_ms.json`) and logs each request when it reaches the engine, after
  tokenization (`--enable-log-requests --max-log-len 0`).
- `benchmarks/sweep.py`: per-request TTFTs (`--save-detailed`), each step's log time in the
  steps CSV, and each request's arrival in `<name>.requests.csv`. Other sets write as before.
- New `analysis/ttft_order.py`: per text, the first wave's TTFTs, arrivals at the engine,
  the engine's first tokens (first come, first served), and the offset between client and
  engine. Tested on synthetic files only; if the image's vLLM rejects one of the two
  logging flags, the server fails at startup and the log says which.

**Submit:**

```bash
for L in TP8 TEP8; do SWEEP=ttft sbatch $E slurm/serve.sbatch $L; done
```

**Analyse:**

```bash
for d in results/sweeps/*-ttft; do python3 analysis/ttft_order.py "$d"; done
```

**Then:** say in the T5 paragraph which requests start earlier with real text and why: a
difference in arrival gaps or offset lies before the engine (tokenization), one in the
engine's first tokens lies in scheduling.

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
