# Open questions

What the final-report draft (`submisisons/final_report_draft.tex`) still leaves
undecided, unexplained or untested, as of Nov 30, 2026. [PLAN.md](PLAN.md) says how
we settle each one.

## Undecided

### 1. H2's criterion: what counts as faster (PLAN 2)

- The proposal falsifies H2 if one layout gives both the lowest TTFT and the lowest TPOT
  at every tested point. The final T4 runs (5 per point) were analysed before a rule was
  set; the report has to say so.
- What they show, with all ranges apart:
  - TP8: 6-9% more throughput at batch 1 and 8 with 512-token inputs, 6-11% shorter decode
    steps in every cell where it leads; TPOT lower in 9 cells.
  - TEP8: TTFT 1-3% shorter at batch 1 with 4K-32K inputs (5 of 6 cells), TPOT 2-3% shorter
    in 3 large-batch cells, throughput 1.4% higher in 2 cells on 2x4.
  - On 4x2, 8 of 11 throughput cells overlap; one slow TP8 run widens TP8's ranges there.
- Proposed rule, per metric (TTFT, TPOT) and cell:
  - a layout is faster if the two layouts' ranges are apart;
  - the two are equivalent if their medians are within a margin (e.g. 3%);
  - otherwise the cell is "not resolved", not a tie.
- With "ranges apart" alone, H2 holds (TEP8 wins TTFT where TP8 wins TPOT). With a 3%
  margin, most of TEP8's leads count as equivalent. TTFT is compared at batch 1 only
  (above it, TTFT includes queueing).

### 2. Eq. 1's compute/memory split and H1's criteria (PLAN 3)

- Eq. 1 has separate $t_\text{comp}$ and $t_\text{HBM}$, but the draft counts every compute
  kernel in $t_\text{comp}$. Only the roofline says which kernel families are compute- or
  memory-bound. The proposal's Eq. 1 also had $t_\text{intra}$, $t_\text{inter}$ and
  $t_\text{CPU}$; the draft's has $t_\text{comm}$, $t_\text{wait}$ and $t_\text{idle}$.
- Either report the split (each family's time, labelled by the roofline) or say in the
  Methodology that Eq. 1 changed, and why.
- H1's verdict is one paragraph. The proposal falsifies H1 if any of these hold; report
  each one:
  1. expert kernels are compute-bound already at 512-token passes;
  2. batch-1 decode attains more than half of peak HBM bandwidth;
  3. a short prompt barely changes the experts read or the decode step latency.

## Unexplained

### 3. Why the spawned process layout slows 4x2 all-reduces

- Same job, same four nodes (5122900): 64 MiB all-reduce 4.40-4.55 ms with one SLURM task
  per GPU, 5.43-5.63 ms with one task per node that spawns a process per GPU, as vLLM
  does. The server takes 5.6 ms. On 2x4 both layouts take 2.2 ms.
- Per task, each rank is pinned to 16 cores of its own; spawned, the two ranks of a node
  share the job's 32 cores there.
- Ruled out: NCCL's algorithm, protocol and channels, a GEMM before each all-reduce, an
  idle wait, vLLM's NCCL wrapper, 90% of GPU memory allocated, CPU load (the server keeps
  3-6 of 64 cores busy per node; `nccl-tests` slows only with 32 busy loops).
- NCCL's logs: the same rings and the same NIC ("via NET/IB/3") in both layouts, and no
  "Setting affinity" line in either, so NCCL's threads run on their process's cores.
- The job's GPUs are near cores 24-31 (NUMA 3) on kh033, yet the faster layout pins rank 0
  to cores 0-15, so distance to the GPU alone does not explain it.
- Untested: pinning each spawned process to its own 16 cores (`taskset` in the spawned
  child) would show whether the shared cores are the cause.

### 4. Why 2x4 all-reduces are faster than 4x2

The draft says "more of each all-reduce stays on NVLink". Plausible, but untested. The
launch test logged NCCL's GRAPH lines on both topologies (5122900, 5122901), which show the
rings and the NIC of each channel.

## Not measured

- **1024 output tokens** were not run. T4 uses 128 only (PLAN 4).
- **Real prompts** cover 5 points on 2x4, from one benchmark.

## Data notes

- **Profiling perturbs:** the 30 profiled decode steps are 2-6% longer than untraced ones;
  a profiled 512-token pass takes about 166 ms against 132 ms unprofiled. The draft compares
  shares for that pass, not times.
- **One slow TP8 4x2 run:** 5116460 (kh001, kh003, kh005, kh006) has 8192-token passes of
  944 ms against 760-777 ms in the other four; a TEP8 run on the same nodes (5116466) is
  normal. Kept, as only kh026 is excluded.
- **CPU-only neighbours:** from 5116500 on, every 4x2 job shared kh033 with another user's
  job without GPUs. Those runs fall within the ranges of the runs alone, so they count
  (`analysis/repeat_stats.py`).
- **CPU sampler:** in the server runs (`-cpulog`), it did not count the vLLM worker
  processes as ours, so it shows node load but not where NCCL's threads ran.
