# Open questions

What the final-report draft (`submisisons/final_report_draft.tex`) still leaves
undecided, unexplained, unverified or untested, as of Nov 29, 2026. [PLAN.md](PLAN.md) says how
we test each one.

## Undecided (reviewers)

### 1. H2's criterion: what counts as faster (decide before PLAN 1, step 4)

- The proposal falsifies H2 if one layout gives both the lowest TTFT and the lowest TPOT
  at every tested point. The draft judges throughput instead, and calls a cell a tie when
  the min-max ranges overlap, a rule chosen after seeing the data.
- Proposed rule, per metric (TTFT, TPOT) and cell:
  - a layout is faster if the two layouts' ranges are apart;
  - the two are equivalent if their medians are within a margin set beforehand (e.g. 3%);
  - otherwise the cell is "not resolved", not a tie.
- The draft compares TTFT only at batch 1 (above it, TTFT includes queueing), so the rule
  must also say where TTFT counts.

### 2. Eq. 1's compute/memory split and H1's criteria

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

## Unexplained results

### 3. The server's all-reduces on 4x2 are 21-31% slower than in isolation (PLAN 3)

- In an 8192-token pass on 4x2, all-reduce transfer takes 496-518 ms in the traces.
  The model gives 395-411 ms from the 5 `nccl-tests` runs that had their nodes to
  themselves (4.39-4.57 ms per 64 MiB all-reduce).
- Per all-reduce: 5.5-5.8 ms in the server, 4.4-4.6 ms in isolated tests with idle CPUs.
- On 2x4 the model matches the traces (199.8 against 200.2 ms).
- Ruled out by T7: NCCL algorithm, protocol and channels (the same in both), a GEMM
  before each all-reduce, an idle wait, vLLM's NCCL wrapper, 90% of GPU memory
  allocated, other jobs on the nodes.
- Not ruled out: busy CPUs. 32 busy loops per node slowed `nccl-tests` to 4.8-5.9 ms in
  4 of 5 runs, up to the server's time. Which cores the loops ran on was not recorded
  (PLAN 3).
- Untested: the process layout. All isolated tests start one SLURM task per GPU; the
  server starts one task per node and vLLM spawns the workers.

### 4. TTFT 7-11% shorter with real prompts at 32K inputs (PLAN 4)

- Batch 8, 32K inputs, 2x4, all six T5 jobs. Mean TTFT is 5-8% shorter too.
- Same GPU work with both texts:
  - 1,048,576 prefill tokens per run (32 x 32,768);
  - 8192-token chunks of 447-460 ms;
  - the same step counts;
  - 65 s per run, with 0.3-0.4 s idle.
- Only the order in which requests get their first token differs. Untraced, because
  per-request times were not saved.

### 5. Why 2x4 all-reduces are faster than 4x2 (PLAN 3, side result)

The draft says "more of each all-reduce stays on NVLink". Plausible, but untested.
NCCL's GRAPH log on both topologies would show the rings and the NIC of each channel.

## Not measured

- **Decode at batch 32 and 128** was not traced. Its breakdown is inferred from step
  times (PLAN 2).
- **1024 output tokens** were not run. T4 uses 128 only (PLAN 5).
- **Real prompts** cover 5 points on 2x4, from one benchmark.

## Data notes

- **Contaminated T7 job:** in `ar_probe` job 5046410, serve job 5046411 started on
  kh019 and kh031 partway through. Only its first conditions (default, Ring, Tree) are
  clean; the repeated default took 27.2 ms against 4.5 ms per 64 MiB. The draft's
  T7 numbers use the 5 runs that were alone throughout (5046932, 5083029, 5083030,
  5090970, 5090971).
- **Old 4x2 baselines:** 4861763 shared kh033, kh037 and kh038 with serve job
  4861752 for its whole run. 4847658 predates the node-sharing record. The draft now
  uses the T7 runs for the 4x2 model and mentions both.
- **T7 runs skipped by the parser:** `analysis/parse_nccl.py` skips folders with a
  suffix (`-t7`), so the T7 runs are not in `nccl_tidy.csv` or in the model's tables.
- **Profiling perturbs short prefill:** a profiled 512-token pass takes about 162 ms
  against 138 ms unprofiled. The draft compares shares for that pass, not times.
