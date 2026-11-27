# Open questions

What the final-report draft (`submisisons/final_report_draft.tex`) still leaves
unexplained, unverified or untested, as of Nov 27, 2026. [PLAN.md](PLAN.md) says how
we test each one.

## Unexplained results

### 1. The server's all-reduces on 4x2 are 24-29% slower than in isolation (PLAN 4)

- In an 8192-token pass on 4x2, all-reduce transfer takes 508-518 ms in the traces.
  The model gives 402-409 ms from the `nccl-tests` run that had its nodes to itself
  (4.47-4.54 ms per 64 MiB all-reduce).
- Per all-reduce: 5.6 ms in the server, 4.4-4.5 ms in every isolated test.
- On 2x4 the model matches the traces (199.8 against 200.2 ms).
- Ruled out by T7: NCCL algorithm, protocol and channels (the same in both), a GEMM
  before each all-reduce, an idle wait, vLLM's NCCL wrapper, 90% of GPU memory
  allocated, other jobs on the nodes.
- Not ruled out: busy CPUs. 32 busy loops per node slowed `nccl-tests` to 5.6-5.9 ms in
  2 of 3 runs, which matches the server. Which cores the loops ran on was not recorded
  (PLAN 4).
- Untested: the process layout. All isolated tests start one SLURM task per GPU; the
  server starts one task per node and vLLM spawns the workers.

### 2. Engine stalls of 10-11 s (PLAN 2)

- 9 steps in 5 jobs: two TP8 2x4 grid runs, one TP8 and one TEP8 T5 run, one T3 run.
  All of them mix a prefill into a decode step, and all are above 256 tokens.
- Each was the first step of its size logged in its job. Later steps of the same size
  took the usual time (624 tokens: 128 ms; 257 tokens: about 126 ms).
- None of about 8,800 mixed steps of an already-seen size stalled (9 of 505 first
  occurrences did).
- So it is a one-time compile or autotune, not a timeout. Not yet known: which kernel,
  and why only some first occurrences stall.
- Medians are unaffected. Mean TPOT and throughput of the affected points are not
  (two T4 cells on 2x4, flagged in the draft).

### 3. TTFT 7-11% shorter with real prompts at 32K inputs (PLAN 5)

- Batch 8, 32K inputs, 2x4, all four T5 jobs. Mean TTFT is 5-8% shorter too.
- Same GPU work with both texts:
  - 1,048,576 prefill tokens per run (32 x 32,768);
  - 8192-token chunks of 447-460 ms;
  - the same step counts;
  - 65 s per run, with 0.3-0.4 s idle.
- Only the order in which requests get their first token differs. Untraced, because
  per-request times were not saved.

### 4. Why 2x4 all-reduces are faster than 4x2 (PLAN 4, side result)

The draft says "more of each all-reduce stays on NVLink". Plausible, but untested.
NCCL's GRAPH log on both topologies would show the rings and the NIC of each channel.

## Weak evidence

### 5. Too few runs (PLAN 1)

| Experiment | Runs |
|---|---|
| T4 grid | 5 at batch 1 and 8 with 512 inputs, 2 at the other 9 points |
| T2 traces | 1 per configuration (TP8 4x2: 2) |
| T3 | 1, plus the T6 default run |
| T5 | 2 per layout |
| T6 | graphs to 1024 tokens 2, full graphs 1, EPLB 1 per setting |
| T7 server | default 2; Ring, Tree, 8 channels 1 each |
| T7 `nccl-tests` | 1 run alone on its nodes |
| FP8 GEMM ceiling | 1 GPU |

Runs of the same configuration have differed by about 1-3% (TEP8 decode in the two
T5 jobs: 10.36-10.41 ms; two 4x2 traces: 512 and 518 ms per pass). Single-run
differences of that size are not evidence:
- EPLB making decode "1-2% longer";
- T7's 5% (8 channels) and 9% (Tree) server results;
- TP8's 4-7% lead at the 2-run grid points (the draft already calls no winner there).

HBM bandwidth needs no repeat: 2280-2282 GB/s over 81 jobs.

### 6. Not measured

- **Decode at batch 32 and 128** was not traced. Its breakdown is inferred from step
  times (PLAN 3).
- **1024 output tokens** were not run. T4 uses 128 only (PLAN 6).
- **Real prompts** cover 5 points on 2x4, from one benchmark.

## Data notes

- **Contaminated T7 job:** in `ar_probe` job 5046410, serve job 5046411 started on
  kh019 and kh031 partway through. Only its first conditions (default, Ring, Tree) are
  clean; the repeated default took 27.2 ms against 4.5 ms per 64 MiB. The draft's
  T7 table uses job 5046932, which was alone throughout.
- **Old 4x2 baselines:** 4861763 shared kh033, kh037 and kh038 with serve job
  4861752 for its whole run. 4847658 predates the node-sharing record. The draft now
  uses the T7 run for the 4x2 model and mentions both.
- **T7 runs skipped by the parser:** `analysis/parse_nccl.py` skips folders with a
  suffix (`-t7`), so the T7 runs are not in `nccl_tidy.csv` or in the model's tables.
- **Profiling perturbs short prefill:** a profiled 512-token pass takes about 162 ms
  against 138 ms unprofiled. The draft compares shares for that pass, not times.
