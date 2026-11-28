# Open questions

What the final-report draft (`submisisons/final_report_draft.tex`) still leaves
unexplained, unverified or untested, as of Nov 28, 2026. [PLAN.md](PLAN.md) says how
we test each one.

## Unexplained results

### 1. The server's all-reduces on 4x2 are 21-31% slower than in isolation (PLAN 3)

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

### 2. Engine stalls of 10-11 s: answered (report, Limitations)

- 16 steps in 9 jobs (8 TP8, 1 TEP8; 7 on 2x4, 2 on 4x2), every one the first step of
  its size in its job: 16 of 1,073 new mixed sizes over 256 tokens, 0 of 20,011 repeats.
- Cause: DeepGEMM compiles a kernel just in time for a token count that needs a new tile
  configuration. With empty caches the same sizes took 2 s; with the caches filled, none.
- `VLLM_DEEP_GEMM_WARMUP=full` builds the kernels for every token count up to 8192, for
  each weight shape, at startup (32,768 warm-up calls; default: 967). The 5 T4 reruns
  with it: 0 of 166 new sizes stalled. Every serve job now uses it, and the report uses
  only these runs (PLAN 1).
- Still unexplained: 10 s with the default cache locations against 2 s on scratch.

### 3. TTFT 7-11% shorter with real prompts at 32K inputs (PLAN 4)

- Batch 8, 32K inputs, 2x4, all six T5 jobs. Mean TTFT is 5-8% shorter too.
- Same GPU work with both texts:
  - 1,048,576 prefill tokens per run (32 x 32,768);
  - 8192-token chunks of 447-460 ms;
  - the same step counts;
  - 65 s per run, with 0.3-0.4 s idle.
- Only the order in which requests get their first token differs. Untraced, because
  per-request times were not saved.

### 4. Why 2x4 all-reduces are faster than 4x2 (PLAN 3, side result)

The draft says "more of each all-reduce stays on NVLink". Plausible, but untested.
NCCL's GRAPH log on both topologies would show the rings and the NIC of each channel.

## Weak evidence

### 5. Too few runs: enough now, but on mixed settings (PLAN 1)

| Experiment | Runs |
|---|---|
| T4 grid | 5-15 per layout and point, after leaving out stalled runs |
| T2 traces | 1 per configuration |
| T3 | 3 |
| T5 | 3 per layout |
| T6 | 3 per setting (graphs to 1024 tokens, full graphs, EPLB, EPLB + 16 replicas) |
| T7 server | 3 per setting (TP8 4x2 default includes the T2 trace) |
| T7 `nccl-tests` | 5 runs alone on their nodes |
| FP8 GEMM ceiling | 3 runs on 2 GPUs (kh028, kh054) |

- TP8 leads with all ranges apart in 9 of 22 T4 cells (2.5-8%); elsewhere within 3%.
- EPLB: decode 0-2% longer; ranges apart only at batch 8.
- T7 server: Tree 11% slower; 8 channels 5% faster in 2 of 3 runs, 17% in the third.

HBM bandwidth needs no repeat: 2280-2282 GB/s over 81 jobs.

### 6. Not measured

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
