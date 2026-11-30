# Plan for the final report

What is left for the draft in `submisisons/final_report_draft.tex` and the poster, in order.
Every run is in and analysed, and both use the final numbers; the draft marks what is still
open with `\pending`. [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) has the background.

| # | Item | Status | Jobs left |
|---|---|---|---|
| 1 | Fifth run of the stalled T4 point | Top-up 5132031 wrote no results | 1 |
| 2 | H2's rule and verdict | Decision (open question 1) | 0 |
| 3 | Eq. 1's compute/memory split and H1's criteria | Decision (open question 2) | 0 |
| 4 | 1024 output tokens (optional) | Code written; next: submit | 6 |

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

## 1. Fifth run of the stalled T4 point

**Settles:** TEP8 4x2 b32_i32768_o128 has 4 runs: 5116470 stalled there (left out), and the
top-up 5132031 wrote only `env.txt` and its monitoring files.

```bash
sacct -j 5132031 -o JobID,State,Elapsed,ExitCode; tail -20 logs/moe-4x2-5132031.out
SWEEP=t4 sbatch $E $Q4 slurm/serve.sbatch TEP8      # if it failed, after Setup
```

**Then**, once it is in: locally `python3 analysis/aggregate_runs.py` (no point with fewer than 5
runs), `figures.t4()`, `figures.t4_winner()` and `python3 analysis/poster_figures.py`; in the
report, drop "(one point has 4 ...)" in the Measurement protocol and the T4 section, and update
that cell if it changes a statement.

## 2. H2's rule and verdict

Open question 1. Once set, fill the five pending verdicts: abstract, T4 "Layout", Discussion
H2, Conclusion, and the poster's H2 line.

## 3. Eq. 1's compute/memory split and H1's criteria

Open question 2.

## 4. 1024 output tokens (optional)

**Settles:** the "output length" limitation: whether TPOT and TP8's small-batch lead
hold when decode makes up most of each request.

**Code (written):** an `o1024` set in `benchmarks/sweep.py`, T4's 512-token points with
1024 output tokens at batch 1, 8, 32 and 128. `analysis/repeat_stats.py` compares its first 3
runs per layout with T4's first 5 at 128 output tokens (TPOT, decode step, throughput, TEP8
over TP8), and checks them for engine stalls. The runs record `sweep=o1024`, so the T4, T5, T3,
T2 and T7 analyses leave them out. About 10 minutes of sweep per job, after startup.

**Submit (3 per layout, interleaved, 2x4, after Setup):**

```bash
for i in 1 2 3; do for L in TP8 TEP8; do SWEEP=o1024 sbatch $E slurm/serve.sbatch $L; done; done
```

**Analyse**, once the 6 jobs are done: commit their folders, then locally
`python3 analysis/repeat_stats.py` (sections "Engine stalls" and "Output 1024 against 128").

**Then:** the report's "Output length" limitation becomes a result (Experiments list and
the T4 section), and the poster's T4 line if it changes a statement.
