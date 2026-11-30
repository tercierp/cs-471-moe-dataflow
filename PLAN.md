# Plan for the final report

What is left for the draft in `submisisons/final_report_draft.tex` and the poster: one set
of jobs, running. Everything else is in, analysed and written; the draft marks what is
still open with `\pending`, and [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) has the two decisions
left.

| # | Item | Status | Jobs left |
|---|---|---|---|
| 1 | 1024 output tokens | Running (6 jobs) | 0 |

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

## 1. 1024 output tokens

**Settles:** the "output length" limitation: whether TPOT and TP8's small-batch lead
hold when decode makes up most of each request.

**Submitted** (3 per layout, interleaved, 2x4; a failed job is topped up with its line):

```bash
for i in 1 2 3; do for L in TP8 TEP8; do SWEEP=o1024 sbatch $E slurm/serve.sbatch $L; done; done
```

**Analyse**, once the 6 jobs are done: commit their folders, then locally
`python3 analysis/repeat_stats.py` (sections "Engine stalls" and "Output 1024 against 128").

**Then:** the report's "Output length" limitation becomes a result (Experiments list and
the T4 section), and the poster's T4 line if it changes a statement.
