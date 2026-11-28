"""Which vLLM runs the report measures (PLAN item 1; report, Methodology): the final
campaign's runs with full DeepGEMM warm-up, off excluded nodes, a fixed number per setting.

DeepGEMM compiles each FP8 GEMM kernel on first use, with a tile configuration chosen
from the step's token count. vLLM's default warm-up builds only some of them, so a run
could stall about 10 s on the first step of a new size, in some runs and not others.
slurm/serve.sbatch therefore sets VLLM_DEEP_GEMM_WARMUP=full for every job and records

    sweep=<SWEEP> deep_gemm_warmup=<mode>

in the run's env.txt. A run counts if that record says full, its job is FIRST_JOB or later
(the final campaign, submitted at once and interleaved; earlier warm-up runs are evidence
for the warm-up, not measurements), and none of its nodes is in EXCLUDED_NODES.

If a setting ends with more runs than planned (a top-up after a failed point), the first
ones by job ID count: first_runs(), decided before the runs.
"""

import re
from pathlib import Path

FIRST_JOB = None            # the final campaign's first job: set once it is submitted
RUNS_PER_SETTING = 3        # T3, T5 per layout, T6 settings, T7 settings (T4: 5 per point)
# kh026: every run including it took about 2x longer at large prefill, and the gap grows
# with message size. Its links report full speed.
EXCLUDED_NODES = {"kh026"}

RECORD = re.compile(r"^sweep=(\S*) deep_gemm_warmup=(\S*)", re.M)
NODE_LIST = re.compile(r"\bnodes=([a-z]+)\[?([\d,-]+)\]?")


def job_id(run: Path):
    return int(run.name.split("-")[0])


def run_config(run: Path):
    """(sweep set, warm-up mode) of a run folder; (None, None) if not recorded."""
    env = run / "env.txt"
    found = RECORD.search(env.read_text(errors="replace")) if env.exists() else None
    return (found.group(1), found.group(2)) if found else (None, None)


def run_nodes(run: Path):
    """Hosts of a run from env.txt (nodes=kh[041-043,045]), empty if it has no node list."""
    env = run / "env.txt"
    found = NODE_LIST.search(env.read_text(errors="replace")) if env.exists() else None
    if not found:
        return set()
    prefix, ranges = found.groups()
    hosts = set()
    for part in ranges.split(","):
        low, _, high = part.partition("-")
        hosts.update(f"{prefix}{i:0{len(low)}d}" for i in range(int(low), int(high or low) + 1))
    return hosts


def in_campaign(run: Path, sweep=None):
    """True if the run is of the final campaign, with full warm-up, of the given sweep set."""
    sweep_set, warmup = run_config(run)
    return ((FIRST_JOB is None or job_id(run) >= FIRST_JOB) and warmup == "full"
            and (sweep is None or sweep_set == sweep))


def measured(run: Path, sweep=None):
    """True if the run counts: in the final campaign and on no excluded node."""
    return in_campaign(run, sweep) and not run_nodes(run) & EXCLUDED_NODES


def first_runs(runs, n=RUNS_PER_SETTING):
    """The first n runs of a setting by job ID."""
    return sorted(runs, key=job_id)[:n]
