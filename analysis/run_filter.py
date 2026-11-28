"""Which vLLM runs the report measures: those with full DeepGEMM warm-up (PLAN item 1;
report, Methodology).

DeepGEMM compiles each FP8 GEMM kernel on first use, with a tile configuration chosen
from the step's token count. vLLM's default warm-up builds only some of them, so a run
could stall about 10 s on the first step of a new size, in some runs and not others.
slurm/serve.sbatch therefore sets VLLM_DEEP_GEMM_WARMUP=full for every job and records

    sweep=<SWEEP> deep_gemm_warmup=<mode>

in the run's env.txt. A run counts if that record says full, or if it is listed in
WARMUP_BEFORE_RECORD: runs with full warm-up from before the record existed, whose logs
show it (32,768 warm-up calls; the default makes 967).
"""

import re
from pathlib import Path

# The TP8 grid runs of Nov 28, 14:30-15:45: same image and code, warm-up set by hand.
WARMUP_BEFORE_RECORD = {"5109695": "t4", "5109696": "t4", "5109697": "t4", "5109698": "t4", "5109699": "t4"}
RECORD = re.compile(r"^sweep=(\S*) deep_gemm_warmup=(\S*)", re.M)


def run_config(run: Path):
    """(sweep set, warm-up mode) of a run folder; (None, None) if not recorded."""
    job = run.name.split("-")[0]
    if job in WARMUP_BEFORE_RECORD:
        return WARMUP_BEFORE_RECORD[job], "full"
    env = run / "env.txt"
    found = RECORD.search(env.read_text(errors="replace")) if env.exists() else None
    return (found.group(1), found.group(2)) if found else (None, None)


def measured(run: Path, sweep=None):
    """True if the run warmed up fully, and ran the given sweep set when one is given."""
    sweep_set, warmup = run_config(run)
    return warmup == "full" and (sweep is None or sweep_set == sweep)
