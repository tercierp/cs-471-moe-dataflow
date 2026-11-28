"""Medians and ranges over repeated runs for the draft's numbers that no figure covers:
T6's expert load balancing (EPLB), T7's all-reduce settings, and the compute and
bandwidth ceilings of the roofline.

    python3 analysis/repeat_stats.py

Prints, per quantity, the number of runs, the median, the min-max range and the jobs.
Reads only tracked result files, so it runs anywhere. vLLM runs count only from the final
campaign, with full DeepGEMM warm-up and off excluded nodes, the first 3 per setting by job
ID (analysis/run_filter.py).

    EPLB         median decode step (random tokens) at each T5 point: TP8 and TEP8 from the T5
                 jobs (<job>-<layout>-2x4, sweep t5), and TEP8 with EPLB (-eplb) and with 16
                 replicated experts (-eplb16).
    T7 server    all-reduce transfer per 8192-token pass of TP8 on 4x2 (trace_summary.csv), per
                 NCCL setting: default (-t7-torchprof), Ring, Tree, 8 channels.
                 The mean per all-reduce is the pass over its 90 all-reduces of 64 MiB (the
                 91st, of the embedding, is small). The draft's per-all-reduce times are
                 medians over the kernels in the raw traces, so they differ slightly.
    T7 probes    64 MiB all-reduce in nccl-tests (results/nccl/<job>-4x2-t7/) per condition,
                 and in the PyTorch probe (<job>-<NxG>-interleave.jsonl) per pattern. Only runs
                 whose env.txt shows no other job on their nodes count.
    Ceilings     best FP8 and BF16 square GEMM per GPU (results/gemm/<job>-<node>.jsonl), and
                 the HBM read bandwidth every job measures (hbm_peak.jsonl, test "sum").
"""

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from run_filter import first_runs, measured

REPO = Path(__file__).resolve().parents[1]
SWEEPS = REPO / "results/sweeps"
NCCL = REPO / "results/nccl"
GEMM = REPO / "results/gemm"

T5_POINTS = [(1, 512), (8, 512), (32, 4096), (128, 512), (8, 32768)]
ALLREDUCE_64MIB = 67108864
PASS_ALLREDUCES = 90


def show(label, values, unit="ms", digits=2):
    """One line: runs, median, min-max range and jobs of {job: value}."""
    if not values:
        print(f"  {label:<38} no runs")
        return
    data = list(values.values())
    spread = f"{min(data):.{digits}f}-{max(data):.{digits}f}" if len(data) > 1 else "-"
    print(f"  {label:<38} {len(data)} run{'s' * (len(data) > 1)}  median {statistics.median(data):.{digits}f} {unit}"
          f"  range {spread}  ({' '.join(sorted(values))})")


def alone(env, job):
    """True if every node-sharing check in env.txt lists only this job, None if it has none."""
    checked, inside = False, False
    for line in env.read_text(errors="replace").splitlines():
        if line.startswith("--- running jobs"):
            checked = inside = True
        elif line.startswith("---"):
            inside = False
        elif inside and line.split() and line.split()[0].isdigit() and line.split()[0] != job:
            return False
    return True if checked else None


def summary_rows(run):
    path = run / "summary.csv"
    if not path.exists():
        return []
    with path.open() as f:
        return [r for r in csv.DictReader(f) if r["status"] == "ok"]


def eplb():
    print("T6 EPLB: median decode step, random tokens, 2x4")
    groups = defaultdict(list)  # name -> run folders
    for layout in ["TP8", "TEP8"]:
        groups[f"{layout}, no EPLB (T5)"] = first_runs(
            [run for run in SWEEPS.glob(f"*-{layout}-2x4") if measured(run, "t5")])
    for suffix, name in [("-eplb", "TEP8, EPLB"), ("-eplb16", "TEP8, EPLB + 16 replicas")]:
        groups[name] = first_runs([run for run in SWEEPS.glob(f"*-TEP8-2x4{suffix}") if measured(run, "t5")])
    for batch, inp in T5_POINTS:
        print(f" b{batch}_i{inp}_o128")
        for name in ["TP8, no EPLB (T5)", "TEP8, no EPLB (T5)", "TEP8, EPLB", "TEP8, EPLB + 16 replicas"]:
            values = {}
            for run in groups[name]:
                for r in summary_rows(run):
                    if (r.get("text", "random") == "random" and r["batch"] == str(batch)
                            and r["input_len"] == str(inp) and r["median_decode_step_ms"]):
                        values[run.name.split("-")[0]] = float(r["median_decode_step_ms"])
            show(name, values)


def t7_server():
    print("T7 server: TP8 4x2, all-reduce transfer of an 8192-token pass (traces)")
    runs = defaultdict(list)
    for summary in sorted(SWEEPS.glob("*-TP8-4x2*-torchprof/trace_summary.csv")):
        # T7 jobs only (-t7): a T2 trace of the same configuration would be a fourth default run.
        if "-t7" not in summary.parent.name or not measured(summary.parent, "trace"):
            continue
        name = summary.parent.name
        setting = ("Ring" if "-ncclring" in name else "Tree" if "-nccltree" in name
                   else "8 channels" if "-ch8" in name else "default")
        runs[setting].append(summary.parent)
    settings = defaultdict(dict)
    for setting, folders in runs.items():
        for run in first_runs(folders):
            with (run / "trace_summary.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["point"] == "b1_i8192_o1":
                        settings[setting][run.name.split("-")[0]] = float(r["nccl_transfer"])
    for setting in ["default", "Ring", "Tree", "8 channels"]:
        show(f"{setting}, per pass", settings[setting], digits=1)
        show(f"{setting}, mean per all-reduce", {j: v / PASS_ALLREDUCES for j, v in settings[setting].items()})


def nccl_time_ms(path):
    """Out-of-place time of the 64 MiB row of an nccl-tests table, in ms."""
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if fields and fields[0] == str(ALLREDUCE_64MIB):
            return float(fields[5]) / 1000
    return None


def t7_probes():
    print("T7 probes: one 64 MiB all-reduce over 8 GPUs, runs alone on their nodes")
    conditions, skipped = defaultdict(dict), []
    for run in sorted(NCCL.glob("*-4x2-t7")):
        job = run.name.split("-")[0]
        if not alone(run / "env.txt", job):
            skipped.append(job)
            continue
        for path in sorted(run.glob("all_reduce-*.txt")):
            ms = nccl_time_ms(path)
            if ms is not None:
                conditions[path.stem.removeprefix("all_reduce-")][job] = ms
    for condition, values in sorted(conditions.items()):
        show(f"nccl-tests, {condition}", values)
    patterns = defaultdict(dict)
    for path in sorted(NCCL.glob("*-interleave.jsonl")):
        job, topology = path.name.split("-")[:2]
        env = path.with_name(path.name.removesuffix(".jsonl") + ".env.txt")
        if env.exists() and not alone(env, job):
            skipped.append(job)
            continue
        per_job = defaultdict(list)
        for line in path.read_text().splitlines():
            if line.startswith("{"):
                r = json.loads(line)
                per_job[r["pattern"]].append(r["median_ms"])
        for pattern, values in per_job.items():
            patterns[(topology, pattern)][job] = statistics.median(values)
    for (topology, pattern), values in sorted(patterns.items()):
        show(f"PyTorch probe {topology}, {pattern}", values)
    if skipped:
        print(f"  left out, other jobs on their nodes: {' '.join(skipped)}")


def ceilings():
    print("Roofline ceilings")
    best = defaultdict(dict)
    for path in sorted(GEMM.glob("*.jsonl")):
        if path.name.endswith(".hbm.jsonl"):
            continue
        run = path.name.removesuffix(".jsonl")  # <job>-<node>
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "square":
                best[r["dtype"]][run] = max(best[r["dtype"]].get(run, 0), r["tflops"] / 1000)
    for dtype in ("fp8", "bf16"):
        show(f"{dtype.upper()} GEMM peak per GPU", best[dtype], unit="PFLOP/s")
    hbm = {}
    for path in sorted(SWEEPS.glob("*/hbm_peak.jsonl")) + sorted(GEMM.glob("*.hbm.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("test") == "sum":
                hbm[path.parent.name.split("-")[0] if path.parent != GEMM else path.name.split("-")[0]] = r["gb_per_s"] / 1000
    values = list(hbm.values())
    print(f"  {'HBM read bandwidth':<38} {len(values)} jobs  median {statistics.median(values):.3f} TB/s"
          f"  range {min(values):.3f}-{max(values):.3f}")


def main():
    eplb()
    print()
    t7_server()
    print()
    t7_probes()
    print()
    ceilings()


if __name__ == "__main__":
    main()
