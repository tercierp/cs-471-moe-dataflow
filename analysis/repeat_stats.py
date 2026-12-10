"""Medians and ranges over repeated runs for the draft's numbers that no figure covers:
T7's expert load balancing (EPLB), 1024 output tokens against 128 (T4), T8's
all-reduce settings, and the compute and bandwidth ceilings of the roofline.

    python3 analysis/repeat_stats.py

Prints, per quantity, the number of runs, the median, the min-max range and the jobs.
Reads only tracked result files, so it runs anywhere. vLLM runs count only from the final
campaign, with full DeepGEMM warm-up and off excluded nodes, the first 3 per setting by job
ID (analysis/run_filter.py).

    EPLB         median decode step (random tokens) at each T5 point: TP8 and TEP8 from the T5
                 jobs (<job>-<layout>-2x4, sweep t5), and TEP8 with EPLB (-eplb) and with 16
                 replicated experts (-eplb16).
    T8 server    all-reduce transfer per 8192-token pass of TP8 on 4x2 (trace_summary.csv), per
                 NCCL setting: default (-t7-torchprof), Ring, Tree, 8 channels.
                 The mean per all-reduce is the pass over its 91 all-reduces of 64 MiB (2 per
                 layer plus the embedding's, all the same size). The draft's per-all-reduce times are
                 medians over the kernels in the raw traces, so they differ slightly.
    T8 probes    64 MiB all-reduce in nccl-tests (results/nccl/first-runs/<job>-4x2-t7/) per condition,
                 and in the PyTorch probe (<job>-<NxG>-interleave.jsonl) per pattern. Only runs
                 whose env.txt shows no other GPU job on their nodes count. The
                 nccl-tests runs with a CPU sampler on every node (cores.txt) are shown apart.
    Ceilings     best FP8 and BF16 square GEMM per GPU (results/gemm/<job>-<node>.jsonl), and
                 the HBM read bandwidth every job measures (hbm_peak.jsonl, test "sum").
"""

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from aggregate_runs import STALL_MS, full_batch_decode_ms
from run_filter import first_runs, measured

REPO = Path(__file__).resolve().parents[1]
SWEEPS = REPO / "results/sweeps/first-runs"
NCCL = REPO / "results/nccl/first-runs"
GEMM = REPO / "results/gemm"

T5_POINTS = [(1, 512), (8, 512), (32, 4096), (128, 512), (8, 32768)]
ALLREDUCE_64MIB = 67108864
PASS_ALLREDUCES = 91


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
    """True if every node-sharing check in env.txt lists no other job with GPUs, None if it
    has none. Jobs without GPUs (gpus=N/A) are allowed: a 4x2 job takes half of each node,
    and from 5116500 on another user's CPU-only job shared kh033 with every 4x2 job. The
    runs it shared fall within the ranges of the runs alone of the same setting (T8 server
    traces, 4x2 baselines), so they count; the report says so."""
    checked, inside = False, False
    for line in env.read_text(errors="replace").splitlines():
        if line.startswith("--- running jobs"):
            checked = inside = True
        elif line.startswith("---"):
            inside = False
        elif (inside and line.split() and line.split()[0].isdigit() and line.split()[0] != job
              and "gpus=N/A" not in line):
            return False
    return True if checked else None


def summary_rows(run):
    path = run / "summary.csv"
    if not path.exists():
        return []
    with path.open() as f:
        return [r for r in csv.DictReader(f) if r["status"] == "ok"]


def eplb():
    print("T7 EPLB: median decode step, random tokens, 2x4")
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
                if any(r.get("text", "random") == "random" and r["batch"] == str(batch)
                       and r["input_len"] == str(inp) for r in summary_rows(run)):
                    ms = full_batch_decode_ms(run, batch, inp, 128)
                    if ms is not None:
                        values[run.name.split("-")[0]] = ms
            show(name, values)


def o1024():
    """T4's 512-token points with 1024 output tokens (sweep o1024, first 3 runs per
    layout, 2x4) against the same points with 128 (T4, first 5 runs): TPOT, full-batch decode
    step and output throughput, and TEP8 over TP8. Throughput is combined as everywhere else:
    harmonic mean over runs (each run does the same work)."""
    print("Output 1024 against 128: 512-token inputs, random tokens, 2x4")
    runs = {(layout, out): first_runs([r for r in SWEEPS.glob(f"*-{layout}-2x4") if measured(r, sweep)], n)
            for layout in ("TP8", "TEP8") for out, sweep, n in ((128, "t4", 5), (1024, "o1024", 3))}
    for batch in (1, 8, 32, 128):
        print(f" b{batch}_i512")
        centre = {}
        for out in (128, 1024):
            for layout in ("TP8", "TEP8"):
                tpot, step, tput = {}, {}, {}
                for run in runs[(layout, out)]:
                    job = run.name.split("-")[0]
                    for r in summary_rows(run):
                        if (r["batch"], r["input_len"], r["output_len"]) == (str(batch), "512", str(out)):
                            tpot[job], tput[job] = float(r["median_tpot_ms"]), float(r["output_throughput"])
                            ms = full_batch_decode_ms(run, batch, 512, out)
                            if ms is not None:
                                step[job] = ms
                show(f"{layout}, output {out}, TPOT", tpot)
                show(f"{layout}, output {out}, decode step", step)
                if tput:
                    hmean = len(tput) / sum(1 / v for v in tput.values())
                    print(f"  {f'{layout}, output {out}, tokens/s':<38} {len(tput)} runs  harmonic mean {hmean:.0f}"
                          f"  range {min(tput.values()):.0f}-{max(tput.values()):.0f}")
                    centre[(layout, out)] = (statistics.median(tpot.values()), hmean)
            if ("TP8", out) in centre and ("TEP8", out) in centre:
                (t_tp, q_tp), (t_te, q_te) = centre[("TP8", out)], centre[("TEP8", out)]
                print(f"  TEP8 / TP8, output {out}: TPOT {t_te / t_tp:.3f}, throughput {q_te / q_tp:.3f}")


def t7_server():
    print("T8 server: TP8 4x2, all-reduce transfer of an 8192-token pass (traces)")
    runs = defaultdict(list)
    for summary in sorted(SWEEPS.glob("*-TP8-4x2*-torchprof/trace_summary.csv")):
        # T8 jobs only (-t7): a T2 trace of the same configuration would be a fourth default run.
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
    # Per all-reduce, from each kernel's transfer (trace_nccl.csv, analysis/trace_breakdown.py):
    # median, 10th and 90th percentile over all all-reduces of the run's 8192-token passes,
    # and the median of each pass's first all-reduce.
    print(" per all-reduce, from each kernel's transfer time (trace_nccl.csv)")
    for setting in ["default", "Ring", "Tree", "8 channels"]:
        stats, missing = defaultdict(dict), []
        for run in first_runs(runs.get(setting, [])):
            path = run / "trace_nccl.csv"
            if not path.exists():
                missing.append(run.name.split("-")[0])
                continue
            with path.open() as f:
                rows = [r for r in csv.DictReader(f) if r["point"] == "b1_i8192_o1"
                        and r["ctx_tokens"] == "8192" and r["gen_reqs"] == "0"]
            if not rows:
                continue
            ms = sorted(float(r["transfer_ms"]) for r in rows)
            job = run.name.split("-")[0]
            stats["median"][job] = statistics.median(ms)
            stats["10th percentile"][job] = ms[len(ms) // 10]
            stats["90th percentile"][job] = ms[9 * len(ms) // 10]
            stats["first of each pass"][job] = statistics.median(
                float(r["transfer_ms"]) for r in rows if r["index"] == "0")
        for label in ["median", "10th percentile", "90th percentile", "first of each pass"]:
            show(f"{setting}, {label}", stats[label])
        if missing:
            print(f"  {setting}: no trace_nccl.csv for {' '.join(missing)}: rerun analysis/trace_breakdown.py on Kuma")


def nccl_time_ms(path):
    """Out-of-place time of the 64 MiB row of an nccl-tests table, in ms."""
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if fields and fields[0] == str(ALLREDUCE_64MIB):
            return float(fields[5]) / 1000
    return None


def t7_probes():
    print("T8 probes: one 64 MiB all-reduce over 8 GPUs, no other GPU job on their nodes")
    # The CPU-load runs (they write cores.txt) ran a CPU sampler on every node during all
    # conditions: shown apart, so they do not join the T8 runs the draft cites.
    conditions, sampled, skipped = defaultdict(dict), defaultdict(dict), []
    for run in sorted(NCCL.glob("*-4x2-t7")):
        job = run.name.split("-")[0]
        if not alone(run / "env.txt", job):
            skipped.append(job)
            continue
        group = sampled if (run / "cores.txt").exists() else conditions
        for path in sorted(run.glob("all_reduce-*.txt")):
            ms = nccl_time_ms(path)
            if ms is not None:
                group[path.stem.removeprefix("all_reduce-")][job] = ms
    for condition, values in sorted(conditions.items()):
        show(f"nccl-tests, {condition}", values)
    for condition, values in sorted(sampled.items()):
        show(f"nccl-tests with CPU sampler, {condition}", values)
    patterns, old_probe = defaultdict(dict), set()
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
                # Before the fix, ranks sorted their times before the minimum over ranks, which
                # overestimates: only output with the per-iteration minimum counts.
                if r.get("min_over_ranks") != "per_iteration":
                    old_probe.add(job)
                    continue
                per_job[r["pattern"]].append(r["median_ms"])
        for pattern, values in per_job.items():
            patterns[(topology, pattern)][job] = statistics.median(values)
    for (topology, pattern), values in sorted(patterns.items()):
        show(f"PyTorch probe {topology}, {pattern}", values)
    if old_probe:
        print(f"  left out, PyTorch probe before the per-iteration minimum: {' '.join(sorted(old_probe))}")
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


def stall_check():
    """Engine steps over STALL_MS in the warm-up runs outside T4 (aggregate_runs.py checks T4):
    with full warm-up there should be none. Profiled runs are left out: the profiler writes its
    trace inside long steps."""
    print(f"Engine stalls (steps over {STALL_MS / 1000:.0f} s) in warm-up runs of T3, T5, EPLB and output 1024")
    found = 0
    for run in sorted(SWEEPS.iterdir()):
        if not run.is_dir() or "torchprof" in run.name or not any(measured(run, s) for s in ("t3", "t5", "o1024")):
            continue
        for path in sorted(run.glob("*.steps.csv")):
            with path.open() as f:
                for step in csv.DictReader(f):
                    if float(step["ms"]) > STALL_MS:
                        found += 1
                        print(f"  ERROR {run.name} {path.name.removesuffix('.steps.csv')}: step {step['i']} "
                              f"took {float(step['ms']):.0f} ms ({int(step['ctx_tokens']) + int(step['gen_tokens'])} tokens)")
    if not found:
        print("  none")


def main():
    stall_check()
    print()
    eplb()
    print()
    o1024()
    print()
    t7_server()
    print()
    t7_probes()
    print()
    ceilings()


if __name__ == "__main__":
    main()
