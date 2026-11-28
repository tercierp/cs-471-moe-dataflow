"""Combine repeated runs of each sweep point into one result per configuration.

    python analysis/aggregate_runs.py [sweeps_dir]     # default results/sweeps

Writes to the sweeps directory:
    aggregate.csv     per configuration, point and metric: runs, centre, min, max
    comparisons.csv   TP8 vs TEP8 and 2x4 vs 4x2 at each point and metric
    stalls.csv        the points left out for an engine stall: job, configuration, point,
                      and each stalled step (index, tokens, ms)

Only the final campaign's T4 runs with full DeepGEMM warm-up count (analysis/run_filter.py):
folders named <job>-<layout>-<NxG> (so not -router runs, which are eager, nor
interventions), from run_filter.FIRST_JOB on, whose env.txt records sweep=t4 and
deep_gemm_warmup=full, and their points with status ok (every request completed). T5
and preliminary jobs measure some of the same points but are not T4 runs. Every point
should then have RUNS_PER_POINT runs per configuration: the script prints any with fewer,
and if a top-up run gives a point more, the first RUNS_PER_POINT by job ID count (a rule
set before the runs, PLAN item 1). Runs on a node in EXCLUDED_NODES are left out, using the node list in the run's
env.txt, and the script prints which. Runs without a node list are kept and printed too.

An engine step over STALL_MS is an error. Without full warm-up, the first step of a new
size could stall about 10 s while DeepGEMM compiled a kernel (no step fell between 2 and
9 s; report, Limitations). With it, a stall means the warm-up missed a kernel: the point
is left out, listed in stalls.csv, and the script exits with status 1 after writing.

A run is the unit of repetition: steps inside one job share a boot and a set of
nodes, so they are not independent. Each job gives one value per metric (its
median), and jobs are then combined:
    latencies    median over runs, with min and max
    throughput   harmonic mean over runs (each run does the same work, so this
                 is total tokens over total time), with min and max

min_max_coverage is the probability that the true median lies between the min and
max of n runs, 1 - 2 * 0.5^n: 75% for 3 runs, 94% for 5.

Comparisons take the ratio of the two centres, never an average of ratios. If the
two sets of runs do not overlap, permutation_p is the exact two-sided probability
of that separation by chance, 2 / C(n_a + n_b, n_a): 0.10 for 3 vs 3, 0.008 for
5 vs 5. TTFT is only compared at batch 1, because at higher batches it includes
queueing behind other requests' prefills.
"""

import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from run_filter import EXCLUDED_NODES, in_campaign, run_nodes

REPO = Path(__file__).resolve().parents[1]
RUN_DIR = re.compile(r"(\d+)-(\w+)-(\d+x\d+)$")
RATES = {"output_tokens_per_s"}
PAIRS = {"layout": ("TP8", "TEP8"), "topology": ("2x4", "4x2")}

STALL_MS = 5000
RUNS_PER_POINT = 5


def stalls(sweep, row):
    """Measured steps of one point of one run that took over STALL_MS: [(index, tokens, ms)]."""
    path = sweep / f"b{row['batch']}_i{row['input_len']}_o{row['output_len']}.steps.csv"
    with path.open() as f:
        return [(int(s["i"]), int(s["ctx_tokens"]) + int(s["gen_tokens"]), float(s["ms"]))
                for s in csv.DictReader(f) if float(s["ms"]) > STALL_MS]


def run_metrics(sweep, row):
    """One value per metric for one point of one run."""
    batch, input_len, output_len = int(row["batch"]), int(row["input_len"]), int(row["output_len"])
    metrics = {"ttft_ms": float(row["median_ttft_ms"])}
    if output_len > 1:
        metrics["tpot_ms"] = float(row["median_tpot_ms"])
        metrics["output_tokens_per_s"] = float(row["output_throughput"])

    decode = full_batch_decode_ms(sweep, batch, input_len, output_len)
    if decode is not None:
        metrics["decode_step_ms"] = decode
    # Only a single request gives a prefill pass of a known size.
    with steps_file(sweep, batch, input_len, output_len).open() as f:
        prefill = [float(s["ms"]) for s in csv.DictReader(f)
                   if s["gen_reqs"] == "0" and int(s["ctx_tokens"]) == input_len]
    if batch == 1 and prefill:
        metrics["prefill_step_ms"] = statistics.median(prefill)
    return metrics


def steps_file(run, batch, input_len, output_len, text="random"):
    return run / f"b{batch}_i{input_len}_o{output_len}{'' if text == 'random' else '_' + text}.steps.csv"


def full_batch_decode_ms(run, batch, input_len, output_len, text="random"):
    """Median of a point's decode-only steps that carry the full batch (Measurement protocol),
    or None. The summary's median_decode_step_ms also counts the smaller decode steps while
    the batch fills and drains. Used by repeat_stats.py (EPLB) and poster_figures.py (T5)."""
    path = steps_file(run, batch, input_len, output_len, text)
    if not path.exists():
        return None
    with path.open() as f:
        decode = [float(s["ms"]) for s in csv.DictReader(f) if s["ctx_reqs"] == "0" and int(s["gen_reqs"]) == batch]
    return statistics.median(decode) if decode else None


def collect(sweeps_dir):
    """{(layout, topology, batch, input, output, metric): {job: value}}, failed and KV-skipped points,
    excluded and unknown-node jobs, stalled points, the number of runs left out for not being
    final-campaign T4 runs, and the planned points {(layout, topology): {(batch, input, output)}}:
    every point a run attempted (ok or failed), so a point that failed in every run still shows."""
    values, failed, kv_skipped, excluded, unknown, stalled, other = defaultdict(dict), 0, 0, {}, [], [], 0
    planned = defaultdict(set)
    for sweep in sorted(p for p in sweeps_dir.iterdir() if p.is_dir()):
        name = RUN_DIR.match(sweep.name)
        summary = sweep / "summary.csv"
        if not name or not summary.exists():
            continue
        if not in_campaign(sweep, "t4"):
            other += 1
            continue
        job, layout, topology = name.groups()
        with summary.open() as f:
            rows = list(csv.DictReader(f))
        # T5 jobs also hold real-prompt rows (text=speed) for the same points: keep random
        # tokens only, or a job's real-prompt row would overwrite its random one.
        rows = [row for row in rows if row.get("text", "random") == "random"]
        ok = [row for row in rows if row["status"] == "ok"]
        kv_skipped += sum(row["status"].startswith("skipped") for row in rows)
        failed += sum(row["status"] != "ok" and not row["status"].startswith("skipped") for row in rows)
        nodes = run_nodes(sweep)
        if nodes & EXCLUDED_NODES:
            excluded[job] = sorted(nodes & EXCLUDED_NODES)
            continue
        planned[(layout, topology)].update((int(r["batch"]), int(r["input_len"]), int(r["output_len"]))
                                           for r in rows if not r["status"].startswith("skipped"))
        if not ok:
            continue
        if not nodes:
            unknown.append(job)
        for row in ok:
            point = (layout, topology, int(row["batch"]), int(row["input_len"]), int(row["output_len"]))
            long_steps = stalls(sweep, row)
            if long_steps:
                stalled.append({"job": job, "layout": layout, "topology": topology,
                                "point": f"b{point[2]}_i{point[3]}_o{point[4]}",
                                "steps": " ".join(f"{i}:{tokens}:{ms:.0f}" for i, tokens, ms in long_steps)})
                continue
            for metric, value in run_metrics(sweep, row).items():
                values[(*point, metric)][job] = value
    return values, failed, kv_skipped, excluded, unknown, stalled, other, planned


def summarise(values):
    rows = []
    for (layout, topology, batch, input_len, output_len, metric), runs in sorted(values.items()):
        data = list(runs.values())
        rows.append({"layout": layout, "topology": topology, "batch": batch, "input_len": input_len,
                     "output_len": output_len, "metric": metric, "runs": len(data),
                     "centre": round(statistics.harmonic_mean(data) if metric in RATES else statistics.median(data), 3),
                     "centre_kind": "harmonic_mean" if metric in RATES else "median",
                     "min": round(min(data), 3), "max": round(max(data), 3),
                     "min_max_coverage": round(1 - 2 * 0.5 ** len(data), 3) if len(data) > 1 else "",
                     "jobs": " ".join(sorted(runs))})
    return rows


def compare(rows):
    by_key = {(r["layout"], r["topology"], r["batch"], r["input_len"], r["output_len"], r["metric"]): r for r in rows}
    out = []
    for (layout, topology, batch, input_len, output_len, metric), a in sorted(by_key.items()):
        if metric == "ttft_ms" and batch > 1:
            continue
        for kind, (first, second) in PAIRS.items():
            if (layout if kind == "layout" else topology) != first:
                continue
            other = (second, topology) if kind == "layout" else (layout, second)
            b = by_key.get((*other, batch, input_len, output_len, metric))
            if b is None:
                continue
            verdict = "single run" if a["runs"] < 2 or b["runs"] < 2 else (
                "ranges overlap" if a["min"] <= b["max"] and b["min"] <= a["max"] else "separated")
            out.append({"compare": kind, "a": f"{a['layout']} {a['topology']}", "b": f"{b['layout']} {b['topology']}",
                        "batch": batch, "input_len": input_len, "output_len": output_len, "metric": metric,
                        "runs_a": a["runs"], "runs_b": b["runs"], "centre_a": a["centre"], "centre_b": b["centre"],
                        "ratio_b_over_a": round(b["centre"] / a["centre"], 3), "verdict": verdict,
                        "permutation_p": round(2 / math.comb(a["runs"] + b["runs"], a["runs"]), 4)
                        if verdict == "separated" else ""})
    return out


def write(rows, path):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    sweeps_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results/sweeps"
    values, failed, kv_skipped, excluded, unknown, stalled, other, planned = collect(sweeps_dir)
    values = {key: dict(sorted(runs.items(), key=lambda kv: int(kv[0]))[:RUNS_PER_POINT])
              for key, runs in values.items()}
    rows = summarise(values)
    write(rows, sweeps_dir / "aggregate.csv")
    comparisons = compare(rows)
    write(comparisons, sweeps_dir / "comparisons.csv")
    write(stalled, sweeps_dir / "stalls.csv")
    print(f"left out {other} runs that are not final-campaign T4 runs with full warm-up")
    print(f"{failed} failed points (not every request completed, or the client failed); "
          f"{kv_skipped} points skipped for not fitting the KV cache")
    points = set().union(*planned.values()) if planned else set()
    short = [f"{layout} {topology} b{b}_i{i}_o{o} ({len(values.get((layout, topology, b, i, o, 'ttft_ms'), {}))})"
             for layout, topology in sorted(planned) for b, i, o in sorted(points)
             if len(values.get((layout, topology, b, i, o, "ttft_ms"), {})) < RUNS_PER_POINT]
    print(f"points with fewer than {RUNS_PER_POINT} runs: {', '.join(short) or 'none'}")
    print(f"left out {len(excluded)} runs on excluded nodes: "
          + (", ".join(f"{job} ({' '.join(hosts)})" for job, hosts in excluded.items()) or "none"))
    print(f"kept {len(unknown)} runs with no node list: {' '.join(unknown) or 'none'}")
    print("\nconfiguration        point            metric               runs   centre      min      max")
    for r in rows:
        point = f"b{r['batch']}_i{r['input_len']}_o{r['output_len']}"
        print(f"{r['layout'] + ' ' + r['topology']:<20} {point:<16} {r['metric']:<20} {r['runs']:>4} "
              f"{r['centre']:>8.2f} {r['min']:>8.2f} {r['max']:>8.2f}")
    print("\ncomparison              point            metric               ratio  verdict")
    for c in comparisons:
        point = f"b{c['batch']}_i{c['input_len']}_o{c['output_len']}"
        print(f"{c['a'] + ' vs ' + c['b']:<23} {point:<16} {c['metric']:<20} {c['ratio_b_over_a']:>5.2f}  {c['verdict']}"
              + (f" (p={c['permutation_p']})" if c["permutation_p"] != "" else ""))
    if stalled:
        print(f"\nERROR: {len(stalled)} points of warm-up runs have an engine stall, so the warm-up missed "
              "a kernel (left out; steps index:tokens:ms):")
        for s in stalled:
            print(f"  {s['job']} {s['layout']} {s['topology']} {s['point']}: {s['steps']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
