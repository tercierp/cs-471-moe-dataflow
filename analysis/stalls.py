"""Engine stalls in one run, and whether each was the first step of its size in the job.

    python3 analysis/stalls.py results/sweeps/<run> [--log logs/<job name>-<job>.out] [--ms 5000]

Reads every *.steps.csv of the run (measured runs, T3 probes, the stall set's passes and
warm-ups), orders the steps by engine step index (one counter per server), and prints:

    each step over --ms   its shape, how many earlier steps of the job had the same number
                          of tokens, and the median of the other steps of that size
    mixed steps           steps that carry prefill and decode together and exceed the
                          256-token CUDA-graph limit: how many were the first of their size,
                          how many repeated one, and how many of each stalled

A stall only on first sizes, with later steps of the same size at the usual time, points
to a one-time compile or autotune (report, Limitations; PLAN item 2).

With --log, also prints the server log lines just before each stalled step's Iteration
line, without the other Iteration lines: vLLM logs a step when it ends, so whatever was
compiled or autotuned during the stall is logged just before it.

Profiled runs (-torchprof, -nsys) have long steps where the profiler writes its trace.
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

GRAPH_LIMIT = 256   # vLLM's default CUDA-graph capture size here
CONTEXT_LINES = 20


def read_steps(run):
    """Every logged engine step of a run, once each, in engine order."""
    steps = {}
    for path in sorted(run.glob("*.steps.csv")):
        with path.open() as f:
            for s in csv.DictReader(f):
                step = {k: int(s[k]) for k in ("i", "ctx_reqs", "ctx_tokens", "gen_reqs", "gen_tokens")}
                step.update(ms=float(s["ms"]), file=path.name.removesuffix(".steps.csv"))
                steps.setdefault(step["i"], step)
    return [steps[i] for i in sorted(steps)]


def log_context(log, indices):
    """{step index: the non-Iteration log lines just before that step's Iteration line}."""
    lines = log.read_text(errors="replace").splitlines()
    found = {}
    for n, line in enumerate(lines):
        for i in indices:
            if i not in found and f"Iteration({i}):" in line:
                before = [x for x in lines[max(0, n - 2000):n] if "Iteration(" not in x]
                found[i] = before[-CONTEXT_LINES:]
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--log", type=Path, help="the job's server log, to show what ran during each stall")
    parser.add_argument("--ms", type=float, default=5000, help="a step longer than this is a stall")
    args = parser.parse_args()

    steps = read_steps(args.run)
    by_size, seen = defaultdict(list), defaultdict(int)
    stalls = []
    mixed = {"first": [0, 0], "repeat": [0, 0]}   # [steps, stalled]
    for s in steps:
        size = s["ctx_tokens"] + s["gen_tokens"]
        stalled = s["ms"] > args.ms
        if stalled:
            stalls.append((s, size, seen[size]))
        if s["ctx_reqs"] and s["gen_reqs"] and size > GRAPH_LIMIT:
            counts = mixed["first" if seen[size] == 0 else "repeat"]
            counts[0] += 1
            counts[1] += stalled
        seen[size] += 1
        by_size[size].append(s)

    print(f"{args.run.name}: {len(steps)} steps, {len(stalls)} over {args.ms:.0f} ms")
    for s, size, earlier in stalls:
        others = [o["ms"] for o in by_size[size] if o is not s]
        usual = f"{statistics.median(others):.1f} ms" if others else "none"
        print(f"  step {s['i']} in {s['file']}: {s['ms']:.0f} ms, {s['ctx_reqs']} prefill request(s) of "
              f"{s['ctx_tokens']} tokens + {s['gen_reqs']} decodes = {size} tokens; earlier steps of this size: "
              f"{earlier}, other steps of this size: {len(others)}, median {usual}")
    first, repeat = mixed["first"], mixed["repeat"]
    print(f"mixed steps over {GRAPH_LIMIT} tokens: {first[0]} first of their size ({first[1]} stalled), "
          f"{repeat[0]} repeating a size ({repeat[1]} stalled)")

    if args.log and stalls:
        context = log_context(args.log, [s["i"] for s, _, _ in stalls])
        for s, _, _ in stalls:
            print(f"\n--- log before step {s['i']} ({s['ms']:.0f} ms)")
            print("\n".join(context.get(s["i"], ["(step not found in the log)"])))


if __name__ == "__main__":
    main()
