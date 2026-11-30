"""PLAN item 4: why TTFT is shorter with real prompts at batch 8 with 32K inputs.

    python3 analysis/ttft_order.py results/sweeps/<job>-<layout>-2x4-ttft

Reads a SWEEP=ttft run (benchmarks/sweep.py), which serves the point with random tokens and
then with real text on the same server. Per text, on one time line from the first request's
arrival at the engine (all times from the server log, in milliseconds):

    client     each request's TTFT (--save-detailed); the first wave is the first 8 requests,
               sent together, the rest start as earlier ones finish
    arrivals   when each request of the first wave reached the engine, after tokenization:
               a steady gap means the server tokenizes the prompts one after another
    engine     when the first step ran, and when each first-wave request finished its prefill
               (vLLM schedules first come, first served, so the k-th request is done once
               the steps have processed k x 32K prompt tokens); idle time between steps
    offset     client TTFT minus the engine's first token, per first-wave request in order:
               the time before the first arrival plus streaming the token back

If the texts differ in the offset or in the arrival gaps, the difference lies before the
engine (tokenization); if they differ in the engine's first-token times, it lies in
scheduling.
"""

import csv
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

POINT = "b8_i32768_o128"
BATCH, INPUT = 8, 32768


def seconds(log_time):
    """Seconds of a log time such as 11-29 14:03:12.345 (the year does not matter)."""
    return datetime.strptime(f"2000-{log_time}", "%Y-%m-%d %H:%M:%S.%f").timestamp()


def fmt(values):
    return " ".join(f"{v:.2f}" for v in values)


def one_text(run, text):
    name = POINT + ("" if text == "random" else f"_{text}")
    result = json.loads((run / f"{name}.json").read_text())
    ttfts = result.get("ttfts")
    with (run / f"{name}.steps.csv").open() as f:
        steps = list(csv.DictReader(f))
    with (run / f"{name}.requests.csv").open() as f:
        # Completions only: with random tokens the benchmark client first calls the server's
        # tokenize endpoint once (a "tokenize-" request), which is not a timed request.
        arrivals = sorted(seconds(r["log_time"]) for r in csv.DictReader(f) if r["request"].startswith("cmpl-"))
    if not ttfts or not arrivals or not steps or "log_time" not in steps[0]:
        print(f"{text}: missing per-request TTFTs, arrivals or step times")
        return None
    t0 = arrivals[0]
    ends = [seconds(s["log_time"]) - t0 for s in steps]
    durations = [float(s["ms"]) / 1000 for s in steps]
    idle = sum(max(0.0, e - prev - d) for prev, e, d in zip(ends, ends[1:], durations[1:]))
    first_tokens, done = [], 0
    for s, end in zip(steps, ends):
        done += int(s["ctx_tokens"])
        while len(first_tokens) < BATCH and done >= (len(first_tokens) + 1) * INPUT:
            first_tokens.append(end)
    wave = sorted(ttfts[:BATCH])
    offsets = [c - e for c, e in zip(wave, first_tokens)]
    gaps = [b - a for a, b in zip(arrivals[:BATCH], arrivals[1:BATCH])]
    print(f"{text}: {len(ttfts)} requests, TTFT mean {statistics.mean(ttfts):.2f} s, "
          f"median {statistics.median(ttfts):.2f} s")
    print(f"  first wave TTFT, sorted (s):          {fmt(wave)}")
    print(f"  arrivals at the engine (s):           {fmt(a - t0 for a in arrivals[:BATCH])}"
          f"   median gap {statistics.median(gaps):.3f} s")
    print(f"  engine first step ends at (s):        {ends[0]:.2f} (took {durations[0]:.2f})")
    print(f"  engine first tokens, first wave (s):  {fmt(first_tokens)}")
    print(f"  offset, client minus engine (s):      {fmt(offsets)}   median {statistics.median(offsets):.3f}")
    print(f"  engine idle between steps:            {idle:.2f} s over {ends[-1] + durations[0]:.1f} s")
    return {"ttft": statistics.mean(ttfts), "gap": statistics.median(gaps),
            "engine": statistics.mean(first_tokens), "offset": statistics.median(offsets)}


def main():
    run = Path(sys.argv[1])
    print(run.name)
    res = {text: one_text(run, text) for text in ("random", "speed")}
    if all(res.values()):
        r, s = res["random"], res["speed"]
        print(f"real minus random: mean TTFT {s['ttft'] - r['ttft']:+.2f} s, arrival gap {s['gap'] - r['gap']:+.3f} s, "
              f"engine first tokens {s['engine'] - r['engine']:+.2f} s, offset {s['offset'] - r['offset']:+.3f} s")


if __name__ == "__main__":
    main()
