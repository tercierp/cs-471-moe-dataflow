"""CPU load per node while each measured run or probe condition ran (PLAN item 3).

    python3 analysis/cpu_load.py results/sweeps/<job>-<layout>-<NxG>-cpulog   # CPU_LOG=1 serve run
    python3 analysis/cpu_load.py results/nccl/<job>-4x2-t7                    # ar_probe run

Reads what benchmarks/cpu_sample.py wrote on every node (cpu-, threads-, procs-<node>.csv)
and the time windows of the run: summary.csv (serve) or windows.csv (probe). Per window and
node it prints how many cores were over 50% and 90% busy (median and max over 1 s samples),
the busy time of the node and of our processes in cores, and our busiest threads: name,
median share of a core, the cores they ran on, and the cores their process may use.
With the probe, it first prints cores.txt: the cores the test ranks and the busy loops may use.

Shows whether the server keeps as many cores busy as the probe's busy loops that slowed
nccl-tests, and whether NCCL's proxy threads share their cores (report, T7).
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

MIN_CORES = 0.3     # threads below this median share of a core are left out
MIN_PRESENT = 0.5   # and threads seen in fewer than half the window's samples
TOP = 12


def windows(run):
    summary, probe = run / "summary.csv", run / "windows.csv"
    if summary.exists():
        with summary.open() as f:
            return [(f"b{r['batch']}_i{r['input_len']}_o{r['output_len']}{r.get('tag') or ''}",
                     float(r["start_epoch"]), float(r["end_epoch"]))
                    for r in csv.DictReader(f) if r.get("start_epoch")]
    with probe.open() as f:
        return [(r["name"], float(r["start_epoch"]), float(r["end_epoch"])) for r in csv.DictReader(f)]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--window", help="only windows whose name contains this")
    args = parser.parse_args()

    if (args.run / "cores.txt").exists():
        print("cores the test ranks and busy loops may use (cores.txt):")
        print((args.run / "cores.txt").read_text().rstrip(), "\n")

    hosts = sorted(p.name.removeprefix("cpu-").removesuffix(".csv") for p in args.run.glob("cpu-*.csv"))
    if not hosts:
        raise SystemExit(f"no cpu-<node>.csv in {args.run}: not a CPU_LOG run")
    data = {}
    for h in hosts:
        procs = {r["pid"]: r for r in rows(args.run / f"procs-{h}.csv")}
        data[h] = (rows(args.run / f"cpu-{h}.csv"), rows(args.run / f"threads-{h}.csv"), procs)

    for name, start, end in windows(args.run):
        if args.window and args.window not in name:
            continue
        print(f"{name} ({end - start:.0f} s)")
        for h in hosts:
            cpu, threads, procs = data[h]
            samples = [r for r in cpu if start <= float(r["epoch"]) <= end]
            if not samples:
                print(f"  {h}: no samples")
                continue
            col = lambda k: [float(r[k]) for r in samples]
            print(f"  {h}: {samples[0]['cores']} cores; over 50% busy: median {statistics.median(col('busy50')):.0f}"
                  f" (max {max(col('busy50')):.0f}), over 90%: median {statistics.median(col('busy90')):.0f}"
                  f" (max {max(col('busy90')):.0f}); busy {statistics.median(col('busy')):.1f} cores,"
                  f" ours {statistics.median(col('ours')):.1f}")
            per_thread = defaultdict(list)
            for r in threads:
                if start <= float(r["epoch"]) <= end:
                    per_thread[(r["pid"], r["tid"], r["name"])].append((float(r["cores"]), r["cpu"]))
            hot = []
            for (pid, tid, tname), seen in per_thread.items():
                share = statistics.median(c for c, _ in seen)
                if share >= MIN_CORES and len(seen) >= MIN_PRESENT * len(samples):
                    hot.append((share, tname, pid, tid, sorted({int(c) for _, c in seen}), len(seen)))
            for share, tname, pid, tid, ran_on, n in sorted(hot, reverse=True)[:TOP]:
                p = procs.get(pid, {})
                on = ",".join(map(str, ran_on)) if len(ran_on) <= 6 else f"{len(ran_on)} cores"
                print(f"    {share:4.2f} core  {tname:<16} pid {pid} tid {tid}  ran on {on}"
                      f"  allowed {p.get('allowed', '?')}  ({p.get('name', '?')}; {n}/{len(samples)} samples)")
        print()


if __name__ == "__main__":
    main()
