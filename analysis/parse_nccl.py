"""Turn the nccl-tests tables in results/nccl/first-runs/<job>-<N>x<G>/ into CSVs.

    python analysis/parse_nccl.py

Writes, next to the raw results:
    nccl_tidy.csv   one row per job, test, scope and message size
    nccl_fits.csv   t = alpha + size / beta, per job, test, scope and regime

The tests' time is the out-of-place average in microseconds. Fits minimise
relative error, since times span four orders of magnitude. One straight line
does not fit 8 B to 128 MB (NCCL switches protocol on the way), so there is one
fit for the latency-bound end and one for the bandwidth-bound end. Predictions
interpolate the table directly (analysis/predict_comm.py); the fits are a
summary for the report.

Also prints where repeated runs of the same measurement disagree.
"""

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

NCCL_DIR = Path(__file__).resolve().parents[1] / "results/nccl/first-runs"
JOB_DIR = re.compile(r"(\d+)-(\d+)x(\d+)$")
RESULT_FILE = re.compile(r"(all_reduce|all_gather|reduce_scatter|sendrecv)-(\w+)\.txt$")
RANK = re.compile(r"#\s+Rank\s+\d+ .*? on\s+(\S+) device\s+\d+")
ROW = re.compile(r"^\s+(\d+)\s+(\d+)\s+\S+\s+\S+\s+-?\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)")

REGIMES = {"latency": (8, 2**16), "bandwidth": (2**23, 2**27)}
SPREAD_SIZES = (8, 2**20, 2**27)
SPREAD_FLAG = 1.2


def parse_table(path):
    """Hosts of the ranks (in rank order) and the rows of one nccl-tests output."""
    hosts, rows = [], []
    for line in path.read_text(errors="replace").splitlines():
        if rank := RANK.match(line):
            hosts.append(rank.group(1))
        elif (row := ROW.match(line)) and int(row.group(1)) > 0:  # all_gather prints 0-byte rows
            rows.append({"size_bytes": int(row.group(1)), "time_us": float(row.group(3)),
                         "algbw_gbs": float(row.group(4)), "busbw_gbs": float(row.group(5)),
                         "wrong": row.group(6)})
    return hosts, rows


def load():
    tidy = []
    for job_dir in sorted(p for p in NCCL_DIR.iterdir() if p.is_dir()):
        job = JOB_DIR.match(job_dir.name)
        if not job:
            continue
        for path in sorted(job_dir.glob("*.txt")):
            result = RESULT_FILE.match(path.name)
            if not result:
                continue
            hosts, rows = parse_table(path)
            if not rows:
                print(f"no data in {path}")
                continue
            common = {"job": job.group(1), "topology": f"{job.group(2)}x{job.group(3)}",
                      "test": result.group(1), "scope": result.group(2), "ranks": len(hosts),
                      "nodes": len(set(hosts)), "hosts": " ".join(dict.fromkeys(hosts))}
            tidy += [{**common, **row} for row in rows]
    return tidy


def fit(points):
    """Weighted least squares of t = alpha + slope * size, with weights 1 / t^2."""
    w = [1 / t**2 for _, t in points]
    sw, sx, sy = sum(w), sum(wi * s for wi, (s, _) in zip(w, points)), sum(wi * t for wi, (_, t) in zip(w, points))
    sxx = sum(wi * s * s for wi, (s, _) in zip(w, points))
    sxy = sum(wi * s * t for wi, (s, t) in zip(w, points))
    slope = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
    alpha = (sy - slope * sx) / sw
    return alpha, slope, statistics.mean(abs(alpha + slope * s - t) / t for s, t in points)


def fits(tidy):
    groups = defaultdict(list)
    for row in tidy:
        groups[row["job"], row["topology"], row["test"], row["scope"], row["ranks"], row["nodes"]].append(row)
    out = []
    for (job, topology, test, scope, ranks, nodes), rows in sorted(groups.items()):
        for regime, (low, high) in REGIMES.items():
            points = [(r["size_bytes"], r["time_us"]) for r in rows if low <= r["size_bytes"] <= high]
            alpha, slope, error = fit(points)
            out.append({"job": job, "topology": topology, "test": test, "scope": scope, "ranks": ranks,
                        "nodes": nodes, "regime": regime, "alpha_us": round(alpha, 2),
                        # bytes per microsecond is MB/s; report GB/s.
                        "beta_gbs": round(1e-3 / slope, 2) if slope > 0 else "",
                        "mean_rel_err": round(error, 3), "points": len(points)})
    return out


def report_spread(tidy):
    """Slowest over fastest time of runs that repeat the same (topology, test, scope, size)."""
    groups = defaultdict(dict)
    for row in tidy:
        groups[row["topology"], row["test"], row["scope"], row["size_bytes"]][row["job"]] = row
    print(f"Repeated runs that differ by more than {SPREAD_FLAG}x (slowest / fastest):")
    flagged = False
    for (topology, test, scope, size), runs in sorted(groups.items()):
        times = sorted(runs.values(), key=lambda r: r["time_us"])
        if size in SPREAD_SIZES and len(runs) > 1 and times[-1]["time_us"] / times[0]["time_us"] > SPREAD_FLAG:
            flagged = True
            print(f"  {topology} {test}-{scope} {size} B: {times[-1]['time_us'] / times[0]['time_us']:.2f}x, "
                  f"slow job {times[-1]['job']} ({times[-1]['hosts']}), fast job {times[0]['job']} ({times[0]['hosts']})")
    if not flagged:
        print("  none")


def write(rows, path):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    tidy = load()
    write(tidy, NCCL_DIR / "nccl_tidy.csv")
    write(fits(tidy), NCCL_DIR / "nccl_fits.csv")
    report_spread(tidy)


if __name__ == "__main__":
    main()
