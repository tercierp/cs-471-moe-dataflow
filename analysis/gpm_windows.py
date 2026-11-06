"""Average GPU activity (NVML GPM, from nvidia-smi dmon) over each sweep point.

    python analysis/gpm_windows.py results/sweeps/<job>-TP8-2x4

Reads gpm-<host>.csv (one per node), summary.csv and hbm_peak.jsonl from the
sweep directory and writes gpm_summary.csv: per point and node, the mean of each
metric over all GPUs, plus the lowest and highest per-GPU DRAM activity (expert
imbalance under TEP shows up as a spread). The first and last TRIM seconds of a
window are dropped: they hold the ramp-up and drain of the request waves.

dmon prints local time; run this on Kuma (same time zone as the compute nodes).
"""

import csv
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

TRIM = 2.0
KEYS = ("date", "time", "gpu")


def read_dmon(path):
    """Rows of one dmon CSV as {epoch, gpu, metric: value}; '-' samples are skipped."""
    rows, header = [], None
    for line in path.read_text().splitlines():
        fields = [f.strip() for f in line.split(",")]
        if line.startswith("#"):
            header = header or [f.lstrip("#").strip().lower() for f in fields]
            continue
        if not header or len(fields) != len(header):
            continue
        sample = dict(zip(header, fields))
        epoch = time.mktime(time.strptime(sample["date"] + sample["time"], "%Y%m%d%H:%M:%S"))
        values = {k: float(v) for k, v in sample.items() if k not in KEYS and v.replace(".", "", 1).isdigit()}
        rows.append({"epoch": epoch, "gpu": int(sample["gpu"]), **values})
    return rows


def window(samples, start, end):
    inside = [s for s in samples if start + TRIM <= s["epoch"] <= end - TRIM]
    if not inside:
        return None
    per_gpu = defaultdict(list)
    for s in inside:
        per_gpu[s["gpu"]].append(s)
    out = {"samples": len(inside)}
    for m in sorted({k for s in inside for k in s} - {"epoch", "gpu"}):
        out[m] = round(statistics.mean(s[m] for s in inside if m in s), 1)
    dram = [statistics.mean(s["dram"] for s in rows if "dram" in s) for rows in per_gpu.values()
            if any("dram" in s for s in rows)]
    if dram:
        out["dram_min_gpu"], out["dram_max_gpu"] = round(min(dram), 1), round(max(dram), 1)
    return out


def main(sweep_dir):
    sweep_dir = Path(sweep_dir)
    nodes = {p.stem.removeprefix("gpm-"): read_dmon(p) for p in sorted(sweep_dir.glob("gpm-*.csv"))}
    windows = []
    peak = sweep_dir / "hbm_peak.jsonl"
    for line in peak.read_text().splitlines() if peak.exists() else []:
        test = json.loads(line)
        windows.append({"point": f"hbm_peak_{test['test']}", "gb_per_s": test["gb_per_s"],
                        "start": test["start_epoch"], "end": test["end_epoch"]})
    summary = sweep_dir / "summary.csv"
    with summary.open() if summary.exists() else open("/dev/null") as f:
        for row in csv.DictReader(f):
            if row["status"] == "ok" and row.get("start_epoch"):
                windows.append({"point": f"b{row['batch']}_i{row['input_len']}_o{row['output_len']}",
                                "start": float(row["start_epoch"]), "end": float(row["end_epoch"])})

    rows = []
    for w in windows:
        for node, samples in nodes.items():
            stats = window(samples, w["start"], w["end"])
            if stats:
                rows.append({"point": w["point"], "node": node, "gb_per_s": w.get("gb_per_s", ""), **stats})
    # dmon prints whatever columns the driver offers; keep them all, in first-seen order.
    fields = list(dict.fromkeys(k for r in rows for k in r))
    out = sweep_dir / "gpm_summary.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
