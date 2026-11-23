"""Summarise a router-logging run (ROUTER_LOG=1 in slurm/serve.sbatch).

    python3 analysis/router_stats.py results/sweeps/<job>-<layout>-<NxG>-router

Reads router/meta.json, router/router-pp*.bin and summary.csv from the run and
writes router_summary.csv: per sweep point and pass size, how many distinct
experts a pass activates in one MoE layer (these are the expert weights the step
reads from HBM) and how uneven they would be if the experts were spread evenly
over EP_SIZE GPUs (TEP's busiest GPU sets the layer's pace). Run it on Kuma; the
.bin files are not tracked by git.
"""

import csv
import json
import statistics
import struct
import sys
from collections import defaultdict
from pathlib import Path

EP_SIZE = 8


def read_records(router_dir):
    """Yield (stage, epoch, pass, layer, tokens, counts) from every pipeline stage's file."""
    meta = json.loads((router_dir / "meta.json").read_text())
    header = struct.Struct(meta["header"])
    counts = struct.Struct(f"<{meta['n_experts']}H")
    files = sorted(router_dir.glob("router-pp*.bin"))
    if not files:
        sys.exit(f"no router-pp*.bin in {router_dir}")
    for path in files:
        data = path.read_bytes()
        size = header.size + counts.size
        for offset in range(0, len(data) - size + 1, size):  # a killed job can leave a partial record
            epoch, index, layer, tokens = header.unpack_from(data, offset)
            yield path.stem, epoch, index, layer, tokens, counts.unpack_from(data, offset + header.size)


def windows(sweep_dir):
    """Measured window of each sweep point; warm-up requests fall outside them."""
    summary = sweep_dir / "summary.csv"
    if not summary.exists():
        return []
    with summary.open() as f:
        return [(f"b{r['batch']}_i{r['input_len']}_o{r['output_len']}"
                 + ("" if r.get("text", "random") == "random" else f"_{r['text']}"),
                 float(r["start_epoch"]), float(r["end_epoch"]))
                for r in csv.DictReader(f) if r["status"] == "ok" and r.get("start_epoch")]


def busiest_gpu(counts):
    """Distinct active experts on the GPU that holds the most, with experts spread evenly."""
    per_gpu = len(counts) // EP_SIZE
    return max(sum(1 for c in counts[i:i + per_gpu] if c) for i in range(0, len(counts), per_gpu))


def main(sweep_dir):
    sweep_dir = Path(sweep_dir)
    spans = windows(sweep_dir)
    distinct, busiest, passes, totals, n_experts = defaultdict(list), defaultdict(list), defaultdict(set), {}, 0
    for stage, epoch, index, layer, tokens, counts in read_records(sweep_dir / "router"):
        n_experts = len(counts)
        point = next((name for name, start, end in spans if start <= epoch <= end), None) if spans else "all"
        if point is None:
            continue
        active = sum(1 for c in counts if c)
        distinct[point, tokens].append(active)
        busiest[point, tokens].append(busiest_gpu(counts))
        passes[point, tokens].add((stage, index))
        layer_total = totals.setdefault((point, stage, layer), [0] * n_experts)
        for i, c in enumerate(counts):
            layer_total[i] += c
    if not distinct:
        sys.exit("no router records fall inside the sweep windows")

    # Share of a layer's experts that no token of the point ever used.
    unused = defaultdict(list)
    for (point, _, _), layer_total in totals.items():
        unused[point].append(sum(1 for c in layer_total if c == 0) / n_experts)

    rows = []
    for (point, tokens), active in sorted(distinct.items()):
        mean_active = statistics.mean(active)
        mean_busiest = statistics.mean(busiest[point, tokens])
        rows.append({"point": point, "pass_tokens": tokens, "passes": len(passes[point, tokens]),
                     "distinct_experts_mean": round(mean_active, 1), "distinct_experts_min": min(active),
                     "distinct_experts_max": max(active), "distinct_share": round(mean_active / n_experts, 3),
                     "busiest_gpu_experts": round(mean_busiest, 1),
                     "ep_imbalance": round(mean_busiest / (mean_active / EP_SIZE), 2),
                     "point_unused_share_mean": round(statistics.mean(unused[point]), 3),
                     "point_unused_share_max": round(max(unused[point]), 3)})
    out = sweep_dir / "router_summary.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    for r in rows:
        if r["passes"] >= 3:
            print(f"  {r['point']:<16} tokens={r['pass_tokens']:<6} passes={r['passes']:<5} "
                  f"distinct={r['distinct_experts_mean']:<6} of {n_experts}  ep_imbalance={r['ep_imbalance']}")


if __name__ == "__main__":
    main(sys.argv[1])
