"""Predict the communication time of one forward pass, per layout and topology.

    python analysis/parse_nccl.py      # first: builds results/nccl/first-runs/nccl_tidy.csv
    python analysis/predict_comm.py

Writes to results/predictions/:
    comm_per_pass.csv        t_intra and t_inter of Eq. 1, per layout, topology,
                             nccl-tests job and pass size
    predicted_vs_measured.csv  the same model against the engine steps of every
                             sweep in results/sweeps/first-runs/

The model: every collective runs one after the other, each taking as long as
nccl-tests measured for that message size (log-log interpolation of the table).
Above the largest measured size (128 MB, only reached by PP boundaries) time is
scaled linearly. Nothing else is modelled, so the gap to a measured step is compute, HBM, kernel
launch and waiting. It ignores any overlap between collectives and kernels.

Collective schedule, read from vLLM's glm5next model (main branch, Nov 2026;
the pinned image may differ, so check against an nsys timeline):
  - each of the 45 layers does 2 all-reduces of (tokens, hidden_size) in BF16:
    attention o_proj, then the feed-forward block (FusedMoE combines routed and
    shared expert output before one late all-reduce; dense layers reduce in
    down_proj). The sparse indexer is replicated and adds no collective.
  - TEP8 has the same schedule as TP8: with DP=1 it uses no all-to-all kernels,
    and the experts' partial outputs are all-reduced over the 8 GPUs.
  - a PP stage boundary sends hidden_states and the mHC residual (hc_mult
    streams), split over the sending TP group, then all-gathers them on the
    receiving group. Assumes the node's two InfiniBand NICs share the traffic.

PP layouts are predicted for completeness, but vLLM main gates PP off for this
model: glm5next implements no make_empty_intermediate_tensors, and drops the
deferred mHC state at a stage boundary.
"""

import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TIDY = REPO / "results/nccl/first-runs/nccl_tidy.csv"
OUT = REPO / "results/predictions"

# GLM-5.3-Flash config.json (revision in scratch.lock).
HIDDEN_SIZE = 4096
NUM_LAYERS = 45
HC_MULT = 4
ACTIVATION_BYTES = 2  # BF16
# 2 per layer plus the vocab-parallel embedding's, all of tokens x hidden size: 91 in every trace.
ALL_REDUCES_PER_PASS = 2 * NUM_LAYERS + 1
NICS_PER_NODE = 2  # mlx5_2, mlx5_3 in env.txt; confirm in the NCCL INIT logs

PASS_SIZES = {"decode": [1, 8, 32, 128], "prefill": [512, 2048, 4096, 8192]}

# For each layout: TP group size, then per topology the scopes that can stand in
# for the TP group's collectives (first one measured wins), and the stage boundaries.
# A scope is (topology the table comes from, scope name, crosses nodes?, note if it is a proxy).
SAME = None
LAYOUTS = {
    "TP8": {"tp": 8, "2x4": ([(SAME, "all", True, "")], []),
            "4x2": ([(SAME, "all", True, "")], [])},
    "TEP8": {"tp": 8, "2x4": ([(SAME, "all", True, "")], []),
             "4x2": ([(SAME, "all", True, "")], [])},
    "TP4xPP2": {"tp": 4, "2x4": ([(SAME, "intra", False, "")], ["inter"]),
                "4x2": ([(SAME, "tp4", True, ""),
                         (SAME, "all", True, "proxy: 8 ranks on 4 nodes stand in for 4 ranks on 2 nodes")], ["inter"])},
    "TP2xPP4": {"tp": 2, "2x4": ([(SAME, "tp2", False, ""),
                                  ("4x2", "intra", False, "proxy: same NV6 GPU pair, measured in a 4x2 job")],
                                 ["intra", "inter", "intra"]),
                "4x2": ([(SAME, "intra", False, "")], ["inter", "inter", "inter"])},
}


def load_tables():
    tables, jobs = defaultdict(list), defaultdict(set)
    with TIDY.open() as f:
        for row in csv.DictReader(f):
            tables[row["job"], row["test"], row["scope"]].append((int(row["size_bytes"]), float(row["time_us"])))
            jobs[row["topology"]].add(row["job"])
    return {key: sorted(points) for key, points in tables.items()}, {k: sorted(v) for k, v in jobs.items()}


def interpolate(points, size):
    """Log-log linear between measured sizes; linear in size above the largest one."""
    if size >= points[-1][0]:  # bandwidth-bound by then; only PP boundaries get here
        return points[-1][1] * size / points[-1][0]
    if size < points[0][0]:
        raise ValueError(f"{size} B is below the smallest measured size {points[0][0]}")
    for (s0, t0), (s1, t1) in zip(points, points[1:]):
        if s0 <= size <= s1:
            return t0 * (t1 / t0) ** (math.log(size / s0) / math.log(s1 / s0))


def pick_scope(tables, jobs, job, candidates, tests):
    """First candidate scope with data for every test: (job holding it, scope, crosses nodes, note)."""
    for source, scope, crosses, note in candidates:
        source_job = job if source is SAME else jobs[source][-1]
        if all((source_job, test, scope) in tables for test in tests):
            return source_job, scope, crosses, note
    raise LookupError(f"no table for {candidates} in job {job}")


def predict(tables, jobs, layout, topology, job, tokens):
    spec = LAYOUTS[layout]
    candidates, boundaries = spec[topology]
    tp = spec["tp"]
    tests = ["all_reduce"] + (["all_gather"] if boundaries else [])
    tp_job, tp_scope, crosses, note = pick_scope(tables, jobs, job, candidates, tests)

    activations = tokens * HIDDEN_SIZE * ACTIVATION_BYTES
    all_reduces_ms = ALL_REDUCES_PER_PASS * interpolate(tables[tp_job, "all_reduce", tp_scope], activations) / 1e3

    # hidden_states plus the mHC residual, which is hc_mult streams wide.
    boundary_bytes = activations * (1 + HC_MULT)
    intra_ms, inter_ms = 0.0, 0.0
    for kind in boundaries:
        if kind == "inter":
            inter_ms += interpolate(tables[job, "sendrecv", "pair"], boundary_bytes / NICS_PER_NODE) / 1e3
        else:
            intra_ms += interpolate(tables[job, "sendrecv", "intra"], boundary_bytes / tp) / 1e3
        gather_ms = interpolate(tables[tp_job, "all_gather", tp_scope], boundary_bytes) / 1e3
        if crosses:
            inter_ms += gather_ms
        else:
            intra_ms += gather_ms
    if crosses:
        inter_ms += all_reduces_ms
    else:
        intra_ms += all_reduces_ms

    return {"layout": layout, "topology": topology, "nccl_job": job, "tokens": tokens,
            "all_reduce_bytes": activations, "n_all_reduce": ALL_REDUCES_PER_PASS, "n_boundaries": len(boundaries),
            "t_all_reduce_ms": round(all_reduces_ms, 2), "t_intra_ms": round(intra_ms, 2),
            "t_inter_ms": round(inter_ms, 2), "t_comm_ms": round(intra_ms + inter_ms, 2),
            "runnable": "no: PP gated off in vLLM main" if "PP" in layout else "yes", "note": note}


def predicted_vs_measured(tables, jobs):
    """Median engine step per pass size in each sweep, against the predicted communication."""
    rows = []
    for sweep in sorted(p for p in (REPO / "results/sweeps/first-runs").iterdir() if p.is_dir()):
        name = re.match(r"(\d+)-(\w+)-(\d+x\d+)$", sweep.name)
        if not name or name.group(2) not in LAYOUTS:
            continue
        layout, topology = name.group(2), name.group(3)
        for steps_file in sorted(sweep.glob("*.steps.csv")):
            groups = defaultdict(list)
            with steps_file.open() as f:
                for s in csv.DictReader(f):
                    tokens = int(s["ctx_tokens"]) + int(s["gen_tokens"])
                    phase = "decode" if s["ctx_reqs"] == "0" else "prefill" if s["gen_reqs"] == "0" else "mixed"
                    groups[phase, tokens].append(float(s["ms"]))
            for (phase, tokens), times in sorted(groups.items()):
                if len(times) < 3:  # stragglers while a wave drains
                    continue
                for job in jobs[topology]:
                    predicted = predict(tables, jobs, layout, topology, job, tokens)["t_comm_ms"]
                    measured = statistics.median(times)
                    rows.append({"layout": layout, "topology": topology, "sweep_job": name.group(1),
                                 "point": steps_file.name.removesuffix(".steps.csv"), "nccl_job": job,
                                 "phase": phase, "pass_tokens": tokens, "steps": len(times),
                                 "measured_step_ms": round(measured, 2), "predicted_comm_ms": predicted,
                                 "comm_share": round(predicted / measured, 3),
                                 "residual_ms": round(measured - predicted, 2)})
    return rows


def write(rows, name):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def print_table(rows, jobs):
    """t_comm in ms, one topology and nccl-tests job per block."""
    for topology, topology_jobs in sorted(jobs.items()):
        for job in topology_jobs:
            print(f"\n{topology}, nccl job {job}: predicted t_comm per pass (ms)")
            sizes = PASS_SIZES["decode"] + PASS_SIZES["prefill"]
            print("  layout   " + "".join(f"{s:>9}" for s in sizes))
            for layout in LAYOUTS:
                t = {r["tokens"]: r["t_comm_ms"] for r in rows
                     if r["layout"] == layout and r["topology"] == topology and r["nccl_job"] == job}
                print(f"  {layout:<8} " + "".join(f"{t[s]:>9.1f}" for s in sizes))


def main():
    tables, jobs = load_tables()
    rows = [predict(tables, jobs, layout, topology, job, tokens)
            for layout in LAYOUTS for topology, topology_jobs in sorted(jobs.items()) for job in topology_jobs
            for sizes in PASS_SIZES.values() for tokens in sizes]
    write(rows, "comm_per_pass.csv")
    comparison = predicted_vs_measured(tables, jobs)
    write(comparison, "predicted_vs_measured.csv")
    print_table(rows, jobs)
    print("\nMeasured engine steps vs predicted communication (latest nccl job of the topology)")
    print("  layout   topo  point            phase    tokens  steps  measured  t_comm  share  residual")
    for r in comparison:
        if r["nccl_job"] == jobs[r["topology"]][-1]:
            print(f"  {r['layout']:<8} {r['topology']:<5} {r['point']:<16} {r['phase']:<8} {r['pass_tokens']:>6} {r['steps']:>6}"
                  f" {r['measured_step_ms']:>9.2f} {r['predicted_comm_ms']:>7.2f} {r['comm_share']:>6.0%} {r['residual_ms']:>9.2f}")


if __name__ == "__main__":
    main()
