"""Per-step breakdown of PyTorch-profiler traces from TORCH_PROFILE=1 serve runs (T2).

    python analysis/trace_breakdown.py results/sweeps/<job>-<layout>-<NxG>-torchprof

A run of the mixtrace sweep (co-location, no summary.csv points) is read from colocate.csv
instead: per probe, its mixed steps (the prompt plus the decode batch) and the decode-only
steps between them are summarised apart (phase "mixed" and "decode").

Each worker writes one trace per measured run (sweep point). A step is one vLLM
`execute_context_<reqs>(<tokens>)_generation_<reqs>(<tokens>)` annotation on the
CPU; each GPU kernel belongs to the step whose CPU window contains its launch call
(matched by correlation id), so asynchronous execution cannot move it between steps.

Per step and rank (milliseconds):
    window     the step's CPU annotation, start to end
    gpu_span   first kernel start to last kernel end
    busy       union of all kernel intervals
    nccl       union of NCCL kernels (all-reduce: transfer plus waiting for peers)
    compute    union of the other kernels, then split by family (exclusive time:
               compute first, so a moment counts once even if two kernels overlap)
    overlap    nccl + compute - busy (Section "Accounting for overlap")
    idle       gpu_span - busy: no kernel running (launch gaps, exposed CPU)
GEMM time is split by the block its kernel runs in, counted in all-reduces (91 per step:
the embedding's, then 2 per layer, after attention and after the MLP; the output layer
follows the last): c_gemm_dense_mlp (MLP blocks of the dense layers), c_gemm_mla (attention
blocks of the MLA layers: projections and indexer, which run in the same block),
c_gemm_output (after the last all-reduce), c_gemm_kda (attention blocks of the KDA layers),
c_gemm_shared (MLP blocks of the MoE layers: shared expert and router), c_gemm_unplaced
(before the first all-reduce, or in a step without 91; should be ~0). Also the two groups of
the roofline figure: c_gemm_dense_mla_out (dense MLP + MLA + output, the GEMMs that pass the
ridge in long prefill) and c_gemm_kda_shared (KDA + shared). c_gemm is the sum of all. Layer types come from the checkpoint's config and
weight index (layer_kinds).
Across ranks, per step: nccl_transfer sums, over the step's all-reduces, the shortest
duration any rank saw for each (the transfer itself); nccl - nccl_transfer on a rank
is time spent waiting for the others. compute_max and c_moe_max: the busiest rank.

Writes <run>/trace_steps.csv (one row per step and rank), <run>/trace_summary.csv
(per sweep point: medians over steps of the per-step means and minima across ranks), and
<run>/trace_nccl.csv (one row per all-reduce: its duration on each rank and the minimum,
the transfer; analysis/repeat_stats.py takes T7's per-all-reduce numbers from it).
"""

import csv
import gzip
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

STEP = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
FAMILIES = [  # first match wins; patterns on the lower-case kernel name
    ("nccl", ("nccl",)),
    # Before the moe and gemm patterns, which their names also match: the sparse indexer's
    # top-k and logits kernels, and KDA's chunked delta-rule kernels (names checked on a
    # TP8 4x2 trace).
    ("attention", ("topkperrow", "persistent_topk", "mqa_logits", "recompute_w_u", "merge_16x16_to_64x64")),
    # TP8 runs experts as Triton fused_moe; TEP8 as DeepGEMM grouped GEMMs. The router's
    # top-k (single_group_topk) stays here.
    ("moe", ("fused_moe", "moe_", "topk", "moe::", "expert", "grouped")),
    # Before the norm pattern: mhc_pre_big_fuse_with_norm and DeepGEMM's hc_prenorm GEMM are
    # hyper-connection kernels.
    ("hyper_connection", ("mhc", "sinkhorn", "hc_prenorm")),
    # DeepGEMM's FP8 GEMM for small batches, whose full name also matches "norm" (kNormal).
    ("gemm", ("fp8_gemm_kernel_swapab",)),
    # Activation quantization, although some of these kernels' names say gemm.
    ("quant_norm_act", ("quant", "scale_1x128", "norm", "act_and_mul", "silu")),
    ("attention", ("mla", "attention", "flash", "gated_delta", "recurrent", "chunk_", "conv1d", "indexer",
                   "kda", "sparse", "paged", "rotary", "rope")),
    ("gemm", ("gemm", "nvjet", "cutlass", "cublas", "xmma", "sm90_", "dotprod", "splitkreduce")),
]


# Which family an instant counts towards when kernels of several families overlap: the
# original order of FAMILIES, before the name rules above were added.
GEMM_GROUPS = ("gemm_dense_mlp", "gemm_mla", "gemm_output", "gemm_kda", "gemm_shared", "gemm_unplaced")
PRIORITY = ["nccl", "moe", "hyper_connection", "quant_norm_act", "attention", *GEMM_GROUPS, "other"]
COARSE = {"gemm_dense_mla_out": ("gemm_dense_mlp", "gemm_mla", "gemm_output"),
          "gemm_kda_shared": ("gemm_kda", "gemm_shared")}


def layer_kinds():
    """(layers, MLA layers, dense-MLP layers) from the checkpoint's config and weight index (its
    weight names, classified as analysis/roofline.py classifies them); the weights themselves are
    not needed: hf download $MODEL config.json model.safetensors.index.json --revision $MODEL_REVISION"""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import roofline as rl
    snap = rl.snapshot()
    config = json.loads((snap / "config.json").read_text())
    config = config.get("text_config", config)
    names = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    mla, dense = set(), set()
    for name in names:
        m = re.search(r"layers\.(\d+)\.", name)
        if m:
            fam = rl.family(name, int(m.group(1)), config)
            if fam in ("mla", "mla_indexer"):
                mla.add(int(m.group(1)))
            elif fam == "dense_mlp":
                dense.add(int(m.group(1)))
    return config["num_hidden_layers"], mla, dense


def place_gemms(kernels, layers):
    """Relabel GEMM kernels by the block they run in: the i-th all-reduce of a step closes
    block i (block 0 the embedding, then each layer's attention and MLP), the output layer
    runs after the last. Kernels in GPU start order."""
    n_layers, mla, dense = layers
    n_ar = sum(1 for _, _, f in kernels if f == "nccl")
    out, seen = [], 0
    for a, b, f in sorted(kernels):
        if f == "nccl":
            seen += 1
        elif f == "gemm":
            if n_ar != 2 * n_layers + 1 or seen == 0:
                f = "gemm_unplaced"
            elif seen == 2 * n_layers + 1:
                f = "gemm_output"
            else:
                layer, mlp = divmod(seen - 1, 2)
                if mlp:
                    f = "gemm_dense_mlp" if layer in dense else "gemm_shared"
                else:
                    f = "gemm_mla" if layer in mla else "gemm_kda"
        out.append((a, b, f))
    return out


def family(name):
    low = name.lower()
    for fam, keys in FAMILIES:
        if any(k in low for k in keys):
            return fam
    return "other"


def union(intervals):
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s if cur_e is not None else 0.0)


def exclusive_by_family(kernels):
    """Split the union of non-NCCL kernel time between families; each moment once."""
    points = sorted({t for k in kernels for t in (k[0], k[1])})
    out = defaultdict(float)
    for a, b in zip(points, points[1:]):
        active = [k[2] for k in kernels if k[0] <= a and k[1] >= b]
        if active:
            out[min(active, key=PRIORITY.index)] += b - a
    return out


def steps_of(trace_file, layers):
    events = json.load(gzip.open(trace_file))["traceEvents"]
    steps = []
    for e in events:
        if e.get("cat") == "user_annotation" and (m := STEP.match(e["name"])):
            ctx_reqs, ctx_tok, gen_reqs, gen_tok = map(int, m.groups())
            steps.append({"ts": e["ts"], "end": e["ts"] + e["dur"], "ctx_reqs": ctx_reqs,
                          "ctx_tokens": ctx_tok, "gen_reqs": gen_reqs, "kernels": []})
    steps.sort(key=lambda s: s["ts"])
    launch_ts = {e["args"]["correlation"]: e["ts"] for e in events
                 if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    starts = [s["ts"] for s in steps]
    for e in events:
        if e.get("cat") != "kernel":
            continue
        t = launch_ts.get(e["args"].get("correlation"))
        if t is None:
            continue
        # The step whose CPU window contains the launch.
        lo, hi = 0, len(steps) - 1
        idx = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if starts[mid] <= t:
                idx, lo = mid, mid + 1
            else:
                hi = mid - 1
        if idx is not None and t <= steps[idx]["end"]:
            steps[idx]["kernels"].append((e["ts"], e["ts"] + e["dur"], family(e["name"])))
            if family(e["name"]) == "nccl":
                steps[idx].setdefault("nccl_names", {})[(e["ts"], e["ts"] + e["dur"])] = e["name"].split("(")[0]
    rows = []
    for i, s in enumerate(steps):
        k = place_gemms(s["kernels"], layers)
        if not k:
            continue
        nccl = [(a, b) for a, b, f in k if f == "nccl"]
        comp = [x for x in k if x[2] != "nccl"]
        busy = union([(a, b) for a, b, _ in k])
        n_u, c_u = union(nccl), union([(a, b) for a, b, _ in comp])
        span = max(b for _, b, _ in k) - min(a for a, _, _ in k)
        row = {"step": i, "ctx_reqs": s["ctx_reqs"], "ctx_tokens": s["ctx_tokens"], "gen_reqs": s["gen_reqs"],
               "kernels": len(k), "nccl_kernels": len(nccl),
               "window": float(s["end"] - s["ts"]), "gpu_span": span, "busy": busy, "nccl": n_u, "compute": c_u,
               "overlap": n_u + c_u - busy, "idle": span - busy,
               "_nccl_durs": [b - a for a, b in sorted(nccl)],
               "_nccl_names": [s.get("nccl_names", {}).get(iv, "") for iv in sorted(nccl)]}
        for fam, t in exclusive_by_family(comp).items():
            row[f"c_{fam}"] = t
        row["c_gemm"] = sum(row.get(f"c_{g}", 0.0) for g in GEMM_GROUPS)
        for coarse, fine in COARSE.items():
            row[f"c_{coarse}"] = sum(row.get(f"c_{g}", 0.0) for g in fine)
        rows.append({key: round(v / 1e3, 4) if isinstance(v, float) else v for key, v in row.items()})
        rows[-1]["_nccl_durs"] = [d / 1e3 for d in row["_nccl_durs"]]
        rows[-1]["_nccl_names"] = row["_nccl_names"]
    return rows


def main():
    run = Path(sys.argv[1])
    traces = defaultdict(list)                        # rank -> files in time order
    for f in sorted((run / "torch").glob("*.pt.trace.json.gz")):
        rank = int(re.search(r"_rank(\d+)\.", f.name).group(1))
        traces[rank].append(f)
    with (run / "summary.csv").open() as f:
        points = sorted(csv.DictReader(f), key=lambda r: float(r["start_epoch"]))
    names = [f"b{p['batch']}_i{p['input_len']}_o{p['output_len']}" for p in points]
    # (point, phase, which steps): a point's own shape, or for co-location runs its mixed
    # steps and the decode-only steps between them.
    groups = []
    for p, name in zip(points, names):
        batch, inp, out = int(p["batch"]), int(p["input_len"]), int(p["output_len"])
        if out > 1:
            groups.append((name, "decode", lambda r, b=batch: r["ctx_reqs"] == 0 and r["gen_reqs"] == b))
        else:
            groups.append((name, "prefill", lambda r, i=inp: r["ctx_tokens"] == i and r["gen_reqs"] == 0))
    if not points and (run / "colocate.csv").exists():
        with (run / "colocate.csv").open() as f:
            probes = sorted(csv.DictReader(f), key=lambda r: float(r["start_epoch"]))
        names = [f"co_b{p['base_batch']}_p{p['probe_len']}" for p in probes]
        for p, name in zip(probes, names):
            b, n = int(p["base_batch"]), int(p["probe_len"])
            groups.append((name, "mixed", lambda r, b=b, n=n: r["ctx_reqs"] == 1 and r["ctx_tokens"] == n
                           and r["gen_reqs"] == b))
            groups.append((name, "decode", lambda r, b=b: r["ctx_reqs"] == 0 and r["gen_reqs"] == b))

    layers = layer_kinds()
    print(f"{layers[0]} layers; MLA: {sorted(layers[1])}; dense MLP: {sorted(layers[2])}", file=sys.stderr)
    all_rows = []
    for rank, files in sorted(traces.items()):
        files.sort(key=lambda f: int(f.name.split(".")[1]))
        if len(files) != len(names):
            raise SystemExit(f"rank {rank}: {len(files)} traces for {len(names)} sweep points")
        for point, f in zip(names, files):
            for row in steps_of(f, layers):
                all_rows.append({"point": point, "rank": rank, **row})
            print(f"rank {rank} {point}: done", file=sys.stderr)

    # Cross-rank, per step. Every collective is one NCCL kernel on each rank, and the
    # ranks run them in the same order, so the i-th kernel of a step is the same
    # all-reduce everywhere. The fastest rank's duration of each all-reduce is its
    # transfer time (that rank arrived last, so it waited least); summed over the
    # step: nccl_transfer. A rank's nccl - nccl_transfer is time it waited for peers.
    # Which rank is slowest changes between layers under TEP8, so a per-step minimum
    # of the totals would count waiting as transfer.
    # compute_max and c_moe_max: the busiest rank's compute, which the others wait for.
    by_step = defaultdict(list)
    for r in all_rows:
        by_step[(r["point"], r["step"])].append(r)
    collectives = []
    for (point, step), rows in by_step.items():
        rows.sort(key=lambda r: r["rank"])
        durs = [r.pop("_nccl_durs") for r in rows]
        kernel_names = [r.pop("_nccl_names") for r in rows][0]
        if len({len(d) for d in durs}) == 1:
            transfer = sum(min(col) for col in zip(*durs))
            for i, col in enumerate(zip(*durs)):
                collectives.append({"point": point, "step": step, "ctx_tokens": rows[0]["ctx_tokens"],
                                    "gen_reqs": rows[0]["gen_reqs"], "index": i,
                                    "kernel": kernel_names[i] if i < len(kernel_names) else "", "transfer_ms": round(min(col), 4),
                                    "max_ms": round(max(col), 4),
                                    **{f"rank{r['rank']}_ms": round(d, 4) for r, d in zip(rows, col)}})
        else:  # mismatched collectives: fall back to the least total
            transfer = min(r["nccl"] for r in rows)
        compute_max = max(r["compute"] for r in rows)
        moe_max = max(r.get("c_moe", 0) for r in rows)
        for r in rows:
            r["nccl_transfer"] = round(transfer, 4)
            r["nccl_wait"] = round(r["nccl"] - transfer, 4)
            r["compute_max"] = compute_max
            r["c_moe_max"] = moe_max

    fields = sorted({k for r in all_rows for k in r}, key=lambda k: (not k[0].isalpha() or k.startswith("c_"), k))
    head = ["point", "rank", "step", "ctx_reqs", "ctx_tokens", "gen_reqs", "kernels", "nccl_kernels",
            "window", "gpu_span", "busy", "compute", "compute_max", "nccl", "nccl_transfer", "nccl_wait", "overlap", "idle"]
    fields = head + sorted(k for k in fields if k not in head)
    with (run / "trace_steps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=0)
        w.writeheader()
        w.writerows(all_rows)
    if collectives:
        with (run / "trace_nccl.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for c in collectives for k in c)), restval="")
            w.writeheader()
            w.writerows(collectives)

    # Summary: steps of the point's own shape (full decode batch, or a whole prompt),
    # mean over ranks per step, then median over steps.
    summary = []
    for name, phase, wanted in groups:
        steps = defaultdict(list)
        for r in all_rows:
            if r["point"] == name and wanted(r):
                steps[r["step"]].append(r)
        steps = {k: v for k, v in steps.items() if len(v) == len(traces)}
        if not steps:
            continue
        row = {"point": name, "phase": phase, "steps": len(steps)}
        for key in [k for k in fields if k not in ("point", "rank", "step", "ctx_reqs", "ctx_tokens", "gen_reqs")]:
            row[key] = round(statistics.median(statistics.mean(r.get(key, 0) for r in rs) for rs in steps.values()), 3)
        summary.append(row)
    with (run / "trace_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    cols = ["point", "phase", "steps", "window", "gpu_span", "busy", "compute", "compute_max", "nccl", "nccl_transfer", "nccl_wait",
            "overlap", "idle"]
    print("  ".join(f"{c:>12}" for c in cols))
    for r in summary:
        print("  ".join(f"{r[c]!s:>12}" for c in cols))
    fam_cols = [c for c in summary[0] if c.startswith("c_")]
    print("\ncompute by family (ms, exclusive):")
    print("  ".join(f"{c:>14}" for c in ["point"] + fam_cols))
    for r in summary:
        print("  ".join(f"{r[c]!s:>14}" for c in ["point"] + fam_cols))


if __name__ == "__main__":
    main()
