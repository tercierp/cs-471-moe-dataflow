"""Figures for the final report and poster, regenerated from the result CSVs.

    python analysis/figures.py            # writes submisisons/figures/*.pdf and *.csv
    python analysis/figures.py --colorblind   # same figures in the Okabe-Ito palette, images to
                                              # submisisons/figures-colorblind (data stays in figures/)

Every figure also writes the numbers it plots as <name>.csv next to the PDF, so the
text can quote them and a reviewer can check them.

    breakdown   Eq. 1 per step from the T2 kernel traces (sweep t2, analysis/trace_breakdown.py):
                compute by kernel family, NCCL transfer, NCCL waiting, idle GPU.
    roofline    measured kernel families on the H100 roofline (P from
                benchmarks/gemm_peak.py, B from benchmarks/hbm_peak.py), with their
                FLOPs and bytes from analysis/roofline.py.
    t4          the T4 grid (output 128): TPOT, TTFT and output throughput per batch and
                input length, TP8 vs TEP8 per topology (results/sweeps/first-runs/aggregate.csv,
                from analysis/aggregate_runs.py).
    t4_winner   TEP8 / TP8 output throughput per grid point and topology.
    t3          standalone prefill step time over 16-1024 tokens (CUDA graphs end at 256),
                and the decode step with and without a co-located prefill (colocate.csv).
                Skipped until a T3 run exists.
"""

import csv
import glob
import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from feasibility import KDA_LAYERS  # noqa: E402  (config.json: linear_attn_config.kda_layers)
from run_filter import first_runs, measured  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "submisisons/figures"
SWEEPS = REPO / "results/sweeps/first-runs"

# One colour per quantity, the same in every figure.
COLORS = {
    "moe": "#4C72B0", "gemm": "#55A868", "attention": "#8172B2", "hyper_connection": "#CCB974",
    "gemm_dense_mla_out": "#55A868", "gemm_kda_shared": "#937860",
    "gemm_dense_mlp": "#55A868", "gemm_mla": "#8172B2", "gemm_output": "#C44E52", "gemm_kda": "#937860",
    "gemm_shared": "#DA8BC3",
    "quant_norm_act": "#64B5CD", "other": "#AAAAAA",
    "nccl_transfer": "#C44E52", "nccl_wait": "#F2A6A8", "idle": "#FFFFFF",
    "TP8": "#4C72B0", "TEP8": "#DD8452", "2x4": "#4C72B0", "4x2": "#DD8452",
}
# --colorblind: the Okabe-Ito palette of the poster (poster_figures_colorblind.py), same roles.
COLORBLIND = "--colorblind" in sys.argv
if COLORBLIND:
    COLORS.update({
        "moe": "#0072B2", "gemm": "#009E73", "attention": "#56B4E9", "hyper_connection": "#F0E442",
        "gemm_dense_mla_out": "#009E73", "gemm_kda_shared": "#666666",
        "gemm_dense_mlp": "#009E73", "gemm_mla": "#56B4E9", "gemm_output": "#D55E00", "gemm_kda": "#666666",
        "gemm_shared": "#CC79A7",
        "quant_norm_act": "#999999", "other": "#D9D9D9",
        "nccl_transfer": "#D55E00", "nccl_wait": "#E69F00",
        "TP8": "#0072B2", "TEP8": "#E69F00", "2x4": "#0072B2", "4x2": "#E69F00",
    })
IMG = REPO / ("submisisons/figures-colorblind" if COLORBLIND else "submisisons/figures")
LABELS = {
    "moe": "Routed experts", "gemm": "Other GEMMs", "attention": "Attention (KDA, MLA)",
    "gemm_dense_mla_out": "Dense MLP, MLA, output GEMMs", "gemm_kda_shared": "KDA, shared-expert GEMMs",
    "gemm_dense_mlp": "Dense MLP GEMMs", "gemm_mla": "MLA GEMMs (with indexer)", "gemm_output": "Output layer",
    "gemm_kda": "KDA GEMMs", "gemm_shared": "Shared expert, router",
    "hyper_connection": "Hyper-connections", "quant_norm_act": "Quant., norms, act.", "other": "Other kernels",
    "nccl_transfer": "All-reduce transfer", "nccl_wait": "All-reduce waiting", "idle": "GPU idle",
}
# The T2 trace points (benchmarks/sweep.py, set t2), in plotting order.
POINTS = {"b1_i512_o128": "Decode\nbatch 1", "b8_i512_o128": "Decode\nbatch 8",
          "b32_i512_o128": "Decode\nbatch 32", "b128_i512_o128": "Decode\nbatch 128",
          "b1_i512_o1": "Prefill\n512 tok.", "b1_i8192_o1": "Prefill\n8192 tok."}


def shape(point):
    """(batch, input, output) of a point name such as b8_i512_o128."""
    return tuple(int(part[1:]) for part in point.split("_"))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.dpi": 150})


def save(fig, name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(IMG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name}")


def trace_runs():
    """{(layout, topology): trace_summary rows by point}. T2 traces only (sweep t2, full
    warm-up, off excluded nodes; T7's are sweep trace); per point, the first run by job ID
    that has it, so a top-up run fills only the points the first one lacks."""
    folders = defaultdict(list)
    for summary in SWEEPS.glob("*-torchprof/trace_summary.csv"):
        if measured(summary.parent, "t2"):
            folders[tuple(summary.parent.name.split("-")[1:3])].append(summary.parent)
    runs = defaultdict(dict)
    for config, found in folders.items():
        for run in first_runs(found, n=len(found)):
            with (run / "trace_summary.csv").open() as f:
                for r in csv.DictReader(f):
                    runs[config].setdefault(r["point"], {k: (float(v) if k not in ("point", "phase") else v)
                                                         for k, v in r.items()})
    return dict(runs)


def breakdown():
    runs = trace_runs()
    stack = ["moe", "gemm", "attention", "hyper_connection", "quant_norm_act", "other",
             "nccl_transfer", "nccl_wait", "idle"]
    configs = sorted(runs, key=lambda c: (c[1], c[0] != "TP8"))
    rows = []
    decode = [p for p in POINTS if shape(p)[2] > 1]
    prefill = [p for p in POINTS if shape(p)[2] == 1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [len(decode), len(prefill)]})
    for ax, points in zip(axes, (decode, prefill)):
        x, ticks = 0, []
        for point in points:
            for cfg in configs:
                r = runs[cfg].get(point)
                if not r:
                    continue
                vals = {k: r.get(f"c_{k}", 0.0) for k in stack[:6]}
                vals.update(nccl_transfer=r["nccl_transfer"], nccl_wait=r["nccl_wait"], idle=r["idle"])
                bottom = 0.0
                for k in stack:
                    ax.bar(x, vals[k], bottom=bottom, color=COLORS[k], edgecolor="#555555", linewidth=0.4,
                           width=0.8, label=LABELS[k] if (point, cfg) == (points[0], configs[0]) else None)
                    bottom += vals[k]
                ax.text(x, bottom, f"{bottom:.1f}" if bottom < 100 else f"{bottom:.0f}", ha="center",
                        va="bottom", fontsize=5.5)
                ticks.append((x, f"{cfg[0]}\n{cfg[1].replace('x', '×')}"))
                rows.append({"layout": cfg[0], "topology": cfg[1], "point": point, "gpu_span_ms": r["gpu_span"],
                             **{f"{k}_ms": round(v, 3) for k, v in vals.items()}})
                x += 1
            x += 0.6
        ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=5.5)
        ax.set_ylabel("Time per step on the GPU (ms)")
        # Phase labels under the configuration ticks.
        per = len([c for c in configs if point in runs[c]])
        for i, point in enumerate(points):
            ax.annotate(POINTS[point], xy=((i * (per + 0.6) + (per - 1) / 2), 0),
                        xycoords=("data", "axes fraction"), xytext=(0, -24), textcoords="offset points",
                        ha="center", va="top", fontsize=7, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, "breakdown", rows)


def load_roofline_module():
    spec = importlib.util.spec_from_file_location("roofline", REPO / "analysis/roofline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def peaks():
    gemm = [json.loads(line) for f in glob.glob(str(REPO / "results/gemm/*.jsonl")) if ".hbm." not in f
            for line in open(f)]
    hbm = [json.loads(line) for f in glob.glob(str(REPO / "results/gemm/*.hbm.jsonl")) for line in open(f)]
    p = max(g["tflops"] for g in gemm if g.get("kind") == "square" and g["dtype"] == "fp8") * 1e12
    b = max(h["gb_per_s"] for h in hbm if h["test"] == "sum") * 1e9
    return p, b


def roofline():
    rl = load_roofline_module()
    p, b = peaks()
    # FLOPs and bytes per GPU and family from results/roofline/families.csv, which
    # analysis/roofline.py computed from the checkpoint's weight shapes (rl.per_gpu, decode with
    # one request per token, prefill with one request), so this figure needs no checkpoint.
    families = defaultdict(dict)
    for r in csv.DictReader((REPO / "results/roofline/families.csv").open()):
        if r["layout"] == "TP8" and r["family"] != "total":
            families[(r["phase"], int(r["tokens"]))][r["family"]] = (float(r["gflop"]) * 1e9, float(r["mbytes"]) * 1e6)
    runs = trace_runs()
    # Trace families -> roofline families. KDA's recurrent state belongs to the
    # attention kernels, not to its projections, so it is left out of the KDA group. The other
    # GEMMs split by the block they run in (trace_breakdown.py): the groups that pass the ridge
    # in long prefill, and the rest.
    # In long prefill: past the ridge, and not. With trace_breakdown.py's per-block columns
    # (c_gemm_dense_mlp, ...) in the TP8 2x4 traces, each block gets its own point instead.
    gemm_groups = {"gemm_dense_mla_out": ("dense_mlp", "mla", "mla_indexer", "lm_head"),
                   "gemm_kda_shared": ("kda", "shared_expert", "router")}
    tp8 = runs.get(("TP8", "2x4"), {})
    if tp8 and all("c_gemm_dense_mlp" in r for r in tp8.values()):
        gemm_groups = {"gemm_dense_mlp": ("dense_mlp",), "gemm_mla": ("mla", "mla_indexer"),
                       "gemm_output": ("lm_head",), "gemm_kda": ("kda",), "gemm_shared": ("shared_expert", "router")}
    # (phase, tokens in the pass, requests): a decode step of batch b passes b tokens.
    shapes = {p: ("decode", b, b) if o > 1 else ("prefill", i, 1) for p in POINTS for b, i, o in [shape(p)]}
    rows = []
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ridge = p / b
    ax.plot([0.5, ridge, 3000], [0.5 * b / 1e12, p / 1e12, p / 1e12], color="black", linewidth=1)
    ax.text(ridge * 0.85, p / 1e12 * 1.3, f"ridge {ridge:.0f} FLOP/B", fontsize=7, ha="right")
    # The data sit just under the memory roof: label it from the empty space above, with an arrow.
    ax.annotate(f"HBM {b / 1e12:.2f} TB/s", xy=(25, 25 * b / 1e12), xytext=(0.7, 400), fontsize=7,
                arrowprops=dict(arrowstyle="->", linewidth=0.6, color="black"))
    ax.text(ridge * 1.15, p / 1e12 * 1.3, f"FP8 {p / 1e15:.2f} PFLOP/s", fontsize=7, ha="left")
    markers = dict(zip(POINTS, "osvP^D"))
    # The 8192-token points carry their intensity, the numbers the report quotes; offsets in points.
    label_at = {"gemm_dense_mlp": (6, -9), "gemm_mla": (6, -3), "gemm_kda": (-26, 14), "gemm_shared": (-8, 2),
                "moe": (2, -11)}
    for (layout, topology), points in sorted(runs.items()):
        if topology != "2x4":
            continue
        for point, (phase, t, requests) in shapes.items():
            r = points.get(point)
            if not r:
                continue
            # Average GPU: under TEP8 it reads 1/8 of the active experts' weights, as
            # under TP8; the busiest GPU reads more, which shows as the others' NCCL
            # waiting. Trace times are averages over GPUs, so compare like with like.
            fams = families[(phase, t)]
            kda_state = 2 * requests * KDA_LAYERS * rl.KDA_STATE_BYTES / rl.GPUS
            groups = {"moe": (fams["routed_experts"][0], fams["routed_experts"][1], r.get("c_moe", 0))}
            for g, members in gemm_groups.items():
                groups[g] = (sum(fams[f][0] for f in members if f in fams),
                             sum(fams[f][1] for f in members if f in fams) - (kda_state if "kda" in members else 0),
                             r.get(f"c_{g}", 0))
            for fam, (flops, nbytes, ms) in groups.items():
                if ms <= 0:
                    continue
                perf, intensity = flops / (ms / 1e3), flops / nbytes
                rows.append({"layout": layout, "point": point, "family": fam, "gflop": round(flops / 1e9, 2),
                             "mbytes": round(nbytes / 1e6, 1), "measured_ms": ms,
                             "intensity": round(intensity, 1), "tflops": round(perf / 1e12, 2),
                             "pct_of_roof": round(100 * perf / min(p, intensity * b), 1),
                             "hbm_gbs": round(nbytes / (ms / 1e3) / 1e9, 0)})
                if layout == "TEP8" and fam != "moe":
                    continue  # the same GEMM kernels as TP8: only the experts differ by layout
                if layout == "TP8" and t == 8192 and fam in label_at:
                    dx, dy = label_at[fam]
                    ax.annotate(f"{intensity:.0f}", (intensity, perf / 1e12), xytext=(dx, dy),
                                textcoords="offset points", fontsize=6, ha="left" if dx > 0 else "right",
                                va="center", arrowprops=dict(arrowstyle="-", linewidth=0.5) if abs(dx) > 20 else None)
                ax.scatter(intensity, perf / 1e12, marker=markers[point], s=34 if layout == "TEP8" else 28,
                           color=COLORS[fam], edgecolor="black" if layout == "TEP8" else "none",
                           linewidth=1.6, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("Achieved TFLOP/s per GPU")
    from matplotlib.lines import Line2D
    # Groups with a measured time only: the output layer runs after the profiled step (no 92nd
    # collective, its logits gather, in any step), so it has no point.
    plotted = {r["family"] for r in rows}
    legend = [Line2D([], [], marker="o", linestyle="", color=COLORS[g], label=LABELS[g] if g != "moe" else "Routed experts")
              for g in ["moe", *gemm_groups] if g in plotted]
    legend.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="black",
                         markeredgewidth=1.6, label="Black edge: TEP8's routed experts"))
    # Shapes in outline only, so that no shape reads as a group colour.
    legend += [Line2D([], [], marker=m, linestyle="", markerfacecolor="none", markeredgecolor="black",
                      label=POINTS[k].replace("\n", " ")) for k, m in markers.items()]
    ax.set_ylim(top=p / 1e12 * 3)
    ax.legend(handles=legend, fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "roofline", rows)


def aggregate():
    """{(layout, topology, batch, input, output, metric): row} from aggregate.csv."""
    with (SWEEPS / "aggregate.csv").open() as f:
        return {(r["layout"], r["topology"], int(r["batch"]), int(r["input_len"]), int(r["output_len"]),
                 r["metric"]): r for r in csv.DictReader(f)}


T4_BATCHES, T4_INPUTS = [1, 8, 32, 128], [512, 4096, 32768]
INPUT_STYLE = {512: "o", 4096: "s", 32768: "D"}


def t4():
    agg = aggregate()
    topologies = sorted({k[1] for k in agg if k[5] == "tpot_ms" and k[3] != 512}) or ["2x4"]
    metrics = [("tpot_ms", "TPOT (ms)"), ("ttft_ms", "TTFT (ms)"), ("output_tokens_per_s", "Output tokens/s")]
    fig, axes = plt.subplots(len(topologies), 3, figsize=(7.2, 2.4 * len(topologies)), squeeze=False)
    rows = []
    for ti, topology in enumerate(topologies):
        for mi, (metric, ylabel) in enumerate(metrics):
            ax = axes[ti][mi]
            for layout in ("TP8", "TEP8"):
                for inp in T4_INPUTS:
                    pts = [(b, agg[(layout, topology, b, inp, 128, metric)]) for b in T4_BATCHES
                           if (layout, topology, b, inp, 128, metric) in agg]
                    if not pts:
                        continue
                    xs = [b for b, _ in pts]
                    ys = [float(r["centre"]) for _, r in pts]
                    lo = [float(r["centre"]) - float(r["min"]) for _, r in pts]
                    hi = [float(r["max"]) - float(r["centre"]) for _, r in pts]
                    ax.errorbar(xs, ys, yerr=[lo, hi], marker=INPUT_STYLE[inp], markersize=3.5, linewidth=1,
                                capsize=2, color=COLORS[layout], linestyle="-" if layout == "TP8" else "--",
                                label=f"{layout}, {inp // 1024 or inp}{'K' if inp >= 1024 else ''} in")
                    rows += [{"topology": topology, "layout": layout, "batch": b, "input_len": inp,
                              "metric": metric, "centre": r["centre"], "min": r["min"], "max": r["max"],
                              "runs": r["runs"]} for b, r in pts]
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())  # no crowded 2x10^2 labels
            ax.set_xticks(T4_BATCHES, [str(b) for b in T4_BATCHES])
            ax.set_ylabel(ylabel)
            if ti == len(topologies) - 1:
                ax.set_xlabel("Batch (concurrent requests)")
            if mi == 0:
                ax.set_title(topology.replace("x", "×"), fontsize=9, loc="left", fontweight="bold")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "t4", rows)


def stalled(row, batch, inp, out=128):
    """Runs of an aggregate row whose measured steps include a stall (> 2 s)."""
    hits = []
    for job in row["jobs"].split():
        for steps in SWEEPS.glob(f"{job}-*/b{batch}_i{inp}_o{out}.steps.csv"):
            with steps.open() as f:
                if any(float(r["ms"]) > 2000 for r in csv.DictReader(f)):
                    hits.append(job)
    return hits


def t4_winner():
    agg = aggregate()
    metric = "output_tokens_per_s"
    topologies = sorted({k[1] for k in agg if k[5] == metric and k[3] != 512}) or ["2x4"]
    fig, axes = plt.subplots(1, len(topologies), figsize=(3.0 * len(topologies) + 0.6, 2.3), squeeze=False)
    rows = []
    for ax, topology in zip(axes[0], topologies):
        grid = [[float("nan")] * len(T4_BATCHES) for _ in T4_INPUTS]
        for i, inp in enumerate(T4_INPUTS):
            for j, b in enumerate(T4_BATCHES):
                a, e = (agg.get((lay, topology, b, inp, 128, metric)) for lay in ("TP8", "TEP8"))
                if not (a and e):
                    continue
                ratio = float(e["centre"]) / float(a["centre"])
                # A winner only when both sides ran at least 3 times and their ranges are
                # apart: with 2 runs against 2, ranges are apart by chance 1 time in 3;
                # with 3 against 3, 1 in 10 (status report, Section 3.1).
                repeated = int(a["runs"]) >= 3 and int(e["runs"]) >= 3
                overlap = float(e["min"]) <= float(a["max"]) and float(a["min"]) <= float(e["max"])
                grid[i][j] = ratio
                stalls = stalled(a, b, inp) + stalled(e, b, inp)
                mark = "*" if repeated and not overlap else ("" if repeated or min(int(a["runs"]), int(e["runs"])) > 1 else "¹")
                mark += "†" if stalls else ""
                ax.text(j, i, f"{ratio:.2f}{mark}", ha="center", va="center", fontsize=7,
                        color="white" if abs(ratio - 1) > 0.1 else "black")
                rows.append({"topology": topology, "batch": b, "input_len": inp, "tp8": a["centre"],
                             "tep8": e["centre"], "tep8_over_tp8": round(ratio, 3), "runs_tp8": a["runs"],
                             "runs_tep8": e["runs"], "winner_shown": repeated and not overlap and not stalls,
                             "stalled_runs": " ".join(stalls)})
        # The ratios span 0.9-1.1: a narrow scale keeps the cells from looking white.
        im = ax.imshow(grid, cmap="RdBu_r", vmin=0.85, vmax=1.15, aspect="auto")
        ax.set_xticks(range(len(T4_BATCHES)), [str(b) for b in T4_BATCHES])
        ax.set_yticks(range(len(T4_INPUTS)), [f"{i // 1024}K" if i >= 1024 else str(i) for i in T4_INPUTS])
        ax.set_xlabel("Batch")
        ax.set_title(topology.replace("x", "×"), fontsize=9)
    axes[0][0].set_ylabel("Input tokens")
    fig.colorbar(im, ax=list(axes[0]), label="TEP8 / TP8 tokens/s", shrink=0.9)
    if rows:
        save(fig, "t4_winner", rows)


# T3 and T6 runs are found by folder name: every <job>-TP8-2x4<suffix> folder with a
# colocate.csv ran the T3 set, with vLLM's default settings (no suffix, the T3 runs) or a
# T6 setting (serve.sbatch's CG_MAX and CG_MODE suffixes). Only the final campaign's runs
# with full DeepGEMM warm-up count, the first 3 per setting by job ID (run_filter.py).
T3_CONFIG = "TP8-2x4"
T6_SETTINGS = [("default", "", "#555555"),
               ("CUDA graphs to 1024 tokens", "-cg1024", COLORS["TP8"]),
               ("graphs to 1024, full graphs requested for\nmixed steps: vLLM keeps decode-only graphs", "-cg1024-cgfull", COLORS["nccl_transfer"])]


def prefill_ms(run, tokens):
    """Median standalone prefill pass of exactly `tokens` tokens in a run's step log, or None.
    summary.csv only keeps the slowest pass of a point (max_prefill_step_ms)."""
    path = run / f"b1_i{tokens}_o1.steps.csv"
    if not path.exists():
        return None
    with path.open() as f:
        steps = [float(s["ms"]) for s in csv.DictReader(f)
                 if s["gen_reqs"] == "0" and int(s["ctx_tokens"]) == tokens]
    return round(statistics.median(steps), 2) if steps else None


def t3_runs(suffix=""):
    """Run folders that ran the T3 set (standalone prefills and colocate.csv) with one setting."""
    return sorted(first_runs(p for p in SWEEPS.glob(f"*-{T3_CONFIG}{suffix}")
                             if (p / "colocate.csv").exists() and measured(p, "t3")))


def t3_data(runs):
    """One value per run and point: the median standalone prefill pass {tokens: [ms]}, and
    the median decode-only and mixed step {(base batch, prompt tokens): [(decode, mixed)]}."""
    pre, co = defaultdict(list), defaultdict(list)
    for run in runs:
        with (run / "summary.csv").open() as f:
            for r in csv.DictReader(f):
                if r["status"] == "ok" and r["batch"] == "1" and r["output_len"] == "1":
                    ms = prefill_ms(run, int(r["input_len"]))
                    if ms is not None:
                        pre[int(r["input_len"])].append(ms)
        with (run / "colocate.csv").open() as f:
            for r in csv.DictReader(f):
                if r["status"] == "ok":
                    co[(int(r["base_batch"]), int(r["probe_len"]))].append(
                        (float(r["median_decode_ms"]), float(r["median_mixed_ms"])))
    return pre, co


def spread(values):
    """Median over runs, and the distances down to the smallest and up to the largest run."""
    m = statistics.median(values)
    return m, m - min(values), max(values) - m


def t3():
    """T3 under vLLM's default settings: median over runs, min-max error bars."""
    runs = t3_runs()
    if not runs:
        print("t3: no T3 run yet, skipped")
        return
    pre, co = t3_data(runs)
    jobs = " ".join(run.name.split("-")[0] for run in runs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    xs = sorted(pre)
    stats = [spread(pre[x]) for x in xs]
    ax1.errorbar(xs, [s[0] for s in stats], yerr=[[s[1] for s in stats], [s[2] for s in stats]], marker="o",
                 markersize=3.5, capsize=2, color=COLORS["TP8"],
                 label=f"TP8 2×4, {len(runs)} run{'s' * (len(runs) > 1)}")
    rows = [{"part": "standalone", "tokens": x, "runs": len(pre[x]), "prefill_step_ms": round(s[0], 2),
             "prefill_min_ms": min(pre[x]), "prefill_max_ms": max(pre[x]), "jobs": jobs}
            for x, s in zip(xs, stats)]
    probes = sorted(co)
    for x, key in enumerate(probes):
        d = spread([v[0] for v in co[key]])
        m = spread([v[1] for v in co[key]])
        ax2.bar(x - 0.2, d[0], 0.4, yerr=[[d[1]], [d[2]]], capsize=2, color=COLORS["gemm"],
                label="decode only" if x == 0 else None)
        ax2.bar(x + 0.2, m[0], 0.4, yerr=[[m[1]], [m[2]]], capsize=2, color=COLORS["moe"],
                label="decode + prefill" if x == 0 else None)
        ax2.text(x + 0.2, m[0] + m[2], f"+{m[0] - d[0]:.1f}", ha="center", va="bottom", fontsize=6)
        rows.append({"part": "colocate", "base_batch": key[0], "tokens": key[1], "runs": len(co[key]),
                     "decode_ms": round(d[0], 2), "mixed_ms": round(m[0], 2), "added_ms": round(m[0] - d[0], 2),
                     "mixed_min_ms": min(v[1] for v in co[key]), "mixed_max_ms": max(v[1] for v in co[key]),
                     "jobs": jobs})
    ax2.set_xticks(range(len(probes)), [f"b{b}\n+{p}" for b, p in probes], fontsize=7)
    ax1.axvline(256, color="gray", linestyle=":", linewidth=1)
    ax1.text(256, ax1.get_ylim()[1], " CUDA graphs end", fontsize=7, va="top", color="gray")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([16, 64, 256, 1024], ["16", "64", "256", "1024"])
    ax1.set_xlabel("Prefill tokens (batch 1)")
    ax1.set_ylabel("Prefill step (ms)")
    ax1.legend(fontsize=7, frameon=False)
    ax2.set_ylabel("Engine step (ms)")
    ax2.set_xlabel("Decode batch + prompt tokens")
    if ax2.has_data():
        ax2.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "t3", rows)


def t6():
    """T6: standalone prefill and co-located steps of the T3 set under each vLLM setting:
    median over runs, min-max error bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.25]})
    rows, probes, decode = [], [], defaultdict(list)
    for k, (label, suffix, color) in enumerate(T6_SETTINGS):
        runs = t3_runs(suffix)
        if not runs:
            continue
        pre, co = t3_data(runs)
        name, jobs = label.replace("\n", " "), " ".join(run.name for run in runs)
        xs = sorted(pre)
        stats = [spread(pre[x]) for x in xs]
        ax1.errorbar(xs, [s[0] for s in stats], yerr=[[s[1] for s in stats], [s[2] for s in stats]], marker="o",
                     markersize=3.5, capsize=2, color=color, label=f"{name} ({len(runs)} run{'s' * (len(runs) > 1)})")
        rows += [{"setting": name, "jobs": jobs, "part": "standalone", "base_batch": 1, "tokens": x,
                  "runs": len(pre[x]), "step_ms": round(s[0], 2), "min_ms": min(pre[x]), "max_ms": max(pre[x]),
                  "decode_ms": ""} for x, s in zip(xs, stats)]
        probes = sorted(co)
        for i, key in enumerate(probes):
            m = spread([v[1] for v in co[key]])
            ax2.bar(i + (k - 1) * 0.27, m[0], 0.27, yerr=[[m[1]], [m[2]]], capsize=1.5, color=color,
                    label=label if i == 0 else None)
            if not suffix:
                decode[key[0]] += [v[0] for v in co[key]]
            rows.append({"setting": name, "jobs": jobs, "part": "colocate", "base_batch": key[0], "tokens": key[1],
                         "runs": len(co[key]), "step_ms": round(m[0], 2), "min_ms": min(v[1] for v in co[key]),
                         "max_ms": max(v[1] for v in co[key]),
                         "decode_ms": round(statistics.median(v[0] for v in co[key]), 2)})
    decode = {b: statistics.median(v) for b, v in decode.items()}
    lines = [ax2.axhline(decode[b], color="black", linestyle=ls, linewidth=0.8, label=f"decode alone, batch {b}")
             for b, ls in [(1, "--"), (8, ":")]]
    ax2.set_ylim(0, 155)
    ax2.legend(handles=lines, ncol=2, fontsize=6.5, frameon=False, loc="upper left")
    ax1.axvline(256, color="gray", linestyle=":", linewidth=1)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([16, 64, 256, 1024], ["16", "64", "256", "1024"])
    ax1.set_ylim(0, None)
    ax1.set_xlabel("Prefill tokens (batch 1)")
    ax1.set_ylabel("Prefill step (ms)")
    ax2.set_xticks(range(len(probes)), [f"b{b}\n+{p}" for b, p in probes], fontsize=7)
    ax2.set_xlabel("Decode batch + prompt tokens")
    ax2.set_ylabel("Mixed engine step (ms)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "t6", rows)


if __name__ == "__main__":
    breakdown()
    roofline()
    t4()
    t4_winner()
    t3()
    t6()
