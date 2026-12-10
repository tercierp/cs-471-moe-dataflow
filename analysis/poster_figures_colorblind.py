"""Figures made for the poster only, in a colourblind-safe palette (Okabe-Ito); otherwise the
same as analysis/poster_figures.py, whose figure code it mirrors.

    python analysis/poster_figures_colorblind.py   # writes submisisons/figures-colorblind/p_*.pdf, .png
                                                   # and the plotted data to submisisons/figures/p_*.csv

    p_setup     the two layouts and two topologies, drawn: what TP8 and TEP8 put on each
                GPU, and which GPU pairs talk over NVLink or InfiniBand.
    p_topology  one 8192-token TP8 prefill on 2x4 and on 4x2, split as in Eq. 1
                (breakdown.csv), with the all-reduce model's transfer time marked.
    p_roofline  the report's roofline, wide, to sit under the breakdown at full width.
    p_t5        extra decode step time of real prompts over random tokens, measured per
                job (T5 summary.csv pairs) against the time to read the extra experts
                they activate (router_summary.csv of the T5 routing run).
"""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from aggregate_runs import full_batch_decode_ms  # noqa: E402
from run_filter import first_runs, measured  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "submisisons/figures"  # inputs from analysis/figures.py, and the plotted data
OUT = REPO / "submisisons/figures-colorblind"
SWEEPS = REPO / "results/sweeps/first-runs"
# New Colorblind Colorpalette
BLUE, ORANGE, RED, PINK, GREEN, GREY = "#0072B2", "#E69F00", "#D55E00", "#CC79A7", "#009E73", "#000000"


def model_ms():
    """{topology: (min, max)} of the all-reduce model's transfer for the 8192-token TP8 pass,
    over the nccl-tests baselines of each topology (results/predictions, analysis/predict_comm.py)."""
    found = {}
    with (REPO / "results/predictions/comm_per_pass.csv").open() as f:
        for r in csv.DictReader(f):
            if r["layout"] == "TP8" and r["tokens"] == "8192":
                found.setdefault(r["topology"], []).append(float(r["t_comm_ms"]))
    return {topo: (min(v), max(v)) for topo, v in found.items()}


MODEL_MS = model_ms()
T5_POINTS = [(1, 512), (8, 512), (32, 4096), (128, 512)]
EXPERT_BYTES, GPUS, HBM_BPS, MOE_LAYERS = 25e6, 8, 2.28e12, 42
STALL_MS = 5000  # as aggregate_runs.py

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.dpi": 150})


def save(fig, name, rows=None):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    if rows:
        with (DATA / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {name}")


def gpu(ax, x, y, label, color, w=0.8, h=0.55):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="#333333", linewidth=0.6))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=6.5, color="white")


def setup():
    fig, (top, bot) = plt.subplots(2, 1, figsize=(4.2, 3.1), gridspec_kw={"height_ratios": [1, 1.25], "hspace": -0.1})
    for ax in (top, bot):
        ax.set_axis_off()
        ax.set_aspect("equal")

    # Layouts: one MoE layer's 288 experts on 8 GPUs.
    top.set_xlim(-0.2, 9.4)
    top.set_ylim(-0.5, 2.0)
    top.text(0, 1.75, "TP8: experts split 8 ways", fontsize=7.5, fontweight="bold", color=BLUE)
    top.text(4.9, 1.75, "TEP8: 36 whole experts/GPU", fontsize=7.5, fontweight="bold", color=ORANGE)
    for g in range(8):
        x = (g % 4) * 1.0
        y = 0.8 if g < 4 else 0.0
        top.add_patch(Rectangle((x, y), 0.85, 0.7, facecolor="white", edgecolor="#333333", linewidth=0.6))
        for k in range(6):  # a slice of each of 6 experts
            top.add_patch(Rectangle((x + 0.06 + k * 0.125, y + 0.08), 0.1, 0.54, facecolor=BLUE,
                                    alpha=0.35 + 0.1 * (k % 3), linewidth=0))
        x2 = 4.9 + (g % 4) * 1.0
        top.add_patch(Rectangle((x2, y), 0.85, 0.7, facecolor="white", edgecolor="#333333", linewidth=0.6))
        for k in range(3):  # a few whole experts
            top.add_patch(Rectangle((x2 + 0.08 + k * 0.25, y + 0.08), 0.2, 0.54, facecolor=ORANGE,
                                    alpha=0.5 + 0.15 * k, linewidth=0))
    top.text(4.45, -0.38, "both: 2 all-reduces per layer + 1, 91 per pass", ha="center", fontsize=7, color="#444444")

    # Topologies: 2 nodes x 4 GPUs and 4 nodes x 2 GPUs.
    bot.set_xlim(-0.2, 9.4)
    bot.set_ylim(-0.6, 2.05)
    bot.text(0, 1.85, "2×4: two full nodes", fontsize=7.5, fontweight="bold", color="#222222")
    bot.text(4.9, 1.85, "4×2: four half nodes", fontsize=7.5, fontweight="bold", color="#222222")
    for n in range(2):
        y = 1.05 - n * 1.15
        bot.add_patch(FancyBboxPatch((-0.1, y - 0.12), 4.1, 0.8, boxstyle="round,pad=0.02,rounding_size=0.1",
                                     facecolor="#EEF2F6", edgecolor=GREY, linewidth=0.6))
        for g in range(4):
            gpu(bot, g * 1.0, y, f"GPU {n * 4 + g}", BLUE)
    for n in range(4):
        x, y = 4.9 + (n % 2) * 2.2, 1.05 - (n // 2) * 1.15
        bot.add_patch(FancyBboxPatch((x - 0.1, y - 0.12), 1.95, 0.8, boxstyle="round,pad=0.02,rounding_size=0.1",
                                     facecolor="#EEF2F6", edgecolor=GREY, linewidth=0.6))
        for g in range(2):
            gpu(bot, x + g * 0.95, y, f"GPU {n * 2 + g}", ORANGE)
    ib = dict(color=RED, lw=1.6, solid_capstyle="round")
    bot.plot([1.95, 1.95], [0.58, 0.93], **ib)                      # 2x4: node 0 - node 1
    for x in (5.82, 8.02):
        bot.plot([x, x], [0.58, 0.93], **ib)                         # 4x2: vertical node pairs
    for y in (1.33, 0.18):
        bot.plot([6.75, 7.0], [y, y], **ib)                          # 4x2: horizontal node pairs
    bot.plot([0.2, 0.55], [-0.42, -0.42], **ib)
    bot.text(0.65, -0.42, "InfiniBand between nodes (2 × 200 Gb/s), NVLink inside a node",
             va="center", fontsize=7, color="#444444")
    save(fig, "p_setup")


def topology():
    rows = {r["topology"]: r for r in csv.DictReader((DATA / "breakdown.csv").open())
            if r["layout"] == "TP8" and r["point"] == "b1_i8192_o1"}
    compute_keys = ["moe_ms", "gemm_ms", "attention_ms", "hyper_connection_ms", "quant_norm_act_ms", "other_ms"]
    parts = [("Compute", GREEN, lambda r: sum(float(r[k]) for k in compute_keys)),
             ("All-reduce transfer", RED, lambda r: float(r["nccl_transfer_ms"])),
             ("Waiting", PINK, lambda r: float(r["nccl_wait_ms"])),
             ("Idle", "#DDDDDD", lambda r: float(r["idle_ms"]))]
    fig, ax = plt.subplots(figsize=(4.2, 1.7))
    out = []
    for y, topo in enumerate(["4x2", "2x4"]):
        r, left = rows[topo], 0.0
        for label, color, get in parts:
            v = get(r)
            ax.barh(y, v, left=left, color=color, height=0.55, edgecolor="white", linewidth=0.6,
                    label=label if y == 0 else None)
            if v > 60:
                ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white",
                        fontweight="bold")
            left += v
        ax.text(left + 8, y, f"{left:.0f} ms", va="center", fontsize=8)
        lo, hi = MODEL_MS[topo]
        c0 = parts[0][2](r)
        ax.plot([c0 + lo, c0 + hi], [y + 0.36, y + 0.36], color="black", lw=2.2, solid_capstyle="butt")
        ax.plot([c0 + lo, c0 + lo], [y + 0.3, y + 0.42], color="black", lw=1)
        ax.text(c0 + hi + 10, y + 0.36, "model " + (f"{lo:.0f}" if round(lo) == round(hi) else f"{lo:.0f}-{hi:.0f}"),
                va="center", fontsize=7)
        out.append({"topology": topo, **{label: round(get(r), 1) for label, _, get in parts},
                    "model_lo_ms": lo, "model_hi_ms": hi})
    ax.set_yticks([0, 1], ["4×2", "2×4"])
    ax.set_xlabel("ms per 8192-token prefill, TP8 (mean GPU)")
    ax.set_xlim(0, 880)
    ax.legend(ncol=4, fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.2, columnspacing=1)
    save(fig, "p_topology", out)


def t5_jobs():
    """T5 timing jobs per layout (random then real text per point, same server): 2x4 runs
    without a suffix, of the t5 set, from the final campaign with full DeepGEMM warm-up, the
    first 3 by job ID (run_filter.py)."""
    return {layout: [run.name for run in first_runs(
                run for run in SWEEPS.glob(f"*-{layout}-2x4")
                if (run / "summary.csv").exists() and measured(run, "t5"))]
            for layout in ["TP8", "TEP8"]}


def stalled(job, row):
    """Whether one point of a run had an engine step over STALL_MS: left out, as in
    aggregate_runs.py (report, Limitations)."""
    tag = "_speed" if row["text"] == "speed" else ""
    with (SWEEPS / job / f"b{row['batch']}_i{row['input_len']}_o{row['output_len']}{tag}.steps.csv").open() as f:
        return any(float(s["ms"]) > STALL_MS for s in csv.DictReader(f))


def t5_router():
    """The newest routing run that logged real-prompt points."""
    runs = [p.parent.name for p in sorted(SWEEPS.glob("*-router/router_summary.csv")) if "_speed" in p.read_text()]
    return runs[-1]


def t5():
    t5_jobs_ = t5_jobs()
    router = {r["point"]: r for r in csv.DictReader((SWEEPS / t5_router() / "router_summary.csv").open())
              if int(r["pass_tokens"]) == int(r["point"].split("_")[0][1:])}  # full-batch decode passes
    per_expert_ms = EXPERT_BYTES / GPUS / HBM_BPS * MOE_LAYERS * 1e3
    rows = []
    fig, ax = plt.subplots(figsize=(4.2, 2.1))
    for x, (b, i) in enumerate(T5_POINTS):
        name = f"b{b}_i{i}_o128"
        extra = float(router[name + "_speed"]["distinct_experts_mean"]) - float(router[name]["distinct_experts_mean"])
        pred = max(extra, 0) * per_expert_ms
        ax.bar(x, pred, 0.55, color="#DDE6F0", edgecolor=BLUE, linewidth=0.8,
               label="predicted: extra experts × 1.4 µs × 42 layers" if x == 0 else None)
        row = {"point": name, "extra_experts": round(extra, 1), "predicted_ms": round(pred, 2)}
        for dx, layout in [(-0.12, "TP8"), (0.12, "TEP8")]:
            deltas = []
            for job in t5_jobs_[layout]:
                s = {(r["batch"], r["input_len"], r["text"]): r for r in csv.DictReader((SWEEPS / job / "summary.csv").open())}
                rnd, real = s.get((str(b), str(i), "random")), s.get((str(b), str(i), "speed"))
                if not rnd or not real or rnd["status"] != "ok" or real["status"] != "ok":
                    continue
                if stalled(job, rnd) or stalled(job, real):
                    continue
                # Full-batch decode steps, as the Measurement protocol states.
                d_real = full_batch_decode_ms(SWEEPS / job, b, i, 128, "speed")
                d_rnd = full_batch_decode_ms(SWEEPS / job, b, i, 128)
                if d_real is not None and d_rnd is not None:
                    deltas.append(d_real - d_rnd)
            ax.scatter([x + dx] * len(deltas), deltas, s=22, zorder=3, color=BLUE if layout == "TP8" else ORANGE,
                       edgecolor="black", linewidth=0.4, label=f"measured, {layout}" if x == 0 else None)
            row[f"{layout}_measured_ms"] = " ".join(f"{d:.2f}" for d in deltas)
        ax.text(x, -0.32, f"+{extra:.0f} experts" if extra > 0.5 else "same experts", ha="center",
                va="top", fontsize=6.5, color=BLUE)
        rows.append(row)
    ax.tick_params(axis="x", length=0, pad=12)
    ax.set_xticks(range(len(T5_POINTS)), [f"batch {b}\n{i // 1024}K in" if i >= 1024 else f"batch {b}\n{i} in"
                                          for b, i in T5_POINTS])
    ax.set_ylabel("extra decode step (ms)\nreal − random text")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylim(-0.75, 4.6)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    save(fig, "p_t5", rows)


def roofline():
    """The report's roofline (roofline.csv) drawn wide, to fill a block's width under the
    breakdown instead of sitting beside text, legend on the right."""
    from matplotlib.lines import Line2D
    p, b = 1.453e15, 2.282e12  # measured FP8 GEMM and HBM peaks (figures.peaks)
    rows = list(csv.DictReader((DATA / "roofline.csv").open()))
    colors = {"moe": BLUE, "gemm": GREEN}
    # One marker per trace point, in the report figure's order and shapes (figures.POINTS).
    names = {"b1_i512_o128": "decode, batch 1", "b8_i512_o128": "decode, batch 8",
             "b32_i512_o128": "decode, batch 32", "b128_i512_o128": "decode, batch 128",
             "b1_i512_o1": "prefill 512", "b1_i8192_o1": "prefill 8192"}
    markers = dict(zip(names, "osvP^D"))
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ridge = p / b
    ax.axvspan(0.5, ridge, color="#EEF2F6", zorder=0)
    ax.plot([0.5, ridge, 3000], [0.5 * b / 1e12, p / 1e12, p / 1e12], color="black", linewidth=1.2)
    ax.text(ridge, p / 1e12 * 1.3, f"ridge {ridge:.0f} FLOP/B", fontsize=8, ha="center")
    ax.text(1.4, 1.4 * b / 1e12 * 1.7, f"HBM {b / 1e12:.2f} TB/s", fontsize=8, rotation=22)
    ax.text(1400, p / 1e12 * 0.55, f"FP8 {p / 1e15:.2f} PFLOP/s", fontsize=8, ha="center")
    ax.text(0.6, 2500, "memory-bound", fontsize=8, color="#555555", style="italic", va="top")
    for r in rows:
        ax.scatter(float(r["intensity"]), float(r["tflops"]), marker=markers[r["point"]], s=34,
                   color=colors[r["family"]], edgecolor="black" if r["layout"] == "TEP8" else "none",
                   linewidth=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 3000)
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("TFLOP/s per GPU")
    legend = [Line2D([], [], marker="o", linestyle="", color=BLUE, label="Routed experts"),
              Line2D([], [], marker="o", linestyle="", color=GREEN, label="Other GEMMs"),
              Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="black",
                     label="black edge: TEP8")]
    legend += [Line2D([], [], marker=m, linestyle="", color="gray", label=names[k]) for k, m in markers.items()]
    ax.legend(handles=legend, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.05))
    save(fig, "p_roofline")


def roofline_narrow():
    """The roofline at a third of the poster's width, for the minimal poster (poster_minimal.tex):
    same points and markers as roofline(), legend inside."""
    from matplotlib.lines import Line2D
    p, b = 1.453e15, 2.282e12
    rows = list(csv.DictReader((DATA / "roofline.csv").open()))
    colors = {"moe": BLUE, "gemm": GREEN}
    names = {"b1_i512_o128": "decode, batch 1", "b8_i512_o128": "decode, batch 8",
             "b32_i512_o128": "decode, batch 32", "b128_i512_o128": "decode, batch 128",
             "b1_i512_o1": "prefill 512", "b1_i8192_o1": "prefill 8192"}
    markers = dict(zip(names, "osvP^D"))
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ridge = p / b
    ax.axvspan(0.5, ridge, color="#EEF2F6", zorder=0)
    ax.plot([0.5, ridge, 3000], [0.5 * b / 1e12, p / 1e12, p / 1e12], color="black", linewidth=1.2)
    ax.text(ridge * 0.85, p / 1e12 * 1.35, f"ridge {ridge:.0f} FLOP/B", fontsize=7.5, ha="right")
    ax.text(ridge * 1.15, p / 1e12 * 1.35, f"{p / 1e15:.2f} PFLOP/s", fontsize=7.5, ha="left")
    ax.text(1.4, 1.4 * b / 1e12 * 1.7, f"HBM {b / 1e12:.2f} TB/s", fontsize=8, rotation=22)
    ax.text(0.6, 2500, "memory-bound", fontsize=8, color="#555555", style="italic", va="top")
    for r in rows:
        ax.scatter(float(r["intensity"]), float(r["tflops"]), marker=markers[r["point"]], s=30,
                   color=colors[r["family"]], edgecolor="black" if r["layout"] == "TEP8" else "none",
                   linewidth=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 3000)
    ax.set_ylim(0.7, 5000)
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("TFLOP/s per GPU")
    legend = [Line2D([], [], marker="o", linestyle="", color=BLUE, label="Routed experts"),
              Line2D([], [], marker="o", linestyle="", color=GREEN, label="Other GEMMs")]
    legend += [Line2D([], [], marker=m, linestyle="", color="gray", label=names[k]) for k, m in markers.items()]
    legend.append(Line2D([], [], marker="o", linestyle="", color="white", markeredgecolor="black",
                         label="black edge: TEP8"))
    ax.legend(handles=legend, fontsize=5.5, frameon=False, loc="lower right", ncol=2)
    save(fig, "p_roofline_narrow")


def prefill():
    """Share of one prefill pass (TP8, 2x4) by Eq. 1 part: 512 tokens against 8192 tokens."""
    rows = {r["point"]: r for r in csv.DictReader((DATA / "breakdown.csv").open())
            if r["layout"] == "TP8" and r["topology"] == "2x4"}
    compute_keys = ["moe_ms", "gemm_ms", "attention_ms", "hyper_connection_ms", "quant_norm_act_ms", "other_ms"]
    parts = [("Compute", GREEN, lambda r: sum(float(r[k]) for k in compute_keys)),
             ("All-reduce transfer", RED, lambda r: float(r["nccl_transfer_ms"])),
             ("Waiting for peers", PINK, lambda r: float(r["nccl_wait_ms"])),
             ("Idle", "#DDDDDD", lambda r: float(r["idle_ms"]))]
    fig, ax = plt.subplots(figsize=(4.2, 1.8))
    out = []
    for y, (point, label) in enumerate([("b1_i512_o1", "512 tokens"), ("b1_i8192_o1", "8192 tokens")]):
        r, left = rows[point], 0.0
        total = sum(get(r) for _, _, get in parts)
        for name, color, get in parts:
            v = 100 * get(r) / total
            ax.barh(y, v, left=left, color=color, height=0.6, edgecolor="white", linewidth=0.6,
                    label=name if y == 0 else None)
            if v > 9:
                ax.text(left + v / 2, y, f"{get(r):.0f} ms", ha="center", va="center", fontsize=7.5,
                        color="white" if color != "#DDDDDD" else "black", fontweight="bold")
            left += v
        out.append({"pass": label, **{name: round(get(r), 1) for name, _, get in parts}})
    ax.set_yticks([0, 1], ["512 tokens", "8192 tokens"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the pass (%), TP8, 2 nodes")
    ax.legend(ncol=2, fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "p_prefill", out)


def graphs():
    """Standalone prefill step against pass size, default CUDA graphs against graphs to 1024 tokens (T6)."""
    rows = [r for r in csv.DictReader((DATA / "t6.csv").open()) if r["part"] == "standalone"]
    fig, ax = plt.subplots(figsize=(4.2, 2.2))
    at512 = {}
    for setting, label, color in [("default", "vLLM default (graphs to 256)", GREY),
                                  ("CUDA graphs to 1024 tokens", "graphs to 1024 tokens", BLUE)]:
        pts = sorted((int(r["tokens"]), float(r["step_ms"])) for r in rows if r["setting"] == setting)
        at512[setting] = dict(pts)[512]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", markersize=4, color=color, label=label, lw=1.8)
    ax.axvline(256, color="gray", linestyle=":", linewidth=1)
    hi, lo = at512["default"], at512["CUDA graphs to 1024 tokens"]
    ax.annotate("", xy=(512, lo + 4), xytext=(512, hi - 2), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4))
    ax.text(560, (hi + lo) / 2, f"{(lo / hi - 1) * 100:.0f}%", color=BLUE, fontsize=8, fontweight="bold", va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 64, 256, 1024], ["16", "64", "256", "1024"])
    ax.set_ylim(0, 160)
    ax.set_xlabel("prefill tokens (batch 1)")
    ax.set_ylabel("prefill step (ms)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    save(fig, "p_graphs")


def layout():
    """TEP8 output throughput relative to TP8, 512-token inputs, per batch and topology (T4)."""
    rows = {(r["topology"], int(r["batch"])): r for r in csv.DictReader((DATA / "t4_winner.csv").open())
            if r["input_len"] == "512"}
    batches = [1, 8, 32, 128]
    verdict = {(r["a"].split()[1], int(r["batch"])): r["verdict"]
               for r in csv.DictReader((SWEEPS / "comparisons.csv").open())
               if r["compare"] == "layout" and r["metric"] == "output_tokens_per_s"
               and r["input_len"] == "512" and r["output_len"] == "128"}
    fig, ax = plt.subplots(figsize=(4.2, 2.0))
    out = []
    for k, (topo, color) in enumerate([("2x4", BLUE), ("4x2", ORANGE)]):
        vals = [(float(rows[(topo, b)]["tep8_over_tp8"]) - 1) * 100 for b in batches]
        out += [{"topology": topo, "batch": b, "tep8_vs_tp8_pct": round(v, 1)} for b, v in zip(batches, vals)]
        xs = [i + (k - 0.5) * 0.36 for i in range(len(batches))]
        ax.bar(xs, vals, 0.36, color=color, label=topo.replace("x", "×"))
        for x, v, b in zip(xs, vals, batches):
            if verdict[(topo, b)] != "separated":  # the 5 runs of each layout overlap
                ax.bar(x, v, 0.36, color="white", alpha=0.55, hatch="////", edgecolor=color, linewidth=0)
        for x, v in zip(xs, vals):
            ax.text(x, v + (0.4 if v >= 0 else -0.4), f"{v:+.0f}%", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=6.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(batches)), [f"batch {b}" for b in batches])
    ax.set_ylabel("TEP8 vs TP8\noutput tokens/s (%)", fontsize=8)
    vals = [v["tep8_vs_tp8_pct"] for v in out]
    ax.set_ylim(min(vals) - 3, max(vals) + 3)
    ax.legend(fontsize=7, frameon=False, loc="lower right", ncol=2)
    ax.text(0.01, 0.98, "512-token inputs; hatched: run ranges overlap", transform=ax.transAxes,
            fontsize=6.5, va="top", color="#444444")
    save(fig, "p_layout", out)


def timeline():
    """Sketch of Eq. 1: three GPUs through one layer and its all-reduce. The all-reduce starts when the
    last GPU arrives, so earlier GPUs wait. Illustrative lengths, not data."""
    fig, ax = plt.subplots(figsize=(4.2, 1.9))
    lanes = [("GPU 0", 3.0), ("GPU 1", 4.2), ("GPU 2", 3.5)]
    start_ar, ar = 4.2, 2.0
    for y, (name, comp) in enumerate(lanes[::-1]):
        ax.barh(y, comp, color=GREEN, height=0.6, edgecolor="white")
        if comp < start_ar:
            ax.barh(y, start_ar - comp, left=comp, color=PINK, height=0.6, edgecolor="white")
        ax.barh(y, ar, left=start_ar, color=RED, height=0.6, edgecolor="white")
        ax.barh(y, 0.6, left=start_ar + ar, color="#DDDDDD", height=0.6, edgecolor="white")
    ax.set_yticks(range(3), [n for n, _ in lanes[::-1]])
    for x, label, color in [(1.6, "compute", GREEN), (3.85, "wait", PINK), (5.2, "transfer", RED), (6.5, "idle", "#888888")]:
        ax.text(x, 2.55, label, ha="center", fontsize=8, color=color, fontweight="bold")
    ax.set_ylim(-0.5, 2.9)
    ax.set_xlim(0, 7.2)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("sketch, not data: one layer, then its all-reduce", fontsize=8)
    save(fig, "p_timeline")


if __name__ == "__main__":
    roofline()
    setup()
    topology()
    t5()
    # The minimal poster's own (poster_minimal.tex).
    roofline_narrow()
    timeline()
    prefill()
    graphs()
    layout()
