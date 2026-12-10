"""Figures made for the poster only, in a colourblind-safe palette (Okabe-Ito); otherwise the
same as analysis/poster_figures.py, whose figure code it mirrors.

    python analysis/poster_figures_colorblind.py   # writes submisisons/figures-colorblind/p_*.pdf, .png
                                                   # and the plotted data to submisisons/figures/p_*.csv

    p_setup     the two layouts and two topologies, drawn: what TP8 and TEP8 put on each
                GPU, and which GPU pairs talk over NVLink or InfiniBand.
    p_topology  one 8192-token prefill, TP8 and TEP8, on 2x4 and on 4x2, split as in Eq. 1
                (breakdown.csv), with the all-reduce model's transfer time marked.
    p_split     share of a step by Eq. 1 part, TP8 and TEP8, decode and prefill (minimal poster).
    p_roofline_narrow, p_timeline, p_graphs, p_layout: the other blocks' figures.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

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
    fig, (top, bot) = plt.subplots(2, 1, figsize=(4.2, 3.3), gridspec_kw={"height_ratios": [1.14, 1.25], "hspace": -0.1})
    for ax in (top, bot):
        ax.set_axis_off()
        ax.set_aspect("equal")

    # Layouts, scaled down: 16 stand-in experts (288 per MoE layer), 3 of them active for one token.
    # TP8 gives every GPU a 1/8 slice of every expert; TEP8 gives every GPU whole experts (2 here,
    # 36 in the model). Slices and whole experts fill the same area: same bytes per GPU.
    top.set_xlim(-0.2, 9.4)
    top.set_ylim(-0.85, 2.0)
    top.text(0, 1.75, "TP8: experts split 8 ways", fontsize=7.5, fontweight="bold", color=BLUE)
    top.text(4.9, 1.75, "TEP8: 36 whole experts/GPU", fontsize=7.5, fontweight="bold", color=ORANGE)
    n_experts, active = 16, {0, 1, 10}  # experts 0 and 1 sit on TEP8's GPU 0, expert 10 on its GPU 5
    for g in range(8):
        x, y = (g % 4) * 1.0, 0.8 if g < 4 else 0.0
        top.add_patch(Rectangle((x, y), 0.85, 0.7, facecolor="white", edgecolor="#333333", linewidth=0.6))
        for e in range(n_experts):  # a 1/8 slice of every expert
            top.add_patch(Rectangle((x + 0.05 + e * 0.047, y + 0.08), 0.039, 0.54, facecolor=BLUE,
                                    alpha=1.0 if e in active else 0.2, linewidth=0))
        x2, busiest = 4.9 + (g % 4) * 1.0, g == 0
        top.add_patch(Rectangle((x2, y), 0.85, 0.7, facecolor="white", edgecolor="black" if busiest else "#333333",
                                linewidth=1.8 if busiest else 0.6))
        for k, e in enumerate((2 * g, 2 * g + 1)):  # two whole experts
            top.add_patch(Rectangle((x2 + 0.09 + k * 0.36, y + 0.08), 0.31, 0.54, facecolor=ORANGE,
                                    alpha=1.0 if e in active else 0.2, linewidth=0))
    top.text(4.45, -0.38, "both: 2 all-reduces per layer + 1, 91 per pass", ha="center", fontsize=7, color="#444444")
    top.text(4.45, -0.72, "drawn: 16 of 288 experts in one layer, 2 per TEP8 GPU, 3 active", ha="center", fontsize=7,
             color="#444444")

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
    """One 8192-token prefill pass, TP8 and TEP8, on 2x4 and on 4x2, split as in Eq. 1 (breakdown.csv),
    with the all-reduce model's transfer marked (the same for both layouts: the same all-reduces)."""
    rows = {(r["layout"], r["topology"]): r for r in csv.DictReader((DATA / "breakdown.csv").open())
            if r["point"] == "b1_i8192_o1"}
    compute_keys = ["moe_ms", "gemm_ms", "attention_ms", "hyper_connection_ms", "quant_norm_act_ms", "other_ms"]
    parts = [("Compute", GREEN, lambda r: sum(float(r[k]) for k in compute_keys)),
             ("All-reduce transfer", RED, lambda r: float(r["nccl_transfer_ms"])),
             ("Waiting", PINK, lambda r: float(r["nccl_wait_ms"])),
             ("Idle", "#DDDDDD", lambda r: float(r["idle_ms"]))]
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    out, ticks, y = [], [], 0.0
    for topo, title in [("2x4", "two full nodes (2×4)"), ("4x2", "four half nodes (4×2)")]:
        ax.text(0, y - 0.66, title, fontsize=7.5, fontweight="bold", va="center")
        lo, hi = MODEL_MS[topo]
        for layout in ("TP8", "TEP8"):
            r, left = rows[(layout, topo)], 0.0
            for label, color, get in parts:
                v = get(r)
                ax.barh(y, v, left=left, color=color, height=0.6, edgecolor="white", linewidth=0.6,
                        label=label if not out else None)
                if v > 60:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white",
                            fontweight="bold")
                left += v
            ax.text(left + 8, y, f"{left:.0f} ms", va="center", fontsize=7)
            c0 = parts[0][2](r)  # the model's transfer, placed after the compute
            ax.plot([c0 + lo, c0 + hi], [y - 0.42, y - 0.42], color="black", lw=2.0, solid_capstyle="butt")
            ax.plot([c0 + lo, c0 + lo], [y - 0.48, y - 0.36], color="black", lw=1)
            if layout == "TP8":
                ax.text(c0 + hi + 10, y - 0.42, "model " + (f"{lo:.0f}" if round(lo) == round(hi) else f"{lo:.0f}-{hi:.0f}"),
                        va="center", fontsize=6.5)
            ticks.append((y, layout))
            out.append({"layout": layout, "topology": topo, **{label: round(get(r), 1) for label, _, get in parts},
                        "model_lo_ms": lo, "model_hi_ms": hi})
            y += 1.0
        y += 0.8
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 1.0, -1.1)
    ax.set_xlim(0, 880)
    ax.set_xlabel("ms per 8192-token prefill (mean GPU)", fontsize=8)
    ax.legend(ncol=4, fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.2, columnspacing=1)
    save(fig, "p_topology", out)


def roofline_narrow():
    """The roofline at a third of the poster's width, for the minimal poster (poster_minimal.tex):
    same points and markers as roofline(), legend inside."""
    from matplotlib.lines import Line2D
    p, b = 1.453e15, 2.282e12
    rows = list(csv.DictReader((DATA / "roofline.csv").open()))
    # Two GEMM groups, or one per block once trace_breakdown.py's per-block columns are in.
    colors = {"moe": BLUE, "gemm_dense_mla_out": GREEN, "gemm_kda_shared": "#666666",
              "gemm_dense_mlp": GREEN, "gemm_mla": "#56B4E9", "gemm_output": "#D55E00", "gemm_kda": "#666666",
              "gemm_shared": "#CC79A7"}
    labels = {"moe": "Routed experts", "gemm_dense_mla_out": "Dense MLP, MLA, output",
              "gemm_kda_shared": "KDA, shared expert", "gemm_dense_mlp": "Dense MLP", "gemm_mla": "MLA (with indexer)",
              "gemm_output": "Output layer", "gemm_kda": "KDA", "gemm_shared": "Shared expert, router"}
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
        if r["layout"] == "TEP8" and r["family"] != "moe":
            continue  # the same GEMM kernels as TP8: only the experts differ by layout
        ax.scatter(float(r["intensity"]), float(r["tflops"]), marker=markers[r["point"]], s=30,
                   color=colors[r["family"]], edgecolor="black" if r["layout"] == "TEP8" else "none",
                   linewidth=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 3000)
    ax.set_ylim(0.7, 5000)
    ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
    ax.set_ylabel("TFLOP/s per GPU")
    groups = list(dict.fromkeys(r["family"] for r in rows))
    legend = [Line2D([], [], marker="o", linestyle="", color=colors[g], label=labels[g]) for g in groups]
    legend += [Line2D([], [], marker=m, linestyle="", markerfacecolor="white", markeredgecolor="#444444",
                      label=names[k]) for k, m in markers.items()]
    legend.append(Line2D([], [], marker="o", linestyle="", color="white", markeredgecolor="black",
                         label="black edge: TEP8 experts"))
    ax.legend(handles=legend, fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    save(fig, "p_roofline_narrow")


def split():
    """Share of one step by Eq. 1 part, TP8 against TEP8 on 2x4: decode at batch 1 and 128, prefill
    passes of 512 and 8192 tokens (breakdown.csv, from the T2 traces)."""
    rows = {(r["layout"], r["point"]): r for r in csv.DictReader((DATA / "breakdown.csv").open())
            if r["topology"] == "2x4"}
    compute_keys = ["moe_ms", "gemm_ms", "attention_ms", "hyper_connection_ms", "quant_norm_act_ms", "other_ms"]
    parts = [("Compute", GREEN, lambda r: sum(float(r[k]) for k in compute_keys)),
             ("All-reduce transfer", RED, lambda r: float(r["nccl_transfer_ms"])),
             ("Waiting for peers", PINK, lambda r: float(r["nccl_wait_ms"])),
             ("Idle", "#DDDDDD", lambda r: float(r["idle_ms"]))]
    steps = [("b1_i512_o128", "decode, batch 1"), ("b128_i512_o128", "decode, batch 128"),
             ("b1_i512_o1", "prefill, 512 tokens"), ("b1_i8192_o1", "prefill, 8192 tokens")]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    out, ticks, y = [], [], 0.0
    for point, label in steps:
        ax.text(0, y - 0.62, label, fontsize=7.5, fontweight="bold", va="center")
        for layout in ("TP8", "TEP8"):
            r, left = rows[(layout, point)], 0.0
            total = sum(get(r) for _, _, get in parts)
            for name, color, get in parts:
                v = 100 * get(r) / total
                ax.barh(y, v, left=left, color=color, height=0.72, edgecolor="white", linewidth=0.6,
                        label=name if not out else None)
                if v > 11:
                    ms = get(r)
                    ax.text(left + v / 2, y, f"{ms:.1f}" if total < 50 else f"{ms:.0f}", ha="center", va="center",
                            fontsize=6.5, color="white" if color != "#DDDDDD" else "black", fontweight="bold")
                left += v
            ax.text(101.5, y, f"{total:.1f} ms" if total < 50 else f"{total:.0f} ms", va="center", fontsize=6.5)
            ticks.append((y, layout))
            out.append({"step": label, "layout": layout, **{name: round(get(r), 2) for name, _, get in parts},
                        "total_ms": round(total, 2)})
            y += 1.0
        y += 0.75
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=7)
    ax.set_ylim(y - 0.9, -1.1)
    ax.set_xlim(0, 100)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("share of the step (%), ms in the bars, 2 nodes", fontsize=7.5)
    ax.legend(ncol=4, fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.2, columnspacing=0.8)
    save(fig, "p_split", out)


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
    """TEP8 against TP8 (T4, comparisons.csv; hatched: the 5 runs of each layout overlap).
    Top: output throughput at 512-token inputs, per batch. Bottom, at batch 1 per input length:
    time to first token (prefill) and time per output token (decode); each layout wins one (H2)."""
    comp = [r for r in csv.DictReader((SWEEPS / "comparisons.csv").open())
            if r["compare"] == "layout" and r["output_len"] == "128"]

    def cell(metric, topo, batch, inp):
        r = next(r for r in comp if r["metric"] == metric and r["a"] == f"TP8 {topo}"
                 and r["batch"] == str(batch) and r["input_len"] == str(inp))
        return 100 * (float(r["ratio_b_over_a"]) - 1), r["verdict"] == "separated"

    def bar(ax, x, v, sep, color, label=None, unit="%"):
        ax.bar(x, v, 0.36, color=color, label=label)
        if not sep:
            ax.bar(x, v, 0.36, color="white", alpha=0.55, hatch="////", edgecolor=color, linewidth=0)
        ax.text(x, v + (0.4 if v >= 0 else -0.4), f"{v:+.0f}{unit}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=6)

    batches, inputs = [1, 8, 32, 128], [(512, "512"), (4096, "4K"), (32768, "32K")]
    fig, (top, bot) = plt.subplots(2, 1, figsize=(4.2, 4.0), gridspec_kw={"hspace": 0.32})
    out = []
    for k, (topo, color) in enumerate([("2x4", BLUE), ("4x2", ORANGE)]):
        dx = (k - 0.5) * 0.36
        for i, b in enumerate(batches):
            v, sep = cell("output_tokens_per_s", topo, b, 512)
            bar(top, i + dx, v, sep, color, topo.replace("x", "×") if i == 0 else None)
            out.append({"metric": "output_tokens_per_s", "topology": topo, "batch": b, "input_len": 512,
                        "tep8_vs_tp8_pct": round(v, 1), "separated": sep})
        for g, metric in enumerate(["ttft_ms", "tpot_ms"]):
            for i, (inp, _) in enumerate(inputs):
                v, sep = cell(metric, topo, 1, inp)
                bar(bot, g * 3.6 + i + dx, v, sep, color, unit="")
                out.append({"metric": metric, "topology": topo, "batch": 1, "input_len": inp,
                            "tep8_vs_tp8_pct": round(v, 1), "separated": sep})
    for ax in (top, bot):
        ax.axhline(0, color="black", lw=0.8)
        ax.tick_params(axis="x", length=0)
    top.set_xticks(range(len(batches)), [f"batch {b}" for b in batches], fontsize=7)
    top.set_ylabel("TEP8 vs TP8\noutput tokens/s (%)", fontsize=7.5)
    top.set_ylim(-12.5, 8)
    top.text(0.01, 0.98, "512-token inputs; below 0: TEP8 slower", transform=top.transAxes, fontsize=6.5,
             va="top", color="#444444")
    top.legend(fontsize=6.5, frameon=False, loc="lower right", ncol=2)
    bot.set_xticks([g * 3.6 + i for g in range(2) for i in range(3)], [n for _ in range(2) for _, n in inputs],
                   fontsize=7)
    bot.set_ylabel("TEP8 vs TP8\ntime, batch 1 (%)", fontsize=7.5)
    bot.set_ylim(-7, 12.5)
    for g, name in enumerate(["time to first token", "time per output token"]):
        bot.text(g * 3.6 + 1, 11.8, name, ha="center", va="top", fontsize=7, fontweight="bold")
    bot.text(0.99, 0.04, "below 0: TEP8 faster\nhatched: runs overlap", transform=bot.transAxes, fontsize=6.5,
             color="#444444", ha="right")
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
    setup()
    topology()
    roofline_narrow()
    timeline()
    split()
    graphs()
    layout()
