"""Analytical roofline of one GLM-5.3-Flash forward pass, per kernel family and GPU.

    python analysis/roofline.py [--peak-tflops 1500] [--hbm-tbps 2.28]

Writes results/roofline/families.csv and prints a summary. Weight shapes and dtypes
come from the safetensors headers (exact, nothing hand-copied), the routing from the
router logs (Table "Expert routing" of the status report).

For a pass of T tokens on 8 GPUs, per GPU and family:
    F  FLOPs: 2 x tokens x weight elements, divided over 8 GPUs. Routed experts see
       8 tokens per token (top-8); under TEP8 the busiest GPU gets `imbalance` times
       its share (approximation: token load follows the distinct-expert imbalance).
    Q  HBM bytes: weights read once, plus activations. TP splits every weight over 8
       GPUs, except those vLLM replicates (REPLICATED: read and computed whole on every
       GPU); routed experts are read only when active: TP8 reads 1/8 of each of the
       `distinct(T)` active experts, TEP8's busiest GPU reads whole experts,
       imbalance x distinct(T) / 8 of them. Activations: a column-parallel linear
       reads its full input and writes 1/8 of the output, a row-parallel one
       (down_proj, o_proj) the reverse, BF16. KDA reads and writes its recurrent
       state once per request and layer (FP32, 64 heads x 128 x 128, split over 8).
    Not counted: the attention core (MLA scores over the KV cache, the indexer's
    top-k), norms and elementwise kernels; small at our 512-token decode contexts.
Bound: compute if F/P > Q/B, else memory. Intensity F/Q against the ridge P/B.
"""

import argparse
import csv
import glob
import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GPUS = 8
TOP_K = 8
N_EXPERTS = 288
BYTES = {"F8_E4M3": 1, "BF16": 2, "F32": 4}
# Router logs, TP8 2x4 (status report): pass tokens -> distinct experts per MoE layer,
# and TEP8 imbalance (busiest GPU's distinct experts / average).
ROUTING = [(1, 8, 2.57), (8, 46, 1.55), (512, 209, 1.12), (3074, 269, 1.04)]
TOKENS = [1, 8, 32, 128, 512, 2048, 4096, 8192]
ROW_PARALLEL = ("down_proj", "o_proj")
# Weights vLLM keeps whole on every GPU instead of splitting them over the 8 (deepseek_v2.py of
# the pinned image: the MLA's q_a and kv_a projections are ReplicatedLinear, and so are the
# sparse indexer's weights). The router gate and KDA's projections are taken as split.
REPLICATED = ("q_a_proj", "kv_a_proj", ".indexer.")
KDA_STATE_BYTES = 64 * 128 * 128 * 4   # per request and layer, all heads


def routing(t):
    """Distinct experts and imbalance at t tokens: linear in log t between measured points."""
    pts = ROUTING
    if t <= pts[0][0]:
        return pts[0][1], pts[0][2]
    for (t0, d0, i0), (t1, d1, i1) in zip(pts, pts[1:]):
        if t <= t1:
            w = math.log(t / t0) / math.log(t1 / t0)
            return d0 + w * (d1 - d0), i0 + w * (i1 - i0)
    (t0, d0, i0), (t1, d1, i1) = pts[-2], pts[-1]
    w = math.log(t / t1) / math.log(t1 / t0)
    return min(N_EXPERTS, d1 + w * (d1 - d0)), max(1.0, i1 + w * (i1 - i0))


def snapshot():
    hf = Path(__import__("os").environ.get("HF_HOME", f"/scratch/{__import__('getpass').getuser()}/moe-dataflow/hf"))
    found = sorted(hf.glob("hub/models--zai-org--GLM-5.3-Flash/snapshots/*/"))
    if not found:
        raise SystemExit(f"no GLM-5.3-Flash snapshot under {hf}")
    return found[-1]


def tensors(snap):
    for f in sorted(glob.glob(str(snap / "*.safetensors"))):
        with open(f, "rb") as fh:
            header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        for name, meta in header.items():
            if name != "__metadata__":
                yield name, meta["dtype"], meta["shape"]


def family(name, layer, config):
    """Kernel family of a weight, or None if it is not used in our serving setup."""
    if name.startswith("model.visual") or layer == config["num_hidden_layers"]:  # vision tower, MTP layer
        return None
    if "embed_tokens" in name:
        return None  # a lookup, not a matmul
    if "lm_head" in name:
        return "lm_head"
    if ".mlp.experts." in name:
        return "routed_experts"
    if ".mlp.shared_experts." in name:
        return "shared_expert"
    if ".mlp.gate." in name:
        return "router"
    if ".mlp." in name:
        return "dense_mlp"
    if ".self_attn.indexer." in name:
        return "mla_indexer"
    if ".self_attn." in name:
        return "kda" if layer in config["linear_attn_config"]["kda_layers"] else "mla"
    if ".hc_" in name:
        return "hyper_connection"
    return "norms"


def weights(snap, config):
    """{family: [(name, dtype, shape)]} for 2-D weight matrices, plus small tensors' bytes."""
    linear, other = defaultdict(list), defaultdict(int)
    for name, dtype, shape in tensors(snap):
        m = re.search(r"layers\.(\d+)\.", name)
        fam = family(name, int(m.group(1)) if m else None, config)
        if fam is None:
            continue
        if name.endswith(".weight") and len(shape) == 2 and "norm" not in name and "conv1d" not in name:
            linear[fam].append((name, dtype, shape))
        else:
            other[fam] += BYTES.get(dtype, 2) * math.prod(shape)
    return linear, other


def per_gpu(linear, other, config, layout, t, requests):
    """{family: (flops, bytes)} per GPU for a pass of t tokens over `requests` sequences."""
    distinct, imbalance = routing(t)
    expert_tensors = len(linear["routed_experts"]) / N_EXPERTS   # one expert = gate, up, down, x MoE layers
    out = {}
    for fam, mats in linear.items():
        flops = q = 0.0
        for name, dtype, (n, k) in mats:
            w_bytes = BYTES[dtype] * n * k
            if fam == "routed_experts":
                # Each expert tensor sees on average t * TOP_K / N_EXPERTS tokens.
                tokens = t * TOP_K / N_EXPERTS
                active = distinct / N_EXPERTS          # share of experts read
                if layout == "TEP8":
                    flops += 2 * tokens * n * k * imbalance / GPUS
                    q += w_bytes * active * imbalance / GPUS
                else:
                    flops += 2 * tokens * n * k / GPUS
                    q += w_bytes * active / GPUS
                q += 2 * tokens * (n + k) / GPUS
                continue
            if any(r in name for r in REPLICATED):   # whole weight, whole input and output
                flops += 2 * t * n * k
                q += w_bytes + 2 * t * (n + k)
                continue
            flops += 2 * t * n * k / GPUS
            q += w_bytes / GPUS
            full, split = (n, k) if name.rsplit(".", 2)[-2].endswith(ROW_PARALLEL) else (k, n)
            q += 2 * t * (full + split / GPUS)
        out[fam] = [flops, q + other.get(fam, 0) / GPUS]
    kda_layers = len(config["linear_attn_config"]["kda_layers"])
    out.setdefault("kda", [0.0, 0.0])[1] += 2 * requests * kda_layers * KDA_STATE_BYTES / GPUS
    for fam, b in other.items():
        out.setdefault(fam, [0.0, b / GPUS])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peak-tflops", type=float, default=1500.0,
                    help="FP8 dense peak P; datasheet 1500-2000 until benchmarks/gemm_peak.py runs")
    ap.add_argument("--hbm-tbps", type=float, default=2.28, help="measured read bandwidth B")
    args = ap.parse_args()
    peak, bw = args.peak_tflops * 1e12, args.hbm_tbps * 1e12
    ridge = peak / bw

    snap = snapshot()
    config = json.loads((snap / "config.json").read_text())
    config = config.get("text_config", config)
    linear, other = weights(snap, config)

    rows = []
    # Decode: t tokens = t requests, one token each. Prefill: one request of t tokens.
    for phase in ("decode", "prefill"):
        for layout in ("TP8", "TEP8"):
            for t in TOKENS:
                if phase == "decode" and t > 128:
                    continue
                requests = t if phase == "decode" else 1
                fams = per_gpu(linear, other, config, layout, t, requests)
                total_f = sum(f for f, _ in fams.values())
                total_q = sum(q for _, q in fams.values())
                for fam, (f, q) in sorted(fams.items()) + [("total", (total_f, total_q))]:
                    t_c, t_m = f / peak * 1e3, q / bw * 1e3
                    rows.append({
                        "phase": phase, "layout": layout, "tokens": t, "family": fam,
                        "gflop": round(f / 1e9, 3), "mbytes": round(q / 1e6, 3),
                        "intensity": round(f / q, 1) if q else "",
                        "t_compute_ms": round(t_c, 4), "t_memory_ms": round(t_m, 4),
                        "bound": "compute" if t_c > t_m else "memory",
                    })

    out = REPO / "results/roofline/families.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"P = {args.peak_tflops:.0f} TFLOP/s, B = {args.hbm_tbps} TB/s, ridge = {ridge:.0f} FLOP/B")
    totals = defaultdict(float)
    for fam, mats in linear.items():
        totals[fam] += sum(BYTES[d] * n * k for _, d, (n, k) in mats)
    for fam, b in other.items():
        totals[fam] += b
    print("weights per family (GB, all GPUs):",
          ", ".join(f"{k} {v / 1e9:.1f}" for k, v in sorted(totals.items(), key=lambda kv: -kv[1])))
    print(f"{'phase':8}{'layout':6}{'T':>6}  {'family':16}{'GFLOP':>9}{'MB':>9}{'F/Q':>8}{'t_c ms':>9}{'t_m ms':>9}  bound")
    for r in rows:
        if r["family"] in ("total", "routed_experts", "dense_mlp", "kda", "mla") and r["layout"] == "TP8":
            print(f"{r['phase']:8}{r['layout']:6}{r['tokens']:>6}  {r['family']:16}{r['gflop']:>9.1f}"
                  f"{r['mbytes']:>9.1f}{r['intensity']!s:>8}{r['t_compute_ms']:>9.3f}{r['t_memory_ms']:>9.3f}  {r['bound']}")
    print(f"wrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
