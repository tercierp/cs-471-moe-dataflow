"""Achievable matrix-multiplication throughput on one H100: the compute ceiling P.

    python3 benchmarks/gemm_peak.py > results/gemm/<job>.jsonl     (inside the image)

The roofline ridge is R = P / B, with B = 2.28 TB/s from benchmarks/hbm_peak.py.
The datasheet's dense FP8 peak (1.5-2.0 PFLOP/s) overstates P, so we measure it:

    square   FP8 (torch._scaled_mm, per-tensor scales, BF16 output) and BF16 at
             4096-16384, the best case for the tensor cores. P is the best FP8 result.
    model    GLM-5.3-Flash shapes at T tokens (M = T): the TP8 shards of the dense
             MLP and one full routed expert (as TEP8 holds it), from 1 to 8192 tokens.
             Small T shows the weight-read-bound regime, large T the compute-bound one.

Each line: kind, dtype, m, n, k, ms (median of 50 after 10 warm-up runs), TFLOP/s,
and GB/s counting each operand and the output read or written once (a lower bound
on HBM traffic).
"""

import json
import statistics

import torch

HIDDEN = 4096
DENSE_INTERMEDIATE = 12288   # first_k_dense_replace layers
EXPERT_INTERMEDIATE = 2048   # moe_intermediate_size
TP = 8
TOKENS = [1, 8, 32, 128, 512, 2048, 4096, 8192]

# (name, n, k): y[T, n] = x[T, k] @ w[k, n]
MODEL_SHAPES = [
    ("dense_gate_up_tp8", 2 * DENSE_INTERMEDIATE // TP, HIDDEN),
    ("dense_down_tp8", HIDDEN, DENSE_INTERMEDIATE // TP),
    ("expert_gate_up", 2 * EXPERT_INTERMEDIATE, HIDDEN),
    ("expert_down", HIDDEN, EXPERT_INTERMEDIATE),
]


def time_ms(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def gemm(dtype, m, n, k):
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    # _scaled_mm needs the second operand column-major: build [n, k] and transpose.
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).t()
    if dtype == "fp8":
        a, b = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
        one = torch.ones((), device="cuda", dtype=torch.float32)
        # M below 16 is padded: _scaled_mm requires dimensions divisible by 16.
        if m % 16:
            a = torch.nn.functional.pad(a.float(), (0, 0, 0, 16 - m % 16)).to(torch.float8_e4m3fn)
        fn = lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
        elem = 1
    else:
        fn = lambda: a @ b
        elem = 2
    ms = time_ms(fn)
    flops = 2 * m * n * k
    nbytes = elem * (m * k + k * n) + 2 * m * n
    return {"ms": round(ms, 5), "tflops": round(flops / ms / 1e9, 1), "gbps": round(nbytes / ms / 1e6, 1)}


def main():
    print(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__}), flush=True)
    for dtype in ("fp8", "bf16"):
        for size in (4096, 8192, 16384):
            print(json.dumps({"kind": "square", "dtype": dtype, "m": size, "n": size, "k": size,
                              **gemm(dtype, size, size, size)}), flush=True)
    for name, n, k in MODEL_SHAPES:
        for t in TOKENS:
            print(json.dumps({"kind": name, "dtype": "fp8", "m": t, "n": n, "k": k,
                              **gemm("fp8", t, n, k)}), flush=True)


if __name__ == "__main__":
    main()
