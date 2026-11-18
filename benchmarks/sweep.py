"""Run the configs/matrix.yaml sweep against a running vLLM server.

Started by slurm/serve.sbatch when SWEEP is set, inside the serving image:
    SWEEP=grid sbatch --time=06:00:00 slurm/serve.sbatch TP8

Each point gets one warm-up wave of its own shape (kernel JIT stays out of the
timing), then a measured `vllm bench serve` run at a fixed concurrency. The server
logs every engine step (--enable-logging-iteration-details); the steps of the
measured run are saved next to its result, so the batch each step carried and
its step time can be checked against what was asked for.

Sets:
    grid     batch x input x output, TTFT / TPOT / throughput (H2)
    prefill  pass sizes at batch 1 and output 1 (H1)
    smoke    two small grid points, to test the pipeline
    trace    decode at batch 1 and 8, prefill at 512 and 8192 tokens (T2, with --profile)
    t4       grid at output 128 only, plus the 8192-token prefill; its batch 1 and 8
             decode points at 512 tokens and that prefill repeat the status report,
             to check new runs against the old ones
    all      grid + prefill
"""

import argparse
import csv
import itertools
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ITERATION = re.compile(
    r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
    r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time: ([\d.]+) ms"
)
KV_CACHE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
SUMMARY_FIELDS = [
    "layout", "text", "batch", "input_len", "output_len", "status",
    "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms", "mean_itl_ms",
    "output_throughput", "total_token_throughput",
    "decode_steps", "full_batch_share", "median_decode_step_ms", "max_prefill_step_ms",
    "start_epoch", "end_epoch",
]


def load_matrix():
    import yaml

    return yaml.safe_load((REPO / "configs/matrix.yaml").read_text())


def points(matrix, which):
    grid = [(b, i, o) for b, i, o in itertools.product(
        matrix["batch_size"], matrix["input_length"], matrix["output_length"])]
    prefill = [(1, p, 1) for p in matrix["pass_size"]]
    sets = {"grid": grid, "prefill": prefill, "all": grid + prefill,
            "smoke": [(1, 512, 128), (8, 512, 128)],
            "trace": [(1, 512, 128), (8, 512, 128), (1, 512, 1), (1, 8192, 1)],
            "t4": [p for p in grid if p[2] == 128] + [(1, 8192, 1)]}
    # Cheapest first: a time-limited job finishes as many points as it can.
    return sorted(dict.fromkeys(sets[which]), key=lambda p: p[0] * (p[1] + p[2]))


def kv_cache_tokens(server_log):
    match = KV_CACHE.search(server_log.read_text(errors="replace"))
    return int(match.group(1).replace(",", "")) if match else None


def bench(args, batch, input_len, output_len, num_prompts, result=None, profile=False):
    cmd = [
        "vllm", "bench", "serve", "--backend", "vllm", "--base-url", args.base_url,
        "--model", os.environ["MODEL"], "--dataset-name", "random",
        "--random-input-len", str(input_len), "--random-output-len", str(output_len),
        "--random-range-ratio", "0", "--ignore-eos", "--temperature", "0",
        "--max-concurrency", str(batch), "--num-prompts", str(num_prompts),
        "--seed", str(args.seed), "--disable-tqdm",
        "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
    ]
    if profile:
        cmd.append("--profile")
    if result:
        cmd += ["--save-result", "--result-dir", str(result.parent), "--result-filename", result.name,
                "--metadata", f"layout={args.layout}", f"batch={batch}", "text=random"]
    return subprocess.run(cmd, timeout=args.point_timeout, capture_output=True, text=True)


def step_stats(steps, batch):
    decode = [s for s in steps if s["ctx_reqs"] == 0 and s["gen_reqs"] > 0]
    prefill = [s for s in steps if s["ctx_reqs"] > 0]
    return {
        "decode_steps": len(decode),
        "full_batch_share": round(sum(s["gen_reqs"] == batch for s in decode) / len(decode), 3) if decode else "",
        "median_decode_step_ms": round(statistics.median(s["ms"] for s in decode), 2) if decode else "",
        "max_prefill_step_ms": max((s["ms"] for s in prefill), default=""),
    }


def run_point(args, out, writer, capacity, batch, input_len, output_len):
    name = f"b{batch}_i{input_len}_o{output_len}"
    row = {"layout": args.layout, "text": "random", "batch": batch,
           "input_len": input_len, "output_len": output_len}
    if capacity and batch * (input_len + output_len) > capacity:
        row["status"] = f"skipped: needs {batch * (input_len + output_len)} > {capacity} KV tokens"
    else:
        warmup = bench(args, batch, input_len, output_len, batch)
        start = args.server_log.stat().st_size
        result = out / f"{name}.json"
        waves = 4 if batch <= 8 else 3
        # The window analysis/gpm_windows.py averages GPU activity over.
        row["start_epoch"] = round(time.time(), 1)
        run = bench(args, batch, input_len, output_len, max(waves * batch, 8), result, profile=args.profile)
        row["end_epoch"] = round(time.time(), 1)
        time.sleep(2)  # let the last iteration lines reach the log
        with args.server_log.open(errors="replace") as log:
            log.seek(start)
            steps = [dict(zip(("i", "ctx_reqs", "ctx_tokens", "gen_reqs", "gen_tokens"), map(int, m.groups()[:5])),
                          ms=float(m.group(6))) for m in ITERATION.finditer(log.read())]
        with (out / f"{name}.steps.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["i", "ctx_reqs", "ctx_tokens", "gen_reqs", "gen_tokens", "ms"])
            w.writeheader()
            w.writerows(steps)
        if warmup.returncode or run.returncode or not result.exists():
            (out / f"{name}.err").write_text(warmup.stderr + run.stdout + run.stderr)
            row["status"] = "failed"
        else:
            metrics = json.loads(result.read_text())
            row.update({k: round(metrics[k], 3) for k in SUMMARY_FIELDS if isinstance(metrics.get(k), float)})
            row.update(step_stats(steps, batch))
            row["status"] = "ok"
    writer.writerow(row)
    print(f"{name}: {row['status']} tpot={row.get('median_tpot_ms', '-')} ttft={row.get('median_ttft_ms', '-')}",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=["grid", "prefill", "smoke", "trace", "t4", "all"])
    parser.add_argument("--layout", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", action="store_true",
                        help="profile each measured run (server needs --profiler-config)")
    parser.add_argument("--point-timeout", type=int, default=3600)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    capacity = kv_cache_tokens(args.server_log)
    print(f"KV cache: {capacity} tokens", flush=True)
    (args.out / "server.json").write_text(json.dumps({"layout": args.layout, "kv_cache_tokens": capacity}))

    summary = args.out / "summary.csv"
    with summary.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if f.tell() == 0:
            writer.writeheader()
        for batch, input_len, output_len in points(load_matrix(), args.set):
            run_point(args, args.out, writer, capacity, batch, input_len, output_len)
            f.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
