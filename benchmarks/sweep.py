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
    trace    decode at batch 1 and 8, prefill at 512 and 8192 tokens (T7, with --profile)
    t2       trace's points plus decode at batch 32 and 128 (T2, with --profile)
    t4       grid at output 128 only, plus the 8192-token prefill; its batch 1 and 8
             decode points at 512 tokens and that prefill repeat the status report,
             to check new runs against the old ones
    t3       standalone prefills of 16-1024 tokens (CUDA graphs end at 256 tokens), then
             co-location: single prompts of 16, 64 and 256 tokens join a steady decode
             batch of 1 or 8 (colocate.csv, co_b<batch>_p<prompt>.steps.csv)
    t5       real prompts (SPEED-Bench, benchmarks/real_prompts.py) against random tokens at
             T4's extremes; each point runs with random then real text on the same server,
             so the pair shares nodes (<name>.json and <name>_speed.json)
    stall    the two T4 points whose runs stalled for 10 s (b128_i512_o128, b32_i4096_o128),
             twice in a row on the same server (<name>_pass1, <name>_pass2), keeping the
             warm-up's steps too (<name>.warmup.steps.csv): a one-time compile should stall
             the first pass only. Run with COLD_CACHE or CACHE_FROM (slurm/serve.sbatch) and
             read with analysis/stalls.py.
    ttft     batch 8 with 32K inputs, random then real text on the same server, as in T5.
             Run with SWEEP=ttft (slurm/serve.sbatch): the server then logs with
             millisecond timestamps and logs each request when it reaches the engine. Saves
             per-request TTFTs (--save-detailed), each step's log time in the steps CSV, and
             <name>.requests.csv (arrival of each request); read with analysis/ttft_order.py.
    o1024    T4's 512-token points with 1024 output tokens, batch 1 to 128
    mixtrace T3's co-location of 16- and 64-token prompts with a decode batch of 1 or 8 only,
             each probe run profiled (TORCH_PROFILE=1): the trace holds mixed steps and the
             decode-only steps between them (analysis/trace_breakdown.py)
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
# With SWEEP=ttft the server logs "INFO 11-29 14:03:12.345 [file.py:12] ..." (milliseconds).
STAMP = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) \[")
RECEIVED = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) \[[^\]]*\] Received request (\S+?):")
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
    "start_epoch", "end_epoch", "tag", "completed",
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
            # The profiler keeps the first 30 steps of a point: at batch 32 and 128, 26 and 20
            # of them are full-batch decode steps, the ones trace_breakdown.py summarises.
            "t2": [(1, 512, 128), (8, 512, 128), (32, 512, 128), (128, 512, 128), (1, 512, 1), (1, 8192, 1)],
            "t4": [p for p in grid if p[2] == 128] + [(1, 8192, 1)],
            "t3": [(1, p, 1) for p in T3_STANDALONE],
            "t5": T5_POINTS,
            "stall": [(128, 512, 128), (32, 4096, 128)],
            "ttft": [(8, 32768, 128)],
            "o1024": [(b, 512, 1024) for b in (1, 8, 32, 128)],
            "mixtrace": []}
    # Cheapest first: a time-limited job finishes as many points as it can.
    return sorted(dict.fromkeys(sets[which]), key=lambda p: p[0] * (p[1] + p[2]))


def kv_cache_tokens(server_log):
    match = KV_CACHE.search(server_log.read_text(errors="replace"))
    return int(match.group(1).replace(",", "")) if match else None


T3_STANDALONE = [16, 64, 128, 256, 384, 512, 1024]
T3_BASE_BATCHES = [1, 8]
T3_PROBES = [16, 64, 256]
T3_PROBES_PER_SIZE = 12
T3_BASE_INPUT, T3_BASE_OUTPUT = 512, 4096   # long enough to outlast the probes

# T4's extremes: small batches with short inputs (where TP8 leads), the largest batch,
# and the longest inputs that fit a batch.
T5_POINTS = [(1, 512, 128), (8, 512, 128), (32, 4096, 128), (128, 512, 128), (8, 32768, 128)]
# Prompt files and the pandas the custom dataset loader needs (the image lacks it).
SCRATCH = Path(os.environ.get("PROJECT_SCRATCH", f"/scratch/{os.environ.get('USER')}/moe-dataflow"))


def bench_cmd(args, batch, input_len, output_len, num_prompts, text="random"):
    if text == "random":
        data = ["--dataset-name", "random", "--random-input-len", str(input_len),
                "--random-output-len", str(output_len), "--random-range-ratio", "0"]
    else:  # SPEED-Bench prompts cut to input_len tokens, no chat template
        data = ["--dataset-name", "custom", "--dataset-path", str(SCRATCH / f"prompts/speed_{input_len}.jsonl"),
                "--custom-output-len", str(output_len), "--skip-chat-template"]
    return [
        "vllm", "bench", "serve", "--backend", "vllm", "--base-url", args.base_url,
        "--model", os.environ["MODEL"], *data, "--ignore-eos", "--temperature", "0",
        "--max-concurrency", str(batch), "--num-prompts", str(num_prompts),
        "--seed", str(args.seed), "--disable-tqdm",
        "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
    ]


def bench(args, batch, input_len, output_len, num_prompts, result=None, profile=False, text="random"):
    cmd = bench_cmd(args, batch, input_len, output_len, num_prompts, text)
    if profile:
        cmd.append("--profile")
    if result:
        cmd += ["--save-result", "--result-dir", str(result.parent), "--result-filename", result.name,
                "--metadata", f"layout={args.layout}", f"batch={batch}", f"text={text}"]
        if args.set == "ttft":  # per-request TTFTs
            cmd.append("--save-detailed")
    env = dict(os.environ)
    if text != "random":
        env["PYTHONPATH"] = ":".join(filter(None, [str(SCRATCH / "pylib"), env.get("PYTHONPATH")]))
    return subprocess.run(cmd, timeout=args.point_timeout, capture_output=True, text=True, env=env)


def read_steps(server_log, start):
    """Engine steps logged after byte offset `start` of the server log, with the line's
    log time when the server logs milliseconds (SWEEP=ttft)."""
    with server_log.open(errors="replace") as log:
        log.seek(start)
        text = log.read()
    steps = []
    for m in ITERATION.finditer(text):
        step = dict(zip(("i", "ctx_reqs", "ctx_tokens", "gen_reqs", "gen_tokens"), map(int, m.groups()[:5])),
                    ms=float(m.group(6)))
        stamp = STAMP.search(text, text.rfind("\n", 0, m.start()) + 1, m.start())
        if stamp:
            step["log_time"] = stamp.group(1)
        steps.append(step)
    return steps


def write_steps(path, steps):
    fields = ["i", "ctx_reqs", "ctx_tokens", "gen_reqs", "gen_tokens", "ms"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["log_time"] * any("log_time" in s for s in steps))
        w.writeheader()
        w.writerows(steps)


def write_requests(path, server_log, start):
    """Each request's arrival at the engine (logged after tokenization), from byte offset start."""
    with server_log.open(errors="replace") as log:
        log.seek(start)
        arrivals = RECEIVED.findall(log.read())
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["log_time", "request"])
        w.writerows(arrivals)


def colocate(args, out, base_batch, probe_len, profile=False):
    """T3: single prompts of probe_len tokens, one after another, join a steady decode
    batch of base_batch requests. Each probe's prefill shares one engine step with the
    batch's decodes; compare those mixed steps with the decode-only steps between them."""
    name = f"co_b{base_batch}_p{probe_len}"
    bench(args, 1, probe_len, 1, 2)                       # warm the probe's shapes alone
    start = args.server_log.stat().st_size
    base = subprocess.Popen(bench_cmd(args, base_batch, T3_BASE_INPUT, T3_BASE_OUTPUT, base_batch),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Wait until the base batch decodes at full size.
    deadline = time.time() + 300
    while time.time() < deadline and not any(
            s["ctx_reqs"] == 0 and s["gen_reqs"] == base_batch for s in read_steps(args.server_log, start)):
        time.sleep(2)
    time.sleep(3)
    t0 = time.time()
    probe = bench(args, 1, probe_len, 1, T3_PROBES_PER_SIZE, profile=profile)
    t1 = time.time()
    still_running = base.poll() is None
    base.terminate()
    try:
        base.wait(timeout=60)
    except subprocess.TimeoutExpired:
        base.kill()
    time.sleep(5)
    steps = read_steps(args.server_log, start)
    write_steps(out / f"{name}.steps.csv", steps)
    mixed = [s["ms"] for s in steps if s["ctx_reqs"] == 1 and s["ctx_tokens"] == probe_len
             and s["gen_reqs"] == base_batch]
    decode = [s["ms"] for s in steps if s["ctx_reqs"] == 0 and s["gen_reqs"] == base_batch]
    row = {"layout": args.layout, "base_batch": base_batch, "probe_len": probe_len,
           "status": "ok" if probe.returncode == 0 and still_running and mixed else "failed",
           "mixed_steps": len(mixed), "median_mixed_ms": round(statistics.median(mixed), 2) if mixed else "",
           "decode_steps": len(decode), "median_decode_ms": round(statistics.median(decode), 2) if decode else "",
           "start_epoch": round(t0, 1), "end_epoch": round(t1, 1)}
    if row["status"] == "failed":
        (out / f"{name}.err").write_text(probe.stdout + probe.stderr + f"\nbase still running: {still_running}\n")
    print(f"{name}: {row['status']} mixed={row['median_mixed_ms']} ({len(mixed)}) "
          f"decode={row['median_decode_ms']} ({len(decode)})", flush=True)
    return row


def step_stats(steps, batch):
    decode = [s for s in steps if s["ctx_reqs"] == 0 and s["gen_reqs"] > 0]
    prefill = [s for s in steps if s["ctx_reqs"] > 0]
    return {
        "decode_steps": len(decode),
        "full_batch_share": round(sum(s["gen_reqs"] == batch for s in decode) / len(decode), 3) if decode else "",
        "median_decode_step_ms": round(statistics.median(s["ms"] for s in decode), 2) if decode else "",
        "max_prefill_step_ms": max((s["ms"] for s in prefill), default=""),
    }


def run_point(args, out, writer, capacity, batch, input_len, output_len, text="random", tag=""):
    name = f"b{batch}_i{input_len}_o{output_len}" + ("" if text == "random" else f"_{text}") + tag
    row = {"layout": args.layout, "text": text, "batch": batch,
           "input_len": input_len, "output_len": output_len, "tag": tag}
    if capacity and batch * (input_len + output_len) > capacity:
        row["status"] = f"skipped: needs {batch * (input_len + output_len)} > {capacity} KV tokens"
    else:
        warm_start = args.server_log.stat().st_size
        warmup = bench(args, batch, input_len, output_len, batch, text=text)
        if args.set == "stall":  # a first-time compile can fall in the warm-up: keep its steps
            time.sleep(2)
            write_steps(out / f"{name}.warmup.steps.csv", read_steps(args.server_log, warm_start))
        start = args.server_log.stat().st_size
        result = out / f"{name}.json"
        waves = 4 if batch <= 8 else 3
        num_prompts = max(waves * batch, 8)
        # The window analysis/cpu_load.py and analysis/gpm_windows.py average over.
        row["start_epoch"] = round(time.time(), 1)
        run = bench(args, batch, input_len, output_len, num_prompts, result, profile=args.profile, text=text)
        row["end_epoch"] = round(time.time(), 1)
        time.sleep(2)  # let the last iteration lines reach the log
        steps = read_steps(args.server_log, start)
        write_steps(out / f"{name}.steps.csv", steps)
        if args.set == "ttft":
            write_requests(out / f"{name}.requests.csv", args.server_log, start)
        if warmup.returncode or run.returncode or not result.exists():
            (out / f"{name}.err").write_text(warmup.stderr + run.stdout + run.stderr)
            row["status"] = "failed"
        else:
            metrics = json.loads(result.read_text())
            row.update({k: round(metrics[k], 3) for k in SUMMARY_FIELDS if isinstance(metrics.get(k), float)})
            row.update(step_stats(steps, batch))
            # vllm bench exits 0 and writes its result even when requests fail (a server that
            # crashed mid-point gives completed 0 and every metric 0): ok only if all completed.
            row["completed"] = metrics.get("completed")
            complete = metrics.get("completed") == num_prompts and not metrics.get("failed")
            row["status"] = "ok" if complete else f"failed: {metrics.get('completed')} of {num_prompts} requests"
    writer.writerow(row)
    print(f"{name}: {row['status']} tpot={row.get('median_tpot_ms', '-')} ttft={row.get('median_ttft_ms', '-')}",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=["grid", "prefill", "smoke", "trace", "t2", "t4", "t3", "t5", "stall", "ttft", "o1024",
                                        "mixtrace", "all"])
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
        for tag in (["_pass1", "_pass2"] if args.set == "stall" else [""]):
            for batch, input_len, output_len in points(load_matrix(), args.set):
                for text in (["random", "speed"] if args.set in ("t5", "ttft") else ["random"]):
                    run_point(args, args.out, writer, capacity, batch, input_len, output_len, text, tag)
                    f.flush()
    if args.set in ("t3", "mixtrace"):
        probes = T3_PROBES if args.set == "t3" else [16, 64]
        rows = [colocate(args, args.out, b, p, profile=args.profile and args.set == "mixtrace")
                for b in T3_BASE_BATCHES for p in probes]
        with (args.out / "colocate.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
