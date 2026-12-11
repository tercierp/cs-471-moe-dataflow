"""T7: does a 64 MiB all-reduce slow down when it alternates with computation, as in a prefill pass?

    srun python3 benchmarks/ar_interleave.py      # one task per GPU, inside the serving image

nccl-tests runs all-reduces back to back. In the server, each of a pass's 91 all-reduces of
8192 x 4096 BF16 follows ~2.6 ms of kernels. Three patterns, 100 all-reduces each, timed with
CUDA events around the all-reduce only:
    back_to_back   all-reduce after all-reduce (nccl-tests' pattern)
    gemm           a BF16 GEMM of ~2.6 ms before each all-reduce (the server's pattern)
    sleep          a GPU spin of the same length before each (busy stream, idle SMs and HBM)
    pynccl_gemm    the gemm pattern through vLLM's own NCCL wrapper (PyNcclCommunicator), as the server
    mem90_gemm     pynccl_gemm with 90% of GPU memory allocated, as vLLM's KV cache does
Rank 0 prints one JSON line per pattern: median and p10/p90 all-reduce time in ms.

    python3 benchmarks/ar_interleave.py --launch task    # one SLURM task per GPU
    python3 benchmarks/ar_interleave.py --launch spawn   # one task per node, one process per GPU

    python3 benchmarks/ar_interleave.py --launch spawn_pinned   # as spawn, each process on its own cores

With --launch, each line also carries the process layout, and a first line
gives the cores each rank may run on. "spawn" starts the GPU processes the way vLLM starts
its workers: one SLURM task per node spawns one process per GPU, which inherit its cores.
"spawn_pinned" then pins process i to the i-th equal share of those cores, as SLURM pins one
task per GPU, before CUDA and NCCL start: if it runs as fast as "task", the shared cores are
the cause of spawn's slower all-reduces.
Without --launch, the output is as before (the T7 probe).
"""

import argparse
import itertools
import json
import os
import socket
import statistics

import torch
import torch.distributed as dist

TOKENS, HIDDEN, ITERS, WARMUP = 8192, 4096, 100, 10


def cores(cpus):
    """CPU ids as ranges, e.g. 0-15,32-47."""
    ranges = []
    for _, run in itertools.groupby(enumerate(sorted(cpus)), lambda p: p[1] - p[0]):
        run = [c for _, c in run]
        ranges.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(ranges)


def probe(rank, world, local, launch=None):
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local))
    if launch:
        where = [None] * world
        dist.all_gather_object(where, f"{socket.gethostname()}:{cores(os.sched_getaffinity(0))}")
        if rank == 0:
            print(json.dumps({"launch": launch, "cores": dict(enumerate(where))}), flush=True)
    x = torch.randn(TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(HIDDEN, 6144, device="cuda", dtype=torch.bfloat16)

    # GEMM length: about 2.6 ms, the compute between two all-reduces of an 8192-token pass.
    for _ in range(5):
        a @ w
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(20):
        a @ w
    e.record()
    torch.cuda.synchronize()
    gemm_ms = s.elapsed_time(e) / 20
    reps = max(1, round(2.6 / gemm_ms))
    # torch.cuda._sleep spins for a number of clock cycles: calibrate to the same length.
    s.record()
    torch.cuda._sleep(10_000_000)
    e.record()
    torch.cuda.synchronize()
    cycles = int(10_000_000 * gemm_ms * reps / s.elapsed_time(e))

    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    pynccl = PyNcclCommunicator(dist.new_group(backend="gloo"), device=torch.device("cuda", local))
    out = torch.empty_like(x)

    def run(pattern):
        times = []
        for i in range(WARMUP + ITERS):
            if pattern in ("gemm", "pynccl_gemm", "mem90_gemm"):
                for _ in range(reps):
                    a @ w
            elif pattern == "sleep":
                torch.cuda._sleep(cycles)
            st, en = torch.cuda.Event(True), torch.cuda.Event(True)
            st.record()
            if pattern.startswith(("pynccl", "mem90")):
                pynccl.all_reduce(x, out_tensor=out)
            else:
                dist.all_reduce(x)
            en.record()
            if i >= WARMUP:
                times.append((st, en))
        torch.cuda.synchronize()
        # The all-reduce on a rank also waits for slower ranks: the minimum over ranks of
        # each iteration's time is its transfer, as in analysis/trace_breakdown.py. Each rank
        # keeps its times in iteration order, so the minimum is taken per iteration (sorting
        # first would give the minimum of each rank's k-th fastest, an overestimate).
        t = torch.tensor([st.elapsed_time(en) for st, en in times], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        ms = sorted(t.tolist())
        if rank == 0:
            line = {"pattern": pattern, "world": world, "nodes": int(os.environ["SLURM_NNODES"]),
                    "min_over_ranks": "per_iteration",
                    "gap_ms": round(gemm_ms * reps, 2) if pattern != "back_to_back" else 0,
                    "median_ms": round(statistics.median(ms), 3),
                    "p10_ms": round(ms[len(ms) // 10], 3), "p90_ms": round(ms[9 * len(ms) // 10], 3)}
            if launch:
                line["launch"] = launch
            print(json.dumps(line), flush=True)

    for pattern in ["back_to_back", "gemm", "sleep", "pynccl_gemm"]:
        run(pattern)
    free, total = torch.cuda.mem_get_info()
    ballast = torch.empty(int(free - 0.10 * total), dtype=torch.uint8, device="cuda")
    run("mem90_gemm")
    del ballast
    run("back_to_back")
    dist.destroy_process_group()


def spawned(i, launch):
    """GPU process i of this node: ranks are numbered by node, as SLURM numbers tasks."""
    n = torch.cuda.device_count()
    if launch == "spawn_pinned":
        # Before CUDA and NCCL start, so that NCCL's threads inherit the share.
        cpus = sorted(os.sched_getaffinity(0))
        share = len(cpus) // n
        os.sched_setaffinity(0, cpus[i * share:(i + 1) * share])
    probe(int(os.environ["SLURM_NODEID"]) * n + i, int(os.environ["SLURM_NNODES"]) * n, i, launch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch", choices=["task", "spawn", "spawn_pinned"])
    args = parser.parse_args()
    if args.launch in ("spawn", "spawn_pinned"):
        torch.multiprocessing.spawn(spawned, args=(args.launch,), nprocs=torch.cuda.device_count())
    else:
        probe(int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"]),
              int(os.environ["SLURM_LOCALID"]) % torch.cuda.device_count(), args.launch)


if __name__ == "__main__":
    main()
