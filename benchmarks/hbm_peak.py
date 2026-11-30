"""Achievable HBM bandwidth on one GPU: the roofline's bandwidth ceiling (test "sum",
analysis/repeat_stats.py) and the reference for GPM DRAM activity.

Runs a copy (read + write) and a sum (read only) over 4 GiB, each for about
5 s so that 1 s GPM samples cover it, and prints one JSON line per test with
its bandwidth and time window (epoch seconds) for analysis/gpm_windows.py.
"""

import json
import time

import torch

SIZE = 4 * 2**30


def measure(name, op, bytes_per_call, seconds=5.0):
    for _ in range(3):
        op()
    torch.cuda.synchronize()
    start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start = time.time()
    start_event.record()
    calls = 0
    while time.time() - start < seconds:
        op()
        calls += 1
    end_event.record()
    torch.cuda.synchronize()
    elapsed = start_event.elapsed_time(end_event) / 1e3
    print(json.dumps({"test": name, "gb_per_s": round(calls * bytes_per_call / elapsed / 1e9, 1),
                      "start_epoch": start, "end_epoch": time.time(),
                      "gpu": torch.cuda.get_device_name()}), flush=True)


def main():
    x = torch.empty(SIZE, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    f = x.view(torch.float32)
    measure("copy", lambda: y.copy_(x), 2 * SIZE)
    time.sleep(2)  # an idle gap separates the two windows in the GPM trace
    measure("sum", lambda: f.sum(), SIZE)


if __name__ == "__main__":
    main()
