"""CPU load on this node, 1 s samples, until killed (PLAN item 2).

    python3 benchmarks/cpu_sample.py <out dir>

Started on every node by serve.sbatch (CPU_LOG=1, during the sweep) and ar_probe.sbatch.
Writes, with <host> the short hostname:

    cpu-<host>.csv      epoch, cores, busy50, busy90, busy, ours: the node's cores, how many
                        were over 50% and over 90% busy, and the busy time of the node and of
                        our own processes, in cores
    threads-<host>.csv  epoch, pid, tid, name, cores, cpu: our threads that used at least 0.2
                        of a core, the busiest 32 per sample, and the core each last ran on.
                        Busy loops (bash) count in "ours" but get no rows.
    procs-<host>.csv    pid, name, allowed, cmdline: each of our processes once, with the cores
                        it may run on (its Slurm step's cpuset)

Standard library only and Python 3.6+, so it runs on the host, outside the container.
"""

import csv
import os
import socket
import sys
import time

MIN_CORES = 0.2
TOP = 32
TICK = os.sysconf("SC_CLK_TCK")


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:   # the process or thread ended
        return None


def core_times():
    """{core: (busy ticks, total ticks)} from /proc/stat."""
    out = {}
    for line in read("/proc/stat").splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            name, *v = line.split()
            v = [int(x) for x in v]
            out[name] = (sum(v) - v[3] - v[4], sum(v))   # idle and iowait are fields 4 and 5
    return out


def our_threads(uid):
    """{(pid, tid): (name, ticks, last core)} for every thread of our processes."""
    out = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.stat("/proc/" + pid).st_uid != uid:
                continue
            tids = os.listdir("/proc/%s/task" % pid)
        except OSError:
            continue
        for tid in tids:
            stat = read("/proc/%s/task/%s/stat" % (pid, tid))
            if not stat:
                continue
            name = stat[stat.index("(") + 1:stat.rindex(")")]
            rest = stat[stat.rindex(")") + 2:].split()   # rest[i] is field i + 3
            out[(int(pid), int(tid))] = (name, int(rest[11]) + int(rest[12]), int(rest[36]))
    return out


def process_row(pid):
    status = read("/proc/%d/status" % pid) or ""
    allowed = next((l.split(":", 1)[1].strip() for l in status.splitlines()
                    if l.startswith("Cpus_allowed_list")), "")
    cmdline = (read("/proc/%d/cmdline" % pid) or "").replace("\0", " ").strip()[:200]
    return [pid, (read("/proc/%d/comm" % pid) or "").strip(), allowed, cmdline]


def main():
    out = sys.argv[1]
    host = socket.gethostname().split(".")[0]
    uid = os.getuid()
    files = {k: open(os.path.join(out, "%s-%s.csv" % (k, host)), "w", newline="")
             for k in ("cpu", "threads", "procs")}
    writers = {k: csv.writer(f) for k, f in files.items()}
    writers["cpu"].writerow(["epoch", "cores", "busy50", "busy90", "busy", "ours"])
    writers["threads"].writerow(["epoch", "pid", "tid", "name", "cores", "cpu"])
    writers["procs"].writerow(["pid", "name", "allowed", "cmdline"])
    seen = set()

    prev_t, prev_cores, prev_threads = time.time(), core_times(), our_threads(uid)
    while True:
        time.sleep(1)
        now, cores, threads = time.time(), core_times(), our_threads(uid)
        dt = now - prev_t
        fractions = []
        for name, (busy, total) in cores.items():
            if name in prev_cores and total > prev_cores[name][1]:
                fractions.append((busy - prev_cores[name][0]) / (total - prev_cores[name][1]))
        used = []
        for key, (name, ticks, core) in threads.items():
            if key in prev_threads:
                used.append((max(0, ticks - prev_threads[key][1]) / TICK / dt, key, name, core))
        epoch = round(now, 1)
        writers["cpu"].writerow([epoch, len(fractions), sum(f > 0.5 for f in fractions),
                                 sum(f > 0.9 for f in fractions), round(sum(fractions), 2),
                                 round(sum(u[0] for u in used), 2)])
        hot = sorted((u for u in used if u[0] >= MIN_CORES and u[2] != "bash"), reverse=True)[:TOP]
        for c, (pid, tid), name, core in hot:
            writers["threads"].writerow([epoch, pid, tid, name, round(c, 2), core])
        for pid in sorted({pid for pid, _ in threads} - seen):
            writers["procs"].writerow(process_row(pid))
            seen.add(pid)
        for f in files.values():
            f.flush()
        prev_t, prev_cores, prev_threads = now, cores, threads


if __name__ == "__main__":
    main()
