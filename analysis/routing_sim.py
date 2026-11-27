"""TEP8 imbalance under uniformly random routing, to compare with the measured one.

    python analysis/routing_sim.py

Each token picks 8 distinct experts of 288 uniformly at random. TEP8 places experts in
contiguous blocks of 36 per GPU. For a step of `batch` tokens this prints, as a ratio
of the busiest GPU over the mean:

    distinct experts   the busiest GPU's distinct active experts over the mean, defined as
                       in analysis/router_stats.py (ep_imbalance): mean busiest over mean
                       distinct / 8. These are the expert weights each GPU reads.
    token load         the busiest GPU's routed tokens over the mean, the load vLLM's
                       expert load balancer (EPLB) balances and logs.

Both measures coincide at batch 1, where a step's 8 choices are all distinct, and drift
apart as tokens share experts. Also prints the distinct experts per layer a step of
uniformly random routing activates, against which the router logs can be compared.
"""

import random
import statistics

EXPERTS, TOP_K, GPUS = 288, 8, 8
PER_GPU = EXPERTS // GPUS
SAMPLES = {1: 20000, 8: 20000, 32: 5000, 128: 2000}


def simulate(batch, samples, rng):
    distinct, busiest, load_ratio = [], [], []
    for _ in range(samples):
        load = [0] * GPUS
        active = set()
        for _ in range(batch):
            for expert in rng.sample(range(EXPERTS), TOP_K):
                load[expert // PER_GPU] += 1
                active.add(expert)
        per_gpu = [0] * GPUS
        for expert in active:
            per_gpu[expert // PER_GPU] += 1
        distinct.append(len(active))
        busiest.append(max(per_gpu))
        load_ratio.append(max(load) / (batch * TOP_K / GPUS))
    return {"distinct": statistics.mean(distinct),
            "distinct_imbalance": statistics.mean(busiest) / (statistics.mean(distinct) / GPUS),
            "load_imbalance": statistics.mean(load_ratio)}


def main():
    rng = random.Random(0)
    print("batch  distinct experts  imbalance (distinct experts)  imbalance (token load)")
    for batch, samples in SAMPLES.items():
        r = simulate(batch, samples, rng)
        print(f"{batch:>5}  {r['distinct']:>16.1f}  {r['distinct_imbalance']:>28.2f}  {r['load_imbalance']:>22.2f}")


if __name__ == "__main__":
    main()
