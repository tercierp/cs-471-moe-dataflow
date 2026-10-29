"""Estimate whether each (layout, batch, context) point of the sweep fits in HBM.

Assumptions: weights split evenly over GPUs; MLA latent cache in BF16 (Hopper),
replicated on every TP rank; KDA state in FP32, heads split over TP ranks;
pipeline stages split layers evenly. The real pool is measured at boot.
"""

GB = 1e9
HBM_PER_GPU = 95830 * 2**20  # Kuma H100, nvidia-smi memory.total
GPU_MEM_UTIL = 0.90
OVERHEAD = 5 * GB  # activations, CUDA graphs, NCCL buffers

# GLM-5.3-Flash (config.json): 45 layers = 34 KDA + 11 sparse MLA, FP8 weights.
WEIGHTS = 328.3 * GB
MLA_LAYERS, KV_LORA_RANK = 11, 512  # qk_rope_head_dim = 0
INDEXER_BYTES, INDEX_KPOOL = 132, 4  # FP8 key + scale, pooled 4x
KDA_LAYERS, KDA_HEADS, KDA_HEAD_DIM = 34, 64, 128

LAYOUTS = {"TP8": (8, 1), "TEP8": (8, 1), "TP4xPP2": (4, 2), "TP2xPP4": (2, 4)}
BATCHES = [1, 8, 32, 128]
CONTEXTS = [(512, 128), (512, 1024), (4096, 128), (4096, 1024), (32768, 128), (32768, 1024)]


def main(gpus=8):
    budget = HBM_PER_GPU * GPU_MEM_UTIL - WEIGHTS / gpus - OVERHEAD
    print(f"{gpus} GPUs: {WEIGHTS / gpus / GB:.1f} GB weights and {budget / GB:.1f} GB cache budget per GPU")
    for name, (tp, pp) in LAYOUTS.items():
        per_token = MLA_LAYERS / pp * (KV_LORA_RANK * 2 + INDEXER_BYTES / INDEX_KPOOL)
        per_request = KDA_LAYERS / pp * KDA_HEADS / tp * KDA_HEAD_DIM**2 * 4
        print(f"\n{name}: {per_token / 1e3:.1f} KB/token, {per_request / 1e6:.1f} MB/request per GPU")
        print("  batch " + "".join(f"{i}+{o}".rjust(12) for i, o in CONTEXTS))
        for b in BATCHES:
            cells = []
            for i, o in CONTEXTS:
                need = b * (i + o) * per_token + b * per_request
                cells.append(f"{'ok' if need <= budget else 'NO'} {need / GB:5.1f}".rjust(12))
            print(f"  {b:>5} " + "".join(cells))


if __name__ == "__main__":
    main()
