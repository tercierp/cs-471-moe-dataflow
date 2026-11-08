"""vLLM plugin: record how many tokens each expert receives, per pass and MoE layer.

Enabled by MOE_ROUTER_LOG_DIR, which slurm/serve.sbatch sets for ROUTER_LOG=1.
The entry point in moe_router_log-0.1.dist-info makes vLLM load this in every
process once this directory is on PYTHONPATH; the image stays untouched.

Python hooks do not run inside CUDA graphs or torch.compile, so the server must
be eager (compilation mode NONE). That makes the run's timings meaningless:
use it for routing only.

The hook applies the model's own gate to the input of each Glm5NextMoE and redoes
vLLM's selection (sigmoid, plus the score bias, then top-k), so it does not
depend on which MoE kernel the backend picked. Under TP and TEP every rank holds
every token and routes identically, so only TP rank 0 writes.

Output in MOE_ROUTER_LOG_DIR:
    meta.json          number of experts and the record layout
    router-pp<k>.bin   one record per pass, MoE layer and pipeline stage k

Layers are numbered in execution order, so ordinal 0 is the first MoE layer
(model layer 3 for GLM-5.3-Flash, whose first 3 layers are dense).
"""

import json
import os
import struct
import time
from pathlib import Path

TOP_K = 8  # GLM-5.3-Flash config.json: num_experts_per_tok
HEADER = struct.Struct("<dQHI")  # epoch seconds, pass, MoE layer ordinal, tokens; then one uint16 per expert


class RouterLog:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.file = None
        self.disabled = False
        self.ordinals = {}
        self.pass_index = 0
        self.last_ordinal = -1

    def open(self, n_experts):
        from vllm.distributed.parallel_state import get_pp_group, get_tp_group

        if get_tp_group().rank_in_group != 0:
            self.disabled = True
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "meta.json").write_text(json.dumps(
            {"n_experts": n_experts, "top_k": TOP_K, "header": HEADER.format, "counts": "uint16 little-endian"}))
        # Unbuffered: the server is killed at the end of the job, so nothing may wait in a buffer.
        self.file = open(self.directory / f"router-pp{get_pp_group().rank_in_group}.bin", "ab", buffering=0)

    def __call__(self, module, args):
        if self.disabled or type(module).__name__ != "Glm5NextMoE" or not args or args[0].shape[0] == 0:
            return
        import torch

        hidden_states = args[0]
        output = module.gate(hidden_states)
        logits = output[0] if isinstance(output, tuple) else output
        if self.file is None:
            self.open(logits.shape[-1])
            if self.disabled:
                return

        scores = logits.sigmoid()
        bias = module.gate.e_score_correction_bias
        if bias is not None:
            scores = scores + bias
        chosen = torch.topk(scores, k=TOP_K, dim=-1)[1].flatten()
        counts = torch.bincount(chosen, minlength=logits.shape[-1]).to(torch.uint16)

        # Execution order gives the layer; revisiting a layer means a new pass.
        ordinal = self.ordinals.setdefault(id(module), len(self.ordinals))
        if ordinal <= self.last_ordinal:
            self.pass_index += 1
        self.last_ordinal = ordinal
        self.file.write(HEADER.pack(time.time(), self.pass_index, ordinal, hidden_states.shape[0])
                        + counts.cpu().numpy().tobytes())


def register():
    directory = os.environ.get("MOE_ROUTER_LOG_DIR")
    if directory:
        from torch.nn.modules.module import register_module_forward_pre_hook

        register_module_forward_pre_hook(RouterLog(directory))
