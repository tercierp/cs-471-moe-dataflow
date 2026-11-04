# Run vLLM's NCCL setup without loading a model: Gloo group, communicator,
# warm-up all_reduce, then a 4 MB all_reduce. A rank that hangs dumps its stack.
import faulthandler
import os
import time

import torch
import torch.distributed as dist
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

rank = int(os.environ["SLURM_PROCID"])
world_size = int(os.environ["SLURM_NTASKS"])
device = int(os.environ["SLURM_LOCALID"])
init_method = f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}"
hang_after_s = int(os.environ.get("PROBE_HANG_AFTER_S", 90))

dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
faulthandler.dump_traceback_later(hang_after_s, exit=True)

start = time.monotonic()
comm = PyNcclCommunicator(dist.group.WORLD, device=device)
print(f"rank {rank}: warm-up ok after {time.monotonic() - start:.1f}s", flush=True)

data = torch.ones(1 << 20, dtype=torch.float32, device=f"cuda:{device}")
result = comm.all_reduce(data)
torch.cuda.current_stream().synchronize()
assert result[0].item() == world_size
print(f"rank {rank}: 4 MB all_reduce ok after {time.monotonic() - start:.1f}s", flush=True)

dist.barrier()
faulthandler.cancel_dump_traceback_later()
