Runs kept out of results/sweeps/ so the analysis scripts cannot pick them up.

- 4847952-TEP8-2x4, 4847955-TP8-2x4: preliminary decode runs on kh[026,028]; kh026
  slows large transfers (see EXCLUDED_NODES in analysis/aggregate_runs.py). They have
  no env.txt, so aggregate_runs.py could not exclude them by node.
- 4847953-TP4xPP2-2x4, 4847954-TP2xPP4-2x4: pipeline layouts, failed at model load.
- 4997249-TP8-2x4-nsys: first nsys test, failed at startup (CC=nvc from the nvhpc
  module broke FlashInfer's JIT build). No measurements.
- 4997786-TP8-2x4-nsys: second nsys test. The server and the four trace points ran
  (vLLM started and stopped its CUDA profiler on every worker), but nsys never saw a
  capture range and wrote no report. The same nsys flags work on a toy program in the
  same image, also from a spawned child, so the cause is vLLM's process tree.
- 5046411-14: T7 serve runs lost to the home quota (5046411 failed writing its log, 5046412-14 cancelled); resubmitted.
- 5046930: NCCL_ALGO=Tree applies to all-gather too, NCCL invalid usage; rerun with allreduce:tree.
