Runs kept out of results/sweeps/ and results/nccl/ so the analysis scripts cannot pick them up.

- 4847952-TEP8-2x4, 4847955-TP8-2x4: preliminary decode runs on kh[026,028]; kh026
  slows large transfers (EXCLUDED_NODES in analysis/run_filter.py). They have no
  env.txt, so the analysis could not exclude them by node.
- 4847579-4x2: NCCL baseline on kh[023,024,026,028], 2.8x slower than the other 4x2
  baselines.
- 4847953-TP4xPP2-2x4, 4847954-TP2xPP4-2x4: pipeline layouts, failed at model load.
