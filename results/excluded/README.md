Runs kept out of results/sweeps/ so the analysis scripts cannot pick them up.

- 4847952-TEP8-2x4, 4847955-TP8-2x4: preliminary decode runs on kh[026,028]; kh026
  slows large transfers (see EXCLUDED_NODES in analysis/aggregate_runs.py). They have
  no env.txt, so aggregate_runs.py could not exclude them by node.
- 4847953-TP4xPP2-2x4, 4847954-TP2xPP4-2x4: pipeline layouts, failed at model load.
