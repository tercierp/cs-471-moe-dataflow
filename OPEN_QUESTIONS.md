# Open questions

What the final-report draft (`submisisons/final_report_draft.tex`) still leaves undecided,
as of Nov 30, 2026: two decisions on how to report numbers already saved. No runs needed.
Once one is made, fill the draft's `\pending` markers it concerns.

## Undecided

### 1. H2's criterion: what counts as faster

- The proposal falsifies H2 if one layout gives both the lowest TTFT and the lowest TPOT
  at every tested point. The final T4 runs (5 per point) were analysed before a rule was
  set; the report has to say so.
- What they show, with all ranges apart:
  - TP8: 6-9% more throughput at batch 1 and 8 with 512-token inputs, 6-11% shorter decode
    steps in every cell where it leads; TPOT lower in 9 cells.
  - TEP8: TTFT 1-3% shorter at batch 1 with 4K-32K inputs (5 of 6 cells), TPOT 2-3% shorter
    in 3 large-batch cells, throughput 1.4% higher in 2 cells on 2x4.
  - On 4x2, 8 of 11 throughput cells overlap; one slow TP8 run widens TP8's ranges there.
- Proposed rule, per metric (TTFT, TPOT) and cell:
  - a layout is faster if the two layouts' ranges are apart;
  - the two are equivalent if their medians are within a margin (e.g. 3%);
  - otherwise the cell is "not resolved", not a tie.
- With "ranges apart" alone, H2 holds (TEP8 wins TTFT where TP8 wins TPOT). With a 3%
  margin, most of TEP8's leads count as equivalent. TTFT is compared at batch 1 only
  (above it, TTFT includes queueing).

### 2. Eq. 1's compute/memory split and H1's criteria

- Eq. 1 has separate $t_\text{comp}$ and $t_\text{HBM}$, but the draft counts every compute
  kernel in $t_\text{comp}$. Only the roofline says which kernel families are compute- or
  memory-bound. The proposal's Eq. 1 also had $t_\text{intra}$, $t_\text{inter}$ and
  $t_\text{CPU}$; the draft's has $t_\text{comm}$, $t_\text{wait}$ and $t_\text{idle}$.
- Either report the split (each family's time, labelled by the roofline) or say in the
  Methodology that Eq. 1 changed, and why.
- H1's verdict is one paragraph. The proposal falsifies H1 if any of these hold; report
  each one:
  1. expert kernels are compute-bound already at 512-token passes;
  2. batch-1 decode attains more than half of peak HBM bandwidth;
  3. a short prompt barely changes the experts read or the decode step latency.
