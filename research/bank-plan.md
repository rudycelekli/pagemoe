# Follow-up 2 · scale ranks and column tables

Indexed Zstandard won all three prior positions. A development inspection
of expert 40 found that individual down pairs had very different symbol
frequencies and that subtracting a row center concentrated up scales.
Use the [previous endpoints and controls](select-plan.md) on two tokens
before the original test position. The same prompts are reused so this
is an exploratory follow-up. Disclose training overlap.

Replace the earlier 16 absolute scale tables by 16 within-row rank bins.
Use the midpoint of the empirical CDF of a block's exponent across that
neuron. Derive the bin from exact scales at decode time. Code the scales
as modular differences from each row's rounded mean. Train 16 down tables
by grouping column pairs from the four calibration experts by half-bit
entropy intervals. Select the minimum cross-entropy table per test pair
and send the four-bit index. Use 16-bit rANS frequencies in both directions.
Charge an extra 40 bytes per page and all 34 tables. Compare exact storage,
cold logical reads against indexed Zstandard, output bits and CPU time.
Require all pages round-trip and all three prompts beat the comparator
on bytes to pass the primary read criterion.
