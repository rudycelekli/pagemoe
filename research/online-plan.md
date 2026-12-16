# Live input experiment

Freeze before dispatch. Run the complete literal text in online_trial.PANEL
with BOS, without padding or truncation. Use the pinned Amazon Ergo original
MXFP4 tensors and tokenizer. One new short English input through 32 blocks,
one Python and one French input through five each. These are public
engineering tests, not a protected generalization benchmark.

Start both states independently at embeddings. At every block require exact
ordered top eight IDs and identical SHA-256 digests for every FP32 output
row. Both sides use the same math except for materialization. Compare full
BF16 expansion of shared down against expanding the exact live row union
when below half density. Preserve shape and reduction order. Compare ordered
original MXFP4 down against on-demand transposition for shared callers and
admission on repeated misses for single callers. Alternate timing order by
block and expert. Keep a 64 MiB transformed weight budget, 4 MiB per expert.
Charge all on-demand conversion. One paired pass per job. Report elapsed
paired wall time separately from isolated down operations. Count requested
bytes with retries. No claim of reduced source traffic or end-to-end speed
from sparse expansion. A joint speed win requires lower total measured time
across both kinds of down projection on each case. Record all losses.
The test stops before final normalization, vocabulary projection and sampling.
