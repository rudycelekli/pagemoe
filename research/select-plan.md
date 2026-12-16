# Follow-up · exact adaptive reads

The first study found that Zstandard beat the shared unconditioned byte model.
Freeze a follow-up on different positions of the same public prompts, one
token earlier. These positions are correlated with the first study. Test
every routed expert and disclose overlap with training IDs 3, 77, 95, 117.

Retain an exact archive of each expert. Use four-bit codes for live pairs
and zero payload for pairs that provably contribute zero to this request.
Encode up and down pairs with independent shared byte distributions
conditioned on the low four bits of the available E8M0 scale. Pool contexts
with fewer than 4096 samples. Charge 34 × 512 bytes of decoder tables per
cold route set and 512 bytes of offsets per expert. Segment each page into
19 streams, charging all 76 index bytes. Read every up code and scale, then
only the down scale and column pair streams needed after squared ReLU.
Keep the addition order. Reject any browser output bit difference or
independent FP32 reference relative squared error above 1e-7.

Compare bytes with no compression at identical pair granularity and with
independently compressed Zstandard level 3 streams at identical granularity,
including raw fallback and the same indexes. Report total stored bytes and
per-request logical bytes separately. Primary endpoint is fewer total
requested bytes than indexed Zstandard on each of the three cold probes,
including decoder tables. In-memory timings exclude calibration, conversion,
fetch, storage alignment, and range requests. This is not a speed claim.
