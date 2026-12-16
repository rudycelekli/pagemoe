# Shared-expert follow-up on known inputs

The first study found less traffic but higher elapsed time with compression than a raw cache. Test two modifications on another runner. Expand cache hits directly into the final tile, decoding two offsets per byte. Shift only requested rows when expanding BF16 misses to FP32. Leave the other rows zero-filled.

Retain the [initial protocol](ergo-residency-plan.md) with the following eight arms. Compare ordinary dense reads, raw and compressed caches alone, 128 reads per tile alone, unlimited runs alone, the previous combined setting of 16 reads with compression, and 128 reads with either raw or compressed caching. Hold both cache payload budgets at 64 MiB. Check all output bits against dense on this host.

**Primary comparison** is compressed versus raw at 128 reads. Require fewer requested bytes and less time both over the warm repeats (median) and including fill (sum) for individual prompts. Report joint input results separately. Compare both to the uncached wide reader. Do not attribute differences across runs to code changes because the machines can differ. These are development prompts. No new model or laptop claims.
