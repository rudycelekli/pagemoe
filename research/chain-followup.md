# Three-block prefill · SIMD follow-up

A local synthetic loop with no literal exceptions showed much cheaper
BF16 restoration when looking up sixteen exponent codes in parallel.
A separate end-to-end synthetic self-test on a loaded Mac was slower.
Freeze this comparison while the pilot is running. Keep the original
[plan](chain-plan.md) for parity, memory, layer coverage and timing.

Use the first five positions of the public Python example in pagemoe.suite
and train example in research.fleet_trial. These prefixes have not been
used in the three-block study. They are public regression cases, not a
protected holdout. Compare queued compact, queued shared scales, fully
packed, and fully packed with only the BF16 unpacker replaced by SIMD.
Both passes, rotated and reversed per host. Preserve the full setup cost
of the bank including all controls. Report losses. Promote SIMD for speed
only if it beats **all three** controls on both hosts for both prefixes by
mean wall time, uses identical bytes to fully packed, and meets parity and
memory gates. Do not claim cross-expert scale sharing outperforms fitting
one table per expert unless the byte accounting supports this separately.
