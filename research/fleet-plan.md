# One shared Ergo bank · protocol 1

Freeze before hosted collection. Development used expert 40 and a synthetic
three-expert trace with 40, 51 and 148. We test the mixture of the eight
selected experts, excluding the always-on expert and the residual branch.

* Use all positions of two previously unmeasured public sequences, including
  BOS. “Write a Python function to merge two sorted lists without changing
  either input.” (merge, 15 positions) and “The night train stopped beside
  a lighthouse. Nobody in the carriage recognized the station.” (train, 17).
  Token IDs in fleet_trial.py use the [pinned tokenizer](compact-plan.md).
  Obtain real gate scores, hidden inputs and routes from the first routed
  layer after the dense block. Log only IDs, hashes, errors and measurements.
* Reuse one browser worker and one Wasm instance per method and pass, capped
  at 3 MiB across the whole bank. Use the same compact, checked files, four
  half-MiB slots, one-block demand lookahead and paired arithmetic throughout.
  Scale vectors count in file reads. The cap excludes JS, file caches,
  verification copies, preparation and reference calculations.
* Token runs one position with LRU. Online adds learned retention and one
  speculative block at each eligible boundary. Group shares a verified block
  across up to four known positions with LRU. Retain adds history-based
  admission. Predict also speculates across tiles, using only submitted tiles.
  Charge every wasted read. No future route supplied before prediction.
* Require each combined vector to equal the uncompressed browser result at
  every FP64 coordinate, and relative squared error at most 1e-7 per position
  against a separate NumPy computation. Preserve ascending expert order.
* Run forward and reversed method orders with different starts per sequence.
  Each run resets workers and predictor, retaining prepared files. Include
  worker and module startup, opening files, input dispatch, prediction,
  verification, eviction, compute, normalization, mixing and result transfer.
  Time through first delivered vector and complete sequence separately.
  Record preparation separately. Never call these timings text generation.
* Primary speed comparison is median total Predict vs Token per prompt.
  Require exactness, cap adherence, fewer bytes and faster totals on both.
  Claim a separate benefit from learning only if Predict beats Group on
  both totals and bytes. Compare Retain to Group, Predict to Retain and
  Online to Token. Report every loss, wasted bytes and first-output effects.
  No absolute timing comparisons between machines.
