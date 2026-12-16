# Dead output columns · protocol 1

Test on the pinned Amazon Ergo MXFP4 projections. Development inspected layer
1 experts 40, 191 and 34. Layer 2 experts 11 and 173 also serve as an
integration smoke test. Include these in the totals and report sensitivity
excluding development data. Freeze before hosted measurement.

* Use the final positions of three new sequences after BOS. Tokenize
  “Implement a queue with two stacks in Python.”, “A violinist found a train
  ticket under the door.” and “¿Por qué cambia el color del cielo al atardecer?”
  with tokenizer.json SHA-256
  c93b11a3d64e1cd925d2264178fce1741f31bf44d20ee1f2259ea2bdd01f8282.
  Evaluate every routed expert in layer 1. No routing or activation prediction.
* Separately use one deterministic synthetic probe on experts 11 and 173 in
  16 fixed deeper layers from 2 through 63. Do not pool these with prompt
  activations or assume either expert is representative of a layer.
* For every column, inspect all 8192 outputs. Only if every code is positive
  or negative zero may its upstream neuron be dropped. Keep the original scale
  groups and FP64 summation order. Check the count and layout size in Python.
  Require identical FP64 output bits to the browser reference for every run,
  and at most 1e-7 relative squared error of that reference versus NumPy.
* Compare four single-thread Wasm paths using the same up kernel. Raw skips
  inactive activations. Column reorders down weights only. Prune also removes
  disconnected neurons. Compact also uses per-column zero bitmaps where
  cheaper. All layout bytes, scales and headers count. This is a sequential
  execution format. The original archive remains the source of truth.
* Measure conversion and copy into Wasm, then first projection separately.
  Time four warm rotations after first use per input. Rotate starting mode
  by expert. Include input checks, copies, computation and output copy.
  Exclude downloading, input extraction, module compilation and validation
  against the reference from warm time. JS reference is an untuned single
  pass. Primary comparison is the median warm compact versus raw Wasm per
  call. Report per-prompt sum of medians, paired ratio distribution,
  preparation-inclusive first use per distinct expert, and every loss.
  Recommend warm execution only for groups with all outputs exact and
  lower compact sums for each prompt. No full-model speed or quality claim.
