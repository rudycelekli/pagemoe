# Late scale and paired decoding · protocol 2

Protocol 1 won on all routed calls but lost on the separate depth aggregate.
Can we reduce decode work even where almost all neurons survive? Keep the
[original protocol](compact-plan.md) for parity, precision, timing boundaries,
prompts, exclusions and group reporting. Freeze these changes before collection.

* Use a single Rust Wasm build with SIMD enabled. Measure original raw, raw
  with late scale, compact, compact with late scale, and compact with late
  scale plus paired lookup on dense columns. Rotate five warm passes per
  arm after first use. Rebuild each layout independently for setup.
* Repeat the routed and depth panels as development comparisons. Compare on
  the same machine within each job. Do not compare absolute times across jobs.
* For the new primary panel take layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39,
  43, 47, 51, 55, 59 and 62, experts 63 and 204 each, with one new synthetic
  input from NumPy default_rng(43128). No data-dependent exclusions.
* Primary success requires exact outputs everywhere and a lower sum of warm
  medians for paired than **each** raw control and the original compact
  implementation on the new panel. Report all individual losses. Also compare
  paired with late scale alone to isolate the effect of the pair table.
  Report first-use costs independently. No claim about generation or routing
  outside the first routed layer.
