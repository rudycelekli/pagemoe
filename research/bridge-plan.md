# Can two families share a small expert interface?

Exploratory classification probe, frozen before scoring. Select the first 64 training and
32 test AG News examples per class (four whitespace words, up to 48 characters, 1–12
ordinary tokens in each tokenizer, case-insensitive unique across splits, train first).
No benchmark text in the exported report. Each example restarts attention and RoPE.
Pool non-BOS first routed-layer inputs. Use training rows only for all fitting.

Use 64 whitened Ergo principal components, ridge input/output maps, four most frequent
training top-eight experts per family and one winner in each restricted router per example.
Project back to the 64 coordinates and unit normalize, absorbing Ergo output scale into
the return projection. This cancels a scalar RMS denominator for nonzero rows. Compare
a sigmoid mixture of corrected router scores (temperature 0.25), equal weighting, each
family alone, permuted Kimi input-map pairing (seed 17), separately fitted int8 features,
original hidden states and the shared coordinates alone. All readouts use centered unit
features and the same ridge rule. No validation sweep. Report every test prediction.

Primary question: does the aligned mixture beat **both** projected single-family arms
and the scrambled mixture? Report paired wins and losses and stronger bypass controls.
Secondary: compare centered held-out Kimi reconstruction cosine against mispairing.
Reject numerical folding if the worst per-expert aggregate normalized squared error
exceeds 1e-6 relative to explicit translated computation. Measure packed storage, including
scales, routers and host encoder, separately from the required Ergo prefix. Time packed
routing and dispatch for 128 rows after warmup. No claim about generation quality,
end-to-end speed, exact model emulation, generalization across tasks or entire checkpoints.
