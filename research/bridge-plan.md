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

## Separate follow-up with a host bypass

Freeze a second, disjoint evaluation before dispatch. Preserve the first 64 training
items per class. Skip the first 32 accepted test items per class, retaining the next
64. The training split fits all unsupervised maps as before. Fit three separate
ridge heads on the original Ergo state, packed Ergo branch and packed Kimi branch.
Use four folds of training labels (seed 71) to choose convex weights in steps of
0.05 by squared error on held-out readout scores. A zero coefficient turns off
that branch. Compare with each arm, equal score mixing and original Kimi states.
Require exact local save/reload equivalence and agreement with the scores computed
from separate branch features to float tolerance. Report every weight, including
zeroes. Primary gate is strictly higher accuracy than each constituent and the
native Kimi state classifier. Report disagreements even if the gate fails.
The archive stays local, and contains derived model data subject to upstream terms.

Before running this follow-up, the first study revealed that expert 50 won
128/128 translated Kimi assignments (127/128 even on the original Kimi input).
Keep the original study intact. For the new split only, replace the four selected
Kimi router biases with the negative mean sigmoid score per expert on translated
training examples. This tests whether deviations from each expert's usual score
enable routing. Use the same offsets for the restricted native routing diagnostic.
The host bypass and this change are jointly evaluated, so a change across splits
cannot be attributed to either intervention alone.

## Margin experiment

After the bank study found 33 translated Kimi successes on host failures,
test a conditional call policy on 512 further examples, accepted test items
97 through 224 in each class. Reuse the training split and calibration. Freeze
a threshold at the median top-two host score gap across the four training
readout folds. Only for cases at or below this threshold, run both packed
branches and average the three scores equally. Keep the host otherwise.
Compare with host alone, calling everyone, removing Kimi at the same threshold,
shuffling the call mask with seed 173, each packed branch, fitted weights
and original Kimi features. Require exact agreement of conditional decisions
with the corresponding all-branches or host predictions. Measure 12 warm
rotating-order batches of 512 after the host prefix. The budget experiment
passes only with higher accuracy than host and removing Kimi, at least the
accuracy of always mixing, fewer branch calls and lower median batch time
than always mixing. Separately report the strongest single path. This is
exploratory, evaluated once on an additional slice of the same dataset.
