# Cross-expert compression · protocol 1

Freeze before the first hosted run. Goal: reduce transfer at the first routed
layer of the pinned [Ergo checkpoint](https://huggingface.co/Amazon-FMR/Ergo).
No full-model or language-quality inference from this test.

Fit separate up and down byte histograms on experts 3, 77, 95 and 117.
Calibrate on every compiler and Python prefix position from the public suite,
including their own start tokens. At evaluation, use the final positions of
math, Spanish and story. Exclude the four training experts from evaluation
and require the same top eight routes as the recorded suite. These workloads
are held out from fitting but have appeared in earlier experiments.

One page pairs 32 rows of the up projection with the corresponding 32 columns
of the down projection. Each page contains two sets of 262,144 weights and
the original E8M0 scales. Report encoded bytes including page headers and
decoder tables. Exclude the common tensor layout, outer file system, network
framing, unchanged output norms and scratch memory. No training data shipped.

* Exact path. Share four byte rANS tables (4 × 256 uint16) across experts.
  Keep raw streams where compression would expand a page component. Charge
  16 bytes of length fields per page. Compare against per-expert tables and
  independent Zstandard level 3 frames per page. Require original packed bytes
  and identical browser FP64 accumulator bits on every probe. Require positive
  total savings before reporting compression. Compare timing separately.
* Lossy path. Share two sets of pair dictionaries (16 + 64 bytes each)
  learned by weighted medoids. Each input byte is a pair of MXFP4 codes.
  For each page allocate 2, 3 or 4 bits per weight in each direction.
  Four keeps the original. Minimize the sum of page output squared errors
  after squared ReLU using calibration rows. The DP ignores cancellation
  between different pages. Budget is six bits per up/down pair, plus scales
  and a one-byte page header. Force all fixed splits and a half-rotation
  of the chosen assignments through the same decoder. Charge the same
  complete dictionary bundle to each arm.
* Primary endpoint. Compare the normalized, gate-weighted sum of all eight
  routed experts to the original in each case, excluding shared expert and
  residual. Require adaptive NMSE lower than the strongest fixed split on
  every prompt to recommend the allocator. Report any losses. Inspect raw
  expert errors and rotated allocations separately. No quality equivalence
  claim unless exact. Fixed arms have equal transfer size in this format.
* Run original, exact and lossy page computation in headless Chrome. Compare
  original expert outputs against an independent NumPy reference within 1e-7
  relative squared error. Single-pass local computation timings exclude
  transfer, conversion, calibration, routing and normalization. Do not infer
  end-to-end generation speed. Publish metrics, IDs and hashes only.
