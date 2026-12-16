# Scale switches · protocol 1

Question: at exactly 16 metadata bits per 64 weights, does storing eight local
gain decisions beat two independent scales? This is lossy post-training
quantization. Related work includes [VS-Quant](https://arxiv.org/abs/2102.04503)
and [QTIP](https://arxiv.org/abs/2406.11235). Neither is a measured baseline.
No claim of priority or superiority to optimized quantizers.

* Both arms store eight little-endian groups of eight b-bit uniform midrise
  codes, b in {2,3,4}. Decode (code − (2^b−1)/2) × 2^((index−192)/12).
  Pair stores two independent indices for two halves. Switch stores one
  index and one bit per group to subtract nine ticks, saturating at zero.
  Both minimize squared error over local scale grids. Pair tries −20 to +6
  ticks from each absmax fit. Switch tries −12 to +6 for the anchor and
  reuses costs nine ticks apart. See integrations/codec/lib.rs for rounding.
* Freeze before measurement. First 64 rows of QKV, attention output, shared
  up/down and expert 37 up/down, layers 7, 23, 39 and 55 from the pinned
  Ergo release. Use BF16 or the decoded MXFP4 source as the reference.
  Primary endpoint is lower squared reconstruction error divided by reference
  energy on at least 20/24 tiles at 2 bits. Report other widths, losses and
  per-family results. No extrapolation to tasks or speed. These are correlated
  samples of convenience, not an independent model holdout.
* Separately, compare SmolLM2-135M-Instruct MLX 8-bit, pair and switch in
  Chrome. Use greedy decoding and teacher forcing on the same reference tokens.
  Measure token agreement, mean negative log probability of those tokens,
  and first and subsequent token latency. This is a fidelity diagnostic.
  Never infer Ergo answer quality from Smol. Keep controls even when they win.

Run from the repository root with Python dependencies installed and Node 22+
using `python -m research.codec --fetch --record codec.json`. The opt-in
command reads public model ranges. Rebuild the shipped worker kernel with
`sh integrations/codec/build.sh` (rustup stable, wasm32-unknown-unknown,
original compiler 1.99.1). No model weights are distributed.
