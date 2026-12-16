# Cross-expert compression in Chrome

[Run the live experiment](https://rudycelekli.github.io/pagemoe/expert.html) ·
[Model and license](https://huggingface.co/Amazon-FMR/Ergo) ·
[Offline report generator](expert_report.py)

## Scope and decision

We evaluated the complete MXFP4 up and down projections of routed experts
in Amazon Ergo's first sparse layer. Each expert contains 67,108,864 weights
in 35,651,584 bytes including E8M0 scales. Eight activate at a position.
All three studies use the same public math, Spanish and story sequences,
at different positions. They are correlated. The reference is the released
MXFP4 checkpoint. There are no full-model answers in these measurements.

Two ideas are separate. The lossy allocator shares pair dictionaries across
experts and chooses precision per page. The exact path shares probability
tables and chooses which streams to read based on the current activation.
The latter keeps every bit in storage. Only terms proven zero can be skipped.
A page couples 32 rows of the up projection and 32 columns of the down
projection, keeping the original scale groups aligned.

## Study 1 · Equal-budget precision

[Protocol](expert-plan.md) · [Hosted Chrome run](https://github.com/rudycelekli/pagemoe/actions/runs/49727819352) · [Measurements](../results/expert-browser.json)

Train tables on experts 3, 77, 95 and 117. Fit page precision on 36 compiler
and Python positions. Replay eight routed experts at each final position of
the other three sequences, 23 unique experts and 24 calls. The original
browser projection was checked against NumPy. Its highest relative squared
error was below 8e-14. Conditional on these browser calculations, all exact
restores matched the original weights and all raw output bits.

| Archive across 23 experts | Decimal MB |
| --- | ---: |
| Original MXFP4 | 819.99 |
| Three bits per weight on average, plus scales and headers | 627.05 |
| Shared rANS tables | 587.20 |
| Per-expert rANS tables | 580.82 |
| Zstandard level 3, page frames | 576.00 |

Each variable-size archive pays for 128 page ends per expert. The shared
entropy model lost to both per-expert tables and Zstandard. The browser took
501.05 ms median for restoration and computation versus 117.90 ms raw.
This first codec is unsuitable for accelerating an in-memory workload.

For each 32-neuron page we try all nine combinations of two, three and four
bits for each projection. For a calibration matrix X the target is
squared ReLU of X multiplied by the original up weights, projected through
the original down weights. We score the squared error of each candidate's
corresponding output via small Gram matrices. Dynamic programming minimizes
the sum of page errors with exactly six bits across both projections on
average. This surrogate ignores interference between pages and the effect
of normalization and routing. A rotated control keeps the same precision
histogram but moves every assignment 64 pages.

| Routed output relative squared error | Math | Spanish | Story |
| --- | ---: | ---: | ---: |
| 3 / 3 | 0.228% | 1.867% | 0.165% |
| 4 / 2 | 1.530% | 10.106% | 1.638% |
| 2 / 4 | 0.307% | 0.259% | 0.209% |
| Rotated | 0.615% | 9.803% | 0.971% |
| Adaptive | 0.251% | 1.846% | 0.109% |

The score is squared error divided by original output energy. Adaptive
beat 3 / 3 on 23 of 24 individual projections before normalization.
After normalization and gate weighting it beat 3 / 3 on two prompts and
the strongest fixed split on only one. **Reject the adaptive promotion
criterion.** The rotated control suggests placement matters. The data
do not isolate a gain from pooling the lossy dictionaries.

## Study 2 · Exact indexed streams

[Protocol](select-plan.md) · [Hosted Chrome run](https://github.com/rudycelekli/pagemoe/actions/runs/49728564574) · [Measurements](../results/expert-select.json)

One token earlier, condition byte distributions on the low four bits of a
scale. The 24 unique experts were disjoint from training. All 24 projections
matched exactly. With cold tables, requests fell to 133.32–136.56 MB from
285.21 MB. Indexed Zstandard did better on all three (131.23–133.60 MB).
The new format stored 608.21 MB versus 547.15 MB for indexed Zstandard.
The median per call was 294.15 ms versus 115.95 ms raw. **Reject the
primary criterion.** Most of the savings came from skipping zeros, which
the baseline can also do.

## Study 3 · Shared table bank

[Protocol](bank-plan.md) · [Hosted Chrome run](https://github.com/rudycelekli/pagemoe/actions/runs/49729366972) · [Measurements](../results/expert-bank.json)

The last follow-up uses the within-neuron empirical rank of each up scale.
The original scales are recovered from an integer row center and lossless
modular residuals. Both sides can infer the same rank, so the decoder needs
no per-weight context tag. For down projections the calibration pairs are
grouped into 16 entropy bands. Each new pair chooses the shared distribution
minimizing its coding cost. Four bits identify its table. We charge 116 bytes
per page, 512 bytes for page ends per expert, and 17,408 bytes of shared
frequencies per cold route set. Expanded decoder lookup tables use additional
RAM. Neither I/O block rounding nor operating system caching is modeled.

| Prompt | Full MXFP4 | Same pairs, raw | Indexed Zstandard | Table bank | Reduction vs indexed Zstd |
| --- | ---: | ---: | ---: | ---: | ---: |
| Math | 285.21 MB | 155.57 MB | 131.29 MB | 128.24 MB | 2.32% |
| Spanish | 285.21 MB | 158.11 MB | 133.33 MB | 130.23 MB | 2.32% |
| Story | 285.21 MB | 154.44 MB | 131.20 MB | 128.00 MB | 2.44% |

**Pass for logical bytes only.** Across 24 experts, 855.64 MB of original
weights occupied 536.42 MB versus 538.41 MB with indexed Zstandard. Every
archived projection passed byte restoration and all 24 browser expert
outputs matched bit for bit. Processing took a median 333.90 ms versus
110.60 ms raw. Do not enable this for resident weights on speed grounds.

Expert 3 in story also helped train the tables. As a post-hoc check, removing
it while still charging the full shared tables leaves 112,045,818 bytes
versus 114,822,627 with Zstandard for those seven calls. Each of the 23
non-training calls had a smaller encoded read than its matched Zstandard
control before the shared table charge. The primary numbers include expert 3.
No cases in this study route to development expert 40. No confidence
interval or broad performance claim is justified by three related positions.

The 54–55% headline reduction against full MXFP4 combines zero skipping and
compression. Isolating compression with the same active pairs gives a
17.1–17.6% reduction. Isolating the codec against indexed Zstandard gives
only 2.3–2.4%. The experiment varies multiple implementation choices across
studies. It does not establish that any one of the changes caused the win.

## Interpretation and reproducibility

The indexed studies use exactly the same zero mask for raw pairs, shared
rANS and independent Zstandard frames with raw fallback. All comparisons
include the same original scale payload or its exact encoding. The
Zstandard size baseline round-trips every stream in Python. These are
byte comparisons only. We did not benchmark Zstandard decoder speed in
Chrome. The raw Chrome path reads all weights. Timings are single-pass
local arithmetic plus any required decoding, with no network, model
preparation, calibration or outer routing. Public CPU workflows used no
paid inference API. No energy or dollar estimate is inferred.

The browser demo downloads 36,765,696 bytes on request using verified
ranges of the pinned public shard. Its four training experts supply only
small samples, then expert 40 supplies both complete projections. Two
deterministic synthetic inputs calibrate precision. A different synthetic
input measures output error. The original and compressed pages coexist
during verification. This demonstration measures neither peak memory
nor a reduction in initial download size. No weights ship in this repo.

The closest ideas include [MoEQuant](https://arxiv.org/abs/2505.03804),
[MC-MoE](https://arxiv.org/abs/2410.06270), [KBVQ-MoE](https://arxiv.org/abs/2602.11184),
[ZipNN](https://arxiv.org/abs/2411.05239) and [rANS](https://github.com/rygorous/ryg_rans).
The research question here is how to use the same page boundary for
coupled error allocation and exact conditional reads of original MXFP4
pairs. This experiment establishes neither priority nor a comparison
with those systems. A separate model, deeper layers, a protected corpus
and true cold storage timings are needed before generalization.

From the repository root, use Node 22+, Python 3.12, Chrome and Playwright.
The first commands work offline after dependency installation. Commands
with --fetch download public ranges, several GB per full study. The reports
contain measurements only. Existing raw artifacts are bound by SHA-256.

```sh
python -m pip install -e . zstandard==0.25.0 playwright
node tests/check_expert.mjs
python -m unittest discover -s tests -p test_expert_plan.py
python -m research.expert_report
python tools/check_expert.py --fetch
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m research.expert_trial --fetch --record original.json
python -m research.select_trial --fetch --record indexed.json
python -m research.bank_trial --fetch --record bank.json
```
