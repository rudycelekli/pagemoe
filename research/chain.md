# Three consecutive Amazon Ergo blocks under one Wasm memory cap

Gradia Labs · PageMoE · Systems research note

[Browser experiment](https://rudycelekli.github.io/pagemoe/chain.html) · [Pilot protocol](chain-plan.md) · [Follow-up protocol](chain-followup.md) · [Verified report](../docs/chain.json)

**The result.** On two five-position prefixes, switching to SIMD unpacking
reduced whole-prefix time by 1.4–4.2% against the fastest available alternative
in each of four host and prompt comparisons. All layer checks matched.
The earlier scalar implementation lost. The margin is modest and the
sample is small. We do not claim a statistically reliable speedup.

## What ran

PageMoE starts with the embedding rows for five public input IDs from the
[pinned Amazon Ergo MXFP4 checkpoint](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26).
It runs dense block 0, routed block 1 and routed block 2. The same JavaScript
and Rust/Wasm implementation runs on local files in Node and Chrome.
The output of each block is the input to the next. A second implementation in
NumPy builds the bank and checks routing and output accuracy. Its hidden
states and gate decisions are absent from the execution file.

At every block the runner computes normalization, query/key/value projections,
query and key normalization, rotary positions, causal attention, the output
projection and the two gated residual paths. The first block has a dense
squared-ReLU feed-forward branch. In the next two blocks the runner computes
the gate logits, applies sigmoid and selection bias, normalizes the selected
scores, runs the shared expert and all eight selected experts, and combines
their normalized outputs. Only the selected experts are present on disk.
A route that calls for a missing expert fails closed. This makes the file
specific to one prefix. A new arbitrary prompt requires additional work.

## The scheduling question

The input to an expert is known after the router runs. Group those requests
by layer and expert, in ascending expert order. If an expert has m requests
and we keep at most four simultaneous accumulators, we make ceil(m/4)
complete scans. For a schedule restricted to whole-expert scans with no
spilled partials, this attains the scan lower bound. Each scan can finish at
most four requests. This argument makes no prediction about latency and
allows other designs to win by spilling partials or changing the layout.

The scheduler adapts to **actual demand**. It prefetches the next verified
block of a known scan. It does not guess the next layer's routes.
The earlier [learned prefetch study](fleet.md) did not establish a consistent
benefit. This design keeps the difficult question of learning a policy across
unknown future tokens separate.

The same four 512 KiB regions change roles between dense and sparse work.
During dense multiplication they contain the current tile, interleaved
activation rows, decoded BF16 words when needed, and a second input group.
During expert work the program streams a compact scale group into a weight
slot and cycles through the active FP64 lanes. In either case all per-row
sums preserve their order. The outputs cross block boundaries as FP32.

## What the codecs preserve

* The compact layout removes neurons with all-zero outgoing weights and
  packs sparse columns. This preserves the computed projections on our
  finite inputs. It discards some original tensor data, so it cannot restore
  the whole checkpoint byte for byte.
* In each routed layer the first two selected experts by ID supply a shared
  table of 15 frequent scale bytes. The remaining experts reuse that table.
  Two four-bit codes fit in one byte. Code 15 consumes a literal byte.
  Store the unencoded scale plane when the codes would expand it.
* For dense BF16 tiles the sign and mantissa stay intact. A per-tile table
  handles exponents using the same escaping rule. The SIMD version restores
  16 words per lookup and repairs exceptions in order.
  [Tests](../tests/check_unpack.mjs) cover every BF16 word, truncated and
  extra literals. For either format the index and stored blocks have SHA-256
  checks. Internal checksums detect accidental damage. Use trusted banks.

## Pilot results

[Hosted pilot](https://github.com/rudycelekli/pagemoe/actions/runs/49864727870) · [Python prefix](../results/chain-repeat.json) · [Story prefix](../results/chain-seed.json)

The two five-position inputs selected 35 and 36 distinct experts across the
two routed blocks for Python and 33 and 35 for the story. All methods used
the same attention path and dense matrix grouping. Serial means one
expert scan per position. Table entries are arithmetic means of two runs in
opposite orders for each runtime, in seconds. GB is decimal requested
payload from the local file. OS page caching can make physical reads lower.

| Method | Python GB | Node s | Chrome s | Story GB | Node s | Chrome s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original MXFP4, serial | 5.380 | 11.41 | 14.42 | 5.380 | 11.21 | 14.60 |
| Original MXFP4, queued | 5.059 | 10.88 | 13.77 | 4.952 | 10.71 | 13.71 |
| Compact, queued | 4.342 | 9.86 | 12.31 | 4.262 | 9.68 | 12.39 |
| Shared scales, queued | 4.277 | 9.95 | 12.35 | 4.200 | 10.02 | 12.87 |
| Shared scales and packed BF16, serial | 3.887 | 12.26 | 14.98 | 3.842 | 12.06 | 15.17 |
| Shared scales and packed BF16, queued | 3.647 | 11.79 | 14.45 | 3.570 | 11.74 | 14.41 |

**Reject the pilot speed hypothesis.** With the fully packed layout, queuing
saved 6.2–7.1% of file requests by volume and 2.7–5.0% of elapsed time.
The compact queue was fastest in all four comparisons. The fully packed
queue requested another 16.0–16.3% fewer bytes than compact but took
16.2–21.2% longer. Of the roughly 695 MB saved on Python, 631 MB came from
BF16 and 65 MB from encoding expert scales. The savings do not all come
from sharing a table across experts.

The [packer](chain_pack.py) also computes a separate 15-code table for each
expert and charges 15 binary bytes per table to each alternative. Counting
projection data plus these tables, sharing **cost** 1,394,273 bytes on Python
and 1,384,395 bytes on the story compared with individual fitting. These are
payload estimates before the JSON index. There is no measured advantage for
the shared dictionary over that control. The independent tables were not
timed. The same bank containing all the controls and its index took 10.52 GB
and 10.26 GB on disk. Fetch and preparation took 68.57 s and 69.30 s on
hosted Intel Xeon 6975P-C machines before any timed replay.

## Follow-up results

[Hosted follow-up](https://github.com/rudycelekli/pagemoe/actions/runs/49865851674) · [Python code](../results/chain-python.json) · [Train story](../results/chain-train.json)

The new cases use the first five tokens of different public examples.
The Python case ran on Intel Xeon 6975P-C and the train example on AMD
EPYC 9V45. Hardware and prompt are confounded. Compare within each column.
The same packed bytes feed the last two methods.

| Method | Python GB | Node s | Chrome s | Train GB | Node s | Chrome s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact, queued | 4.315 | 9.69 | 12.75 | 4.244 | 6.04 | 11.63 |
| Shared scales, queued | 4.251 | 10.02 | 12.55 | 4.183 | 6.13 | 11.73 |
| Fully packed, scalar | 3.621 | 11.88 | 14.75 | 3.552 | 7.69 | 13.19 |
| **Fully packed, SIMD** | **3.621** | **9.33** | **12.02** | **3.552** | **5.96** | **11.22** |

**Accept the follow-up gate for this panel.** SIMD reduced elapsed time by
15.0–22.6% against scalar unpacking. Against queued compact the file reads
fell 16.1–16.3% and elapsed time fell 1.4–5.7%. The strongest comparison
uses the fastest of all other arms per case. On Chrome with Python this
is shared scales, leaving a 4.2% gain. On Node with the train prefix the
gap was just 85 ms. One table per expert again would have saved more
payload than our shared table, by 1.30 MB and 1.16 MB. The combined
controls took 73.07 s and 84.05 s to prepare and 10.43 and 10.22 GB to store.

Across both studies, 80 full prefix passes (48 pilot and 32 follow-up)
matched on every expert ID and layer hash within each input. The largest
relative squared error against NumPy was below 1.56 × 10⁻¹³. Each run
checked 5 × 3 × 8,192 coordinates. The browser ran Chrome 158 and the CLI
ran Node 24.22.3. Both use the same Wasm arithmetic, so agreement across
runtimes alone is not an independent model reference.

## How much does it take to use?

A [separate portable file test](https://github.com/rudycelekli/pagemoe/actions/runs/49866495253)
on Intel Xeon 6975P-C fetched 5,063,578,656 source bytes and created a
3,647,850,585-byte file including its index in 62.48 s. Python preparation
and its two scalar replays took 86.34 s combined and peaked at 2.55 GiB
resident memory. A fresh standalone Node process replaying the file with
scalar and SIMD decoders peaked at **166.5 MiB** (170,496 KiB via GNU time).
The Chrome file picker and worker reproduced the published routes and hashes.
This smoke test predates the change to SIMD as the default. The Node peak
is specific to that separate process. The benchmark harness launches Node
from a much larger Python process and its high-water mark is not an isolated
process measurement. Overall Chrome peak memory remains unmeasured.

The [first execution attempt](https://github.com/rudycelekli/pagemoe/actions/runs/49864221018)
failed to read the index on a multi-gigabyte bank in Node. A synthetic check
also caught a stale output view when swapping lanes. We switched to explicit
file offsets and refreshed the output pointer after each swap before rerunning
the full comparison. All published trials use the corrected implementation.

## Measurement boundaries

The timer starts just before Wasm instantiation and ends after verification,
arithmetic, route selection and per-position output hashing. It excludes
runtime launch, module compilation, index loading and bank preparation.
Node and Chrome run sequentially, with no page-cache flush. Two passes on
short, public development examples are insufficient for confidence intervals
or general claims about weak laptops. A scan uses one instance with a
3 MiB hard maximum and 2,818,048 bytes allocated through all three blocks.
An FP32 hidden matrix for five positions separately uses 163,840 bytes in
JavaScript. The wider dense activations use 655,360 bytes. These are individual
arrays. Other arrays, the manifest, temporary reads, Web Crypto, browser
and OS caches, Python preparation and process overhead are additional.
One process can retain garbage from earlier runs. The Wasm allocation is
not a process RAM measurement.

Bit identity refers to all 8,192 FP32 coordinates per position at each
block boundary, compared through SHA-256. NumPy uses different reductions
and is checked separately using relative squared error per position and
top-eight expert IDs in order. No claim of exact upstream-model logits,
64-block inference, decoding, identical answers, first-token speed or
superiority over llama.cpp follows from this experiment.

## Prior work and the next falsifiable claim

[MoE-Infinity](https://arxiv.org/abs/2401.14361) already studies expert reuse,
prefetch and replacement on personal machines. [DFloat11](https://arxiv.org/abs/2504.11651)
already exploits low entropy in BF16 for lossless inference. The research
question here is narrower. Can a single bounded workspace switch between
mixed-format projections and just-routed queues, across real consecutive
blocks, without changing output bits or erasing the latency gain?

For a stronger systems result, test unseen long prefixes and actual decode,
separate the CPU and I/O limits with cold and warm trials, compare independent
per-expert tables, an entropy codec and a tuned native implementation, and
measure peak memory on physical 12–16 GB machines. Pre-register the primary
wall-time and quality comparison before the protected evaluation. This
artifact establishes implementation feasibility on a prefix. Priority and
conference acceptance remain open.

## Reproduce

From the root of a checkout with Node 22+ and Python 3.9+ installed, run
the standalone synthetic test without downloading any checkpoint data.

```sh
node tools/chain.mjs --self-test
```

For real weights, allow 6 GiB of free disk, several GiB of preparation RAM
and about 5 GB of Hugging Face downloads. The fixed input IDs are public.
Pick a new output file. This command never overwrites an existing bank.

```sh
python -m pip install -e .
python -m research.chain_pack --fetch --run repeat.pmx
node tools/chain.mjs repeat.pmx packedSerial packed simd
```

Use the [browser runner](https://rudycelekli.github.io/pagemoe/chain.html)
and choose **Local Ergo file** to open the same file without uploading it.
Use `--study seed`, `--study python` or `--study train` with a new path for the other prefixes.
The compact expert-only file from the earlier lab uses a different format.

For the full comparison allow at least 14 GiB free, Chrome, Node 24 and
Playwright. Check the hosted run for the exact revision and runtime. The
comparison file includes redundant controls and is removed on completion.
The report command verifies the committed measurements offline.

```sh
python -m pip install playwright
python -m research.chain_trial --fetch --study repeat --record repeat.json
python -m research.chain_report
node tests/check_chain.mjs
node tests/check_unpack.mjs
```
