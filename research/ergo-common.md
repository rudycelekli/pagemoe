# How much can a shared Ergo expert leave unread?

[Interactive comparison](https://rudycelekli.github.io/pagemoe/common.html) · [Cache and read planner](../pagemoe/common.py) · [BF16 implementation](../pagemoe/bf16.h) · [Source verification](ergo_report.py)

**The shared expert in layer 1 requested 53.66 MiB per repeated position instead of 256 MiB on average.** The fastest warm strategy on the follow-up CPU lost to an equal-budget raw cache when we counted filling the cache. All tested strategies reproduced their own host’s original activation and normalized output bits. This is one shared expert on five public positions. Full Amazon Ergo generation on a laptop remains unverified.

## Why we moved beyond routed experts

Run `python -m pagemoe plan` offline. The original runtime requests 59,871,493,120 bytes of tensors for one input ID with an empty cache. This estimate counts one embedding row, all selected projections, norms, gates and the full output matrix. It excludes headers, scratch memory, KV state and system caching. A longer prompt may select more experts.

| Component | GB per uncached position |
| --- | ---: |
| Attention | 19.33 |
| Shared up and down | 16.91 |
| Routed up and down | 17.97 |
| Dense feed-forward block | 1.07 |
| Output head | 4.29 |
| Other | 0.30 |

Only 8.98 GB belong to the [previously studied routed down matrices](../docs/benchmarks.md). Two other opportunities are a further 8.46 GB of shared down matrices and reuse across the dense BF16 projections. The original 626 GB model files stay unchanged.

## Two coupled decisions

**What can safely stay unread?** The shared down matrix is already stored one input channel per row. After squared ReLU, take the union of exact nonzeros over all input positions. For each original 32 MiB tile, trim both ends to the first and last needed row. A cap of R reads permits cutting out R−1 interior gaps. Remove the largest gaps, preferring earlier ones in ties. Any contiguous plan has to include both boundary rows, and each additional read can omit at most one interior gap. Exchanging a smaller omitted gap for a larger one never increases payload. This proves minimum requested bytes under that cap for equal-width rows. It says nothing about physical page reads or latency. An empty tile needs no reads. Zero as a CLI cap allows all gaps.

Restore values at their original row positions in a zeroed FP32 tile. Keep the same matrix shapes and arithmetic order. This assumes a trusted finite checkpoint. The runtime does not inspect skipped rows for bad weights. The follow-up shifts only the rows actually read, leaving other rows zero.

**What deserves RAM?** Freeze the first eligible blocks rather than evicting them just before the next scan. When sparse reads are enabled the shared down matrix bypasses this cache. A 2 MiB BF16 block stores sign and fraction in one byte per weight, two four-bit exponent offsets per byte and a one-byte base for the most populated 16-exponent window. Each exception uses its original exponent and a three-byte index. Keep raw bytes if packing would expand the block. The follow-up decodes two offsets per byte directly into the destination tile. Tests include all 65,536 BF16 words on the raw fallback and packed exceptional values. The check on real attention data compares every restored bit.

This is an implementation and a test of the interaction of the two decisions. Flash-aware reads and lossless weight compression have prior work, including [LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language) and [ZipNN](https://arxiv.org/abs/2411.05239). No first-invention claim.

## Follow-up on a second hosted CPU

[Protocol](ergo-followup-plan.md) · [Job](https://github.com/rudycelekli/pagemoe/actions/runs/49692071758/job/153068032281) · [Raw samples](../results/ergo-followup.json)

Intel Xeon 6975P-C, one BLAS thread. Five last-prompt positions separately. File payload and read calls are means across 30 repeats per method. Times are medians of five first passes and 30 repeats. Total sums all 35 passes including initial cache admission. Read caps apply to each of four down tiles. The 64 MiB ceiling counts encoded payloads, excluding Python objects, arithmetic buffers and allocator overhead.

| Strategy | Read MiB | Calls | Initial ms | Repeat ms | Total s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 256.00 | 8 | 315.41 | 309.75 | 10.34 |
| Raw cache alone | 192.00 | 6 | 247.58 | 193.39 | 6.76 |
| Packed cache alone | 172.00 | 6 | 332.58 | 188.28 | 6.95 |
| 128 reads, no cache | 137.66 | 427.4 | 150.49 | 150.30 | 5.05 |
| Unlimited, no cache | 135.92 | 475.8 | 153.03 | 149.21 | 5.09 |
| Packed + 16 reads | 122.03 | 66 | 284.34 | 129.61 | 5.30 |
| Raw + 128 reads | 73.66 | 425.4 | 173.40 | 122.41 | **4.45** |
| Packed + 128 reads | **53.66** | 425.4 | 259.46 | **115.50** | 4.66 |

The packed strategy covered 84 MiB in 63.21 MiB and skipped another 118.34 MiB on average. With the same read cap, packing saved 27.2% of requested bytes and 5.6% of median repeat time against raw caching. It lost 4.7% on total time. All five prompts individually showed this reversal. **The primary test failed.** Against the original implementation the combined changes reduced repeat time by 62.7% and total time by 54.9%. A change in BF16 expansion also affects these comparisons. The full gain cannot be attributed to sparsity or compression alone.

The separate five-position batch requested 97.38 MiB for packed + 128 reads versus 117.38 MiB for raw + 128. Repeat medians were 182.49 versus 203.00 ms. Totals were 1.485 versus 1.460 seconds. The union needed 1,590 rows compared with 311–832 for one input. Only the shared expert was run. This is not a complete batch of model answers.

## First study and transfer

[First plan](ergo-residency-plan.md) · [Job](https://github.com/rudycelekli/pagemoe/actions/runs/49691422995/job/153065840866) · [First samples](../results/ergo-shared.json)

On an AMD EPYC 7763 the original took 190.81 ms per repeat at the median. Limiting reads to 128 per tile took 131.34 ms. The first packed cache alone took 201.55 ms versus 143.51 ms for raw caching. The combination with a 16-read cap took 190.03 ms. That motivated direct expansion. Both runs used the same shared-weight file digest and prompt IDs. **Their independently recomputed input vectors and normalized output hashes differed across hosts.** Active row counts agreed. The cause has not been isolated. Only compare strategies against their local reference. No result is pooled across hosts.

[Attention plan](ergo-attention-plan.md) · [Job](https://github.com/rudycelekli/pagemoe/actions/runs/49691704124/job/153066800197) · [Tile samples](../results/ergo-attention.json)

On an AMD EPYC 9V74 we tested the initial codec on 320 MiB across both attention matrices at layers 1, 16, 32, 48 and 63. Each sample is the first 2,048 rows. Packed saved 24.97% and restored a tile in 43.12 ms at the median, versus 26.75 ms for expansion from raw BF16 in C. Zstandard level 1 saved 21.92% at 52.70 ms. Byte-shuffled Zstandard saved 31.51% at 98.26 ms. The separate 32 MiB head sample saved 24.98% with packing. The attention job used the initial decoder. No storage or inference times enter that test.

The five hosted jobs, including two tiny smoke checks, used about 5.45 runner minutes summed across machines. We have no energy or billing measurement. The local downloads stalled and were stopped. The jobs independently reconstructed public prompts. The [tiny random model](https://github.com/rudycelekli/pagemoe/actions/runs/49692071758/job/153068031891) matched the six reference token IDs. It only tests execution. Actual SSD traffic and complete Ergo throughput remain unknown. Cache space is shared across the whole engine. **A single 64 MiB cache cannot cover 84 MiB at each layer.** The local runtime normally fills it with earlier attention weights. Never multiply this single-expert cache gain by 63.

## Reproduce

With Python and a C compiler, install from the repository root. The first two checks need no weights. The third retrieves original job metadata and checksums using the authenticated GitHub CLI while the logs are retained.

```sh
python -m pip install -e '.[text]'
python -m research.ergo_report
python -m unittest discover -s tests -p 'test_common*.py'
python -m research.ergo_report --verify-jobs
```

Review [Amazon's license](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md) before fetching weights. To repeat only the shared-expert test on public prompts, use a new private folder. Allow roughly 2 GB of transfer plus retries. The collection step computes the opening layers and retains five hidden rows and a 256 MiB weight slice. The first and second protocols use different revisions. Use commit 8549573 to reconstruct the original, omitting `--followup`. Use commit 3c264a7 and the [attention workflow](../.github/workflows/ergo-attention.yml) for the original codec test.

```sh
python -m research.shared_collect --fetch .cache/common
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.shared --followup --directory .cache/common --record .cache/common/local.json
```

For existing trusted, unchanged local BF16/MXFP4 shards, try `pagemoe run /models/Ergo --ids 2 42 123 --tokens 1 --common-mib 64 --shared-reads 128`. Add `--common-raw` to avoid compression or omit `--common-mib` to test sparse reads alone. Local cache admission is capped at about one third of available memory after reserving 1 GiB, rechecked each forward pass. This is a payload budget, not a process memory limit. All features are opt-in.
