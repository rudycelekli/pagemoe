# Direct MXFP4 on Amazon Ergo

[Interactive results](https://rudycelekli.github.io/pagemoe/#direct) · [Individual trials](../docs/direct.json) · [Replay trials](../docs/stream.json) · [C implementation](../pagemoe/direct.h)

Can a laptop CPU skip the zeros inside a selected expert while leaving the checkpoint in its original layout? We tried it on five public prompt endings from [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26). Each position selected eight experts in layer 1. Together they touched 35 distinct experts.

**The practical result was 899.4 → 128.8 ms for a warm pass over all 40 expert calls**, with no mappings retained between calls. All 40 normalized outputs matched our original C implementation. This covers only the routed projections and normalization at one layer. We have no full-size Ergo token rate.

## What changes

The original C path copies packed weights and scales into buffers and multiplies serially. Direct mode maps only the selected expert's packed rows and scales, read-only. It needs no converted weight file.

1. For each up projection, unpack 4-bit E2M1 codes and accumulate into four FP32 lanes. On Arm64 with NEON, a byte lookup constructs the exact half-precision values before widening. Apple dispatch splits large outputs into 16 row ranges. The portable path uses the existing serial dense loop.
2. Apply squared ReLU. List exact nonzeros once for the down projection, preserving channel order and marking the end of each group of 32. Each output row visits the listed nibbles and applies the original E8M0 scales in group order. All scale bytes are checked for invalid values.
3. If more than one eighth of the channels are active, use dense multiplication. This threshold selects an implementation. Every nonzero contributes in either case. The threshold is a heuristic and may need tuning on other CPUs.
4. Release each mapping after use by default. An optional least-recently-used cache retains code and scale pairs.

Mapping, vectorization and zero skipping are established techniques. Our contribution here is a runnable combination for Amazon’s packed layout, with paired measurements and route-level checks that others can reproduce. We make no priority claim.

## Five-prompt replay

[Replay harness](stream.py) · [Raw passes](../docs/stream.json)

We replay the last hidden row of each prompt in [suite order](../pagemoe/suite.py). For each position we process the eight expert IDs in ascending order, as in the runtime. A pass includes expert selection from the recorded IDs, projection work, activation, normalization and collecting the outputs. Timing stops before correctness checks. Each retained mapping pair covers one projection, so 40 calls make 80 lookups.

| Policy | Retained payload limit | Hits per timed pass | Median pass |
| --- | ---: | ---: | ---: |
| Original C | — | — | 899.43 ms |
| Direct, reopen | 0 MiB | 0 / 80 | 128.76 ms |
| Direct, one expert | 34 MiB | 0 / 80 | 187.70 ms |
| Direct, eight experts | 272 MiB | 4 / 80 | 201.53 ms |
| Direct, all 35 experts | 1,190 MiB | 80 / 80 | 112.90 ms |
| Direct, group the five requests by expert | 0 MiB | 0 / 70 | 206.92 ms |

Keeping a small cache and grouping the requests both lost on this run. The full cache wins under artificial perfect reuse. It has only ten hits during its first pass. The eight-expert cache gets four hits across the boundary between repeated passes. Different prompts and layers could change these results completely.

Each policy has its own cache. One warm-up pass per policy precedes six timed passes with rotating order. All policies share the OS file cache, and the full-cache policy keeps its mappings alive during the run. **Zero retained payload describes an individual policy, not the memory footprint of the benchmark process.** Reopening ranged from 119.8 to 245.7 ms per pass. Treat small differences cautiously.

## Individual calls

[Timing harness](direct.py) · [Per-call samples and file hashes](../docs/direct.json)

In a separate run, we isolated each prompt and expert pair and repeatedly executed it. Each method ran one warm-up and six measured trials per pair, rotating the starting method. We add the up and down times within each trial, take a median per pair, then report the median and 95th percentile of those 40 medians. This aggregation differs from the replay. Multiplying these medians by 40 will not reproduce the replay.

| Method | Median | p95 |
| --- | ---: | ---: |
| Original C, buffered | 38.23 ms | 58.97 ms |
| Reopen, dense | 12.54 ms | 27.14 ms |
| Reopen, skip zeros | 9.07 ms | 25.38 ms |
| Retain both, dense | 3.51 ms | 5.19 ms |
| Retain both, skip zeros | 2.72 ms | 5.16 ms |
| Retain up, converted pages for down | 4.41 ms | 6.77 ms |

The 14.08× ratio between the first and fifth rows includes several changes and repeated use of a single expert. **Skipping zeros alone reduced the retained median by 22.7%**. It won 34 of 40 paired comparisons. Six favored dense math. The paged comparison excludes one-time conversion of each 17 MiB down matrix. Neither direct mode nor the original buffered path requires conversion.

All 40 activation masks matched the [earlier trace](../docs/suite.json). At every trial the new direct paths matched both the post-activation values and normalized outputs of the native baseline exactly on this machine. All six methods were checked against a separate dense NumPy calculation with absolute tolerance 0.0002 and relative tolerance 0.00002. The largest observed absolute output difference was 0.00001383. Other compilers or CPUs could round differently.

## Reproduce

Use a source checkout and follow [installation](../README.md#quick-start). Read the [model terms](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md) before fetching. The first command requests about 3 GB before retries. It computes the public prompt prefixes and saves private local slices with the original payloads and new file offsets. It requires no full checkpoint. Keep this directory private. The next two commands are offline. Use a new journal path on each run.

```sh
export VECLIB_MAXIMUM_THREADS=4
python -m research.experts --fetch .cache/ergo-direct
python -m research.direct .cache/ergo-direct --journal checks.jsonl > direct-run.json
python -m research.stream .cache/ergo-direct > replay-run.json
```

The replay checks the SHA-256 digests of the 35 slice files against this run. We reused saved prefix activations from the earlier suite and verified the expert IDs and masks. The measurements used an Apple M4 Pro with 24 GiB of unified memory, Python 3.9.6 and NumPy 1.26.4, under variable concurrent load. Both experiments are development measurements on known prompts. There is no held-out hardware or prompt evaluation here.

## Run with a local checkpoint

```sh
pagemoe run /models/Ergo --ids 2 42 123 --tokens 1 --direct
```

Use trusted local MXFP4 files and keep them unchanged while mapped. A positive `--map-mib` implies direct mode. Avoid combining it with `--page-mib`, which uses the [converted layout](../docs/benchmarks.md). The mapping budget excludes temporary views, alignment overhead, other layers' buffers and OS caching. The CLI reports mapped payload, reused payload, hits, misses and peak retained payload separately from explicit shard reads. Skipping nibbles in original row order can still touch nearly every file page. These counters cannot measure physical SSD traffic.

The replay omits model loading, network transfer, router math, attention, the shared expert, mixture weighting, all other layers and decoding. The next decisive test is an end-to-end run on a lower-memory device with cold and warm storage, process memory, first-token latency and output equivalence measured together.
