# Gradia Labs · Exact paired decoding for Amazon Ergo in a browser

[Try it locally in Chrome](https://rudycelekli.github.io/pagemoe/compact.html) · [Original plan](compact-plan.md) · [Second plan](paired-plan.md) · [Source model](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26)

The first idea was to skip every neuron that cannot affect the answer. It worked in the first routed layer, then lost on deeper experts. The second idea was to make the *remaining* work cheaper. Decode two weights with one lookup. Move one shared multiplication to the end of a sum. This worked even in a separate panel where only 2.82% of neurons could be removed.

## What improved

These are complete up and down projections for **one expert at a time**, with squared ReLU in between. All comparisons use single-threaded Chrome 158.0.8127.88 CPU WebAssembly. Warm columns sum the median times of five rotated runs per expert call. A ratio above one favors paired decoding. All times are milliseconds.

| Protocol 2 panel | Raw | Raw, late scale | Compact | Compact, late scale | Paired | Raw / paired | Wins vs raw | Raw → paired p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Fresh depth](../results/paired-fresh.json), synthetic, AMD | 1114.4 | 1089.7 | 1042.0 | 780.7 | 672.1 | 1.66× | 32/32 | 38.9 → 21.9 |
| [Repeated depth](../results/paired-depth.json), synthetic, AMD | 1123.0 | 1097.7 | 1080.5 | 796.0 | 687.6 | 1.63× | 32/32 | 38.1 → 25.8 |
| [First routed layer](../results/paired-routed.json), prompt inputs, Intel | 424.7 | 421.6 | 262.4 | 264.2 | 258.2 | 1.64× | 24/24 | 18.7 → 13.2 |

The [second trial](https://github.com/rudycelekli/pagemoe/actions/runs/49753694846) passed its predeclared warm gate on the fresh panel. The new kernel beat each of the four other arms on all 32 calls. The stronger raw control gave 1.62×, the earlier compact kernel 1.55×, and late scale alone 1.16×. Against raw, individual ratios ranged from 1.47× to 1.83×. The last three arms read exactly the same logical bytes. Their timing difference isolates the arithmetic and decoding changes from storage savings.

The three prompt groups improved by 1.75× (queue), 1.74× (story) and 1.47× (Spanish) over raw. Much of the gain there came from removing neurons. Against compact alone, paired won 19 calls, tied four (Spanish experts 15, 103 and 199, queue 142) and lost one (story 15). Its aggregate advantage there was just 1.6%. Removing development examples from the routed and repeated-depth panels gives 1.65× and 1.63× respectively against raw.

## The first-use penalty

| Protocol 2 panel | Distinct experts | Smaller files | Raw setup + first | Paired setup + first | Logical reads across warm calls, raw → paired |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh depth | 32 | 4.17% | 1774.2 ms | 4298.5 ms | 990.0 → 825.4 MB |
| Repeated depth | 32 | 3.84% | 1986.6 ms | 4379.0 ms | 994.8 → 834.5 MB |
| Routed | 19 | 43.60% | 703.2 ms | 1797.0 ms | 463.2 → 289.4 MB |

Conversion is expensive. On the fresh panel the one-time gap was 2524.3 ms and a warm sweep saved 442.3 ms. At these rates it would take **six additional full sweeps** to recover the cost. This is an estimate. Real expert reuse and eviction can change the outcome. Use raw for one-off calls if starting from the original weights.

The browser lets you run the calculation on your CPU and estimates the total at different reuse counts. For layer 1 expert 40 you can save a 20,822,093-byte file locally after verifying the 35,651,584-byte original. Reopening the file bypasses conversion and weight download. It still loads the website and kernel. PageMoE checks both the file hash and each output against a reference digest for one of three synthetic probes. The displayed Wasm memory is linear memory per instance. Browser peak memory is higher, especially during conversion. No weights are hosted here.

## Why the operation can be exact

1. For each of 4,096 neurons examine all 8,192 output codes. A down column consisting entirely of either sign of zero contributes zero for every finite activation. Remove that column and its corresponding input dot product. One nonzero anywhere keeps the neuron. For expert 40 this removes 1,448 input rows. This test uses no prompt statistics or learned threshold.
2. Preserve each 32-neuron group and its original E8M0 scales. A four-byte live mask and two-byte lengths describe retained columns. Use the smaller of a dense 4,096-byte column or a 1,024-byte bitmap plus packed nonzero codes. Omit scales for wholly empty groups. This is an execution format. The removed weights and signed zero codes cannot be reconstructed for editing or training.
3. Each down scale is a power of two shared across a group for one output. Sum unscaled FP4 products in original order, then multiply once by that scale. Binary rounding commutes with exact power-of-two scaling within the normal range. With finite FP32 inputs, FP4 magnitudes at most 6 and scale exponents from −127 to 127, the up dot has magnitude below 2^271 and lies on a grid of 2^-277 or coarser. After squaring and the down projection, nonzero intermediates stay at least 2^-682 and below 2^684. This fits binary64. The kernel rejects exponent code 255 and nonfinite inputs. Preserve the order of additions inside and across groups.
4. For dense columns the two nibbles in each byte belong to adjacent outputs. A 256-entry table supplies both FP64 values. Accumulate separately and apply each output's own scale. Sparse columns iterate their set bits. The Rust build enables Wasm SIMD. Timing alone cannot identify which machine instructions caused a gain.

The contribution here is this executable layout, arithmetic and measured comparison on the released Ergo checkpoint. [Neuron pruning](https://arxiv.org/abs/1607.03250), [table-based low-bit CPU inference](https://www.microsoft.com/en-us/research/publication/t-mac-cpu-renaissance-via-table-lookup-for-low-bit-llm-deployment-on-edge/) and the [MX format](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/) have prior literature. No priority claim.

## The failure that motivated the second test

The [first trial](https://github.com/rudycelekli/pagemoe/actions/runs/49752363714) used four rotated warm passes. All arms used the same up kernel and skipped inactive down terms. The [routed results](../results/compact-routed.json) on AMD totaled 423.75 ms raw, 410.50 ms reordered, 281.40 ms after removing neurons and 281.35 ms after bitmap packing. Compact won 24/24. Removing the one development overlap left 1.51×. The [deeper sample](../results/compact-depth.json) on Intel went from 1077.15 to 1088.20 ms. Compact won only 11/32. Excluding layer 2 still gave just 0.985×. See all losses in the [original layers view](https://rudycelekli.github.io/pagemoe/compact.html#depth).

## Scope and controls

* Each protocol used a different job per panel. AMD denotes EPYC 9V74, Intel denotes Xeon 6975P-C. Compare arms within a job. The unit for p95 is a per-call warm median, using nearest rank. Four or five repeated timings on a shared runner do not establish performance across machines.
* Three public prompts used the final position after the dense block and first routed attention. All top-eight experts were measured separately. Repeated experts contribute once per call to warm totals and once per distinct expert to setup. Development touched layer 1 experts 40, 191 and 34, and layer 2 experts 11 and 173. The fresh depth panel uses two other experts in each of 16 distinct layers with one synthetic vector. It tests weight diversity, with no evidence about actual routing at those depths.
* Setup includes conversion, instance creation, copy and first call. Warm measurements include input checks and copies, projection and output copy. Network, browser startup, Wasm compilation, prefix, reference checks and the rest of the model are outside these numbers. Logical reads count distinct encoded weight bytes needed per call by the algorithm. Cache lines, actual DRAM traffic and SSD I/O were not measured.
* Every first and timed output required equality with the 8,192 FP64 values from the unmodified JavaScript projection, including zero signs, on that invocation's input. The JS reference was checked against NumPy with relative squared error at most 1e-7 (observed maximum below 1.9e-13). NumPy parity is approximate. This is no test of complete replies, a weak laptop, quality against BF16, or a comparison to llama.cpp. The reported percentage savings cannot be applied to the 59.87 GB full-model traffic estimate.

## Replay

The original AMD and Intel prompt trials selected the same routes and had identical weight digests. Their JavaScript output digests agreed on 0/24 routed calls across jobs. The fixed synthetic depth inputs produced 32/32 identical digests across jobs. The two original jobs recomputed their prefixes without recording input digests. Treat the equality result as conditional on the same actual input.

A [controlled replay](https://github.com/rudycelekli/pagemoe/actions/runs/49754549466) on a single AMD EPYC 9V45 ran protocol 2 three times, hashing the actual FP32 inputs before the expert. After the first fetch it reused identical source ranges from temporary storage. All routes and weight hashes stayed fixed. The [replay record](../results/compact-replay.json) contains hashes and configuration only.

| OpenBLAS setting | Inputs matching native | JS outputs matching original AMD trial | JS outputs matching original Intel trial |
| --- | ---: | ---: | ---: |
| Native (SkylakeX) | 3/3 | 24/24 | 0/24 |
| Haswell | 0/3 | 0/24 | 0/24 |
| SkylakeX | 3/3 | 24/24 | 0/24 |

Changing only the OpenBLAS dispatch setting was sufficient to change each expert input. Returning to SkylakeX restored all native fingerprints. All five kernels still matched their own JS reference on every invocation. The replay did not reproduce the original Intel hashes, so the specific cause of that historical difference is unresolved. The hash comparison does not measure its numerical magnitude. Future cross-host trials should check input hashes before comparing output hashes. The [replay script](compact_replay.py) records both. Its workflow requires the listed x86 instruction extensions, Chrome, NumPy 2.5.5, threadpoolctl and Playwright.

## Reproduce

The published [measurements](../docs/compact.json) include every per-call comparison. Run from the repository root with the project installed. The first three commands are offline. The next two use local Chrome with Playwright and fetch public model ranges. The final command rebuilds the second kernel with the Rust wasm32-unknown-unknown target (published build used rustc 1.99.1).

```sh
python -m research.compact_report
node tests/check_compact.mjs
python -m unittest discover -s tests -q
python tools/check_compact.py --fetch
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.compact_trial --fetch --study fresh --record /tmp/ergo-fresh.json
sh integrations/live/build.sh
```

Use study names `routed` or `depth` for the other panels. A depth panel requests about 1.16 GB, routed about 2.36 GB. Source revision, per-expert weight digests, JS reference digests, control timings and code hashes are in each trial record. The report verifies the pinned records and protocol 2 code. To change a kernel, use a new version for further experiments. The first run is preserved at [04edb34](https://github.com/rudycelekli/pagemoe/tree/04edb349c102209fddfb8516cbe74a83cd336f95) and the second at [8621d56](https://github.com/rudycelekli/pagemoe/tree/8621d56).

## Next evidence

Compare saved layouts against a raw file from the same storage medium under a fixed memory limit. Include startup, eviction, cache misses and a prepacked control. Then measure actual deep routed activations and end-to-end text, including quality, time to first token and tail latency on physical laptops. Recheck the memory accounting for the *other* tensors before making a whole-model claim.
