# Gradia Labs · One memory budget for a bank of Ergo experts

[Try the browser demo](https://rudycelekli.github.io/pagemoe/fleet.html) · [Initial protocol](fleet-plan.md) · [Queue protocol](queue-plan.md) · [Public measurements](../docs/fleet.json)

The earlier [storage test](window.md) opened a new worker for each expert. We now compute all eight selected contributions to each position in one shared Wasm instance. It uses **2.6875 MiB** across the entire bank, including four 512 KiB slots. There is no separate Wasm allocation per expert. Files, the browser, JavaScript and installation have separate costs.

## First experiment · grouping helped, prediction was unreliable

[Hosted comparison](https://github.com/rudycelekli/pagemoe/actions/runs/49855144237) with [Python merge](../results/fleet-merge.json) on Intel Xeon Platinum 8573C and [train story](../results/fleet-train.json) on AMD EPYC 9V45. The two prompts selected 78 and 75 distinct experts in 15 and 17 positions. Banks used 1.48 GB and 1.41 GB of browser storage. Conversion, hashing and writing took 23.62 s and 15.09 s in addition to the table times.

| Method | Merge first / total, ms | Story first / total, ms | Merge / story reads, MB |
| --- | ---: | ---: | ---: |
| Token · one position, LRU | 378 / 3783 | 178 / 2277 | 2340 / 2593 |
| Online · one position, learning | 317 / 3720 | 179 / 2282 | 2341 / 2593 |
| Group · four positions, LRU | 1032 / 3492 | 582 / 2126 | 2069 / 2224 |
| Retain · grouped, learned cache | 1030 / 3511 | 539 / 2083 | 2068 / 2222 |
| Predict · grouped, learned cache and prefetch | 1017 / 3469 | 540 / 2091 | 2069 / 2223 |

Predict reduced total time by about 8% on both prompts vs Token and cut scans from 120 to 107 and 136 to 117. It also made the first output substantially later. The separate learning test **failed**. Against Group, Predict read 304,946 more bytes on merge and saved 1,156,297 bytes on the story. Only one of four grouped predictions was useful across the two distinct traces. Online got one of eleven right. This motivated a change in scheduling.

## Follow-up · return one position, then share the remaining reads

The [second hosted comparison](https://github.com/rudycelekli/pagemoe/actions/runs/49856269213) used two fresh prompts. [Repeated character](../results/fleet-repeat.json) ran on AMD EPYC 9V45 with 23 positions and 89 distinct experts. [Letter from the future](../results/fleet-seed.json) ran on AMD EPYC 7763 with 24 positions and 104 distinct experts. The prepared files used 1.68 GB and 2.00 GB. Bank installation alone took 20.15 s and 32.91 s respectively, before worker timing. A fast recurring path still needs preparation.

| Method | Python first / total, ms | Story first / total, ms | Python / story reads, MB |
| --- | ---: | ---: | ---: |
| One position | 205 / 3306 | 322 / 5393 | 3503 / 3685 |
| Group four | 613 / 3003 | 943 / 5064 | 2985 / 3242 |
| Group four with prediction | 618 / 3015 | 937 / 5075 | 2984 / 3240 |
| Queue all positions | 2450 / 2450 | 4323 / 4323 | 1851 / 2150 |
| **First position, then queue** | **206 / 2508** | **324 / 4333** | **1937 / 2244** |
| First position, then learned queue | 202 / 2468 | 326 / 4360 | 1935 / 2242 |

The first-position queue passed its frozen primary test on both prompts against both four-position controls. Relative to plain groups of four, first delivery came 2.98× and 2.91× as quickly, total throughput improved by 1.20× and 1.17×, and read volume fell 35.1% and 30.8%. Compared with **one position at a time**, first delivery was slightly slower (0.65 ms and 2.55 ms). Total time fell 24.2% and 19.6%, reads fell 44.7% and 39.1%, and scans fell from 184 to 102 and 192 to 116.

The learned extension used 7/9 and 6/8 speculative blocks across the two distinct traces. It saved just 2.63 MB and 2.01 MB relative to the first-position queue. It gained 39.95 ms on Python but lost 26.25 ms on the story. The learning test failed. The default comparison therefore shows the simpler first-position queue alongside the learned option. Queueing all positions produced the lowest totals among the non-learning controls, at the cost of waiting for the entire prompt before delivering any output.

Across all four prompt studies, all 79 positions and every method and order passed the same-input FP64 check. The largest relative squared error against NumPy was below 2.3e-14. This is a reference check for an intermediate vector. It cannot establish identical generated text.

## How the browser computes the mixture

Each worker uses a single [Wasm instance](../integrations/live/fleet.rs) for the bank. It has four independent FP64 accumulators and four 512 KiB weight slots at the 3 MiB setting. A slot holds a sequence of complete 32-neuron scale groups or an expert's normalization scale. The [packer](../docs/fleet-pack.mjs) uses PageMoE's [compact MXFP4 layout](compact.md) and produces SHA-256 digests. Each block read from origin-private storage goes directly into a slot, and its hash must match before arithmetic. While computing a block, the engine can verify the next one.

For every position, the engine computes each selected expert's up projection, squared ReLU and down projection. Then it applies RMS normalization with the checkpoint's per-expert scale and multiplies by the actual gate coefficient. It sums in ascending expert ID order, matching [the native implementation](../pagemoe/engine.py). Swapping accumulation lanes preserves each projection's FP64 addition order.

The hosted study runs the entire **selected expert branch** in Chrome. Python computes the prefix and router using the original checkpoint, including the dense first layer, attention, gate and bias. The eight contributions do not include the always-on expert, the residual branch, later layers or text decoding. The local interactive demo uses the same implementation with synthetic inputs and prescribed coefficients. Its eight-expert setting deliberately maximizes reuse. Its one-pass timings include UI updates and use a fixed order.

### What learns

The [controller](../docs/fleet-core.mjs) updates an expert's score to 75% of the previous score plus one if present in the submitted group. To evict a block, it considers that score and the block size. Later blocks get a quarter of the priority of the first two. Ties evict the least recently used block. Global decay gives recent choices more influence. This is a small online heuristic with no training corpus or model updates.

The predictor picks the highest-scoring expert and reads its first missing block before finishing the current group. It cannot inspect a future group's IDs. A hit increases its credit and a miss decreases it. When credit runs out, it probes every third group. A wrong guess discards the block and charges its bytes. The grouped controls still perform one-block lookahead inside a known scan. “Useful” means the next group consumed the guess, with no guarantee of a latency saving.

### Why change the scheduling unit?

Grouping four adjacent positions helps only when those four share experts. During prompt processing we already know the routes for more positions. The [queue](../docs/fleet-queue.mjs) buckets these known requests by expert. It assigns the four lanes to the next four projections for the same expert, even if they come from nonadjacent positions. An expert with five requests needs two scans. This reaches the minimum number of scans under a four-projection limit per scan for that submitted batch. The first-position variant spends a separate scan per selected expert to return the first result sooner.

The guided queue offers the learned predictor a chance to prefetch only when an expert has more queued work. Its history can still point at the wrong expert. Neither queue has access to unknown future generated tokens. The implementation contribution is the combination of a constrained working set, ordered accumulation and explicit reuse accounting. We make no claim to have invented expert grouping or prefetching.

## What the measurements include

* Chrome 158 on Linux, NumPy 2.5.5, pinned [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26). Two method orders per prompt, one host per prompt. All reported times are medians of those two runs. Compare methods within one prompt. This sample cannot establish an advantage across CPUs or laptops.
* The clock starts before launching a worker. It includes opening the prepared files, compiling or loading Wasm, argument transfer, execution, all storage reads including misses, integrity checks, normalization, mixing and delivery. The last result includes file close. First means the first complete vector delivered by the worker. This is **not** time to first generated token.
* Installation, network, prefix computation, validation and worker teardown are excluded. Preparation can temporarily hold entire experts. Both file caches and browser code caches can be warm. Reads count bytes returned by the browser file API, not physical SSD traffic.
* The memory limit applies to the one worker's Wasm linear memory. Separate JavaScript arrays hold inputs, partial mixtures, hashes and metadata. A 24-position queue can use an additional 1.5 MiB just for its 24 FP64 output arrays and 0.75 MiB for input vectors, before other copies, hashing or browser overhead. The full bank must fit on disk. No whole-process RAM limit is established.
* Each combined result must match all 8,192 FP64 values from the uncompressed JS calculation on identical inputs, including zero signs. An independent NumPy computation must have relative squared error below 1e-7 at each position. Digests cover inputs, outputs, scales, weights and code. Only aggregate measurements, routes, public token IDs and digests leave the hosted runner.

## Reproduction

Install PageMoE, Chrome and Playwright. The first three commands work offline. The live check fetches 107.05 MB and the hosted prompt replay needs several GB of network traffic and free temporary disk. Trials create a fresh local Chrome profile. Do not publish weights.

```sh
python -m research.fleet_report
node tests/check_fleet.mjs
python -m unittest discover -s tests -p test_fleet_report.py
python tools/check_fleet.py --download 3 --eager
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.fleet_trial --fetch --study repeat --record /tmp/repeat.json
```

For the first comparison use [0404b51](https://github.com/rudycelekli/pagemoe/tree/0404b51) and study names merge or train. For the queue comparison use [41a6a03](https://github.com/rudycelekli/pagemoe/tree/41a6a03) and repeat or seed. Rebuild with `sh integrations/live/fleet.sh` using rustc 1.99.1 and the wasm32-unknown-unknown target. The offline report verifies raw artifact hashes and recomputes scan counts and file traffic from routes, including wasted forecasts and saved reads. Every per-pass timing and storage counter is in the result files.
