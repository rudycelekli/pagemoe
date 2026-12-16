# Gradia Labs · What fits in a 3 MiB execution window?

[Run it in Chrome](https://rudycelekli.github.io/pagemoe/window.html) · [Protocol](window-plan.md) · [Hosted jobs](https://github.com/rudycelekli/pagemoe/actions/runs/49825539717) · [All cases](../docs/window.json)

A worker can compute the up projection, squared ReLU and down projection of a real Amazon Ergo MXFP4 expert while keeping only a small part of its weights in WebAssembly. With an already prepared file and a 3 MiB Wasm limit, the two-slot method reached the first output faster than every raw control for **30/30 fresh deeper experts** and **24/24 first-layer prompt cases**. Keeping weights in memory mattered much more for repeated calls.

## New implementation

The [previous study](compact.md) executed from a full allocation. Here the [Rust entry points](../integrations/live/window.rs) reuse the same arithmetic while preserving the live FP64 accumulators between reads. Each of 32 blocks spans four original scale groups, or 128 neurons before any removal. File offsets follow the original summation order. Rounding a separate partial result for each block would risk changing the answer.

The browser reads directly into a Wasm slot from origin-private storage. The [planner](../docs/window-core.mjs) reserves space for two maximum-size blocks, retains the longest prefix that fits in the remaining budget and reuses the slots for the tail. If the whole file fits, it can keep everything. Every block is SHA-256 checked before its weights are used. The two-slot schedule starts verifying the next block before calculating the current one. The one-slot control keeps the same prefix and verifies serially. No slot is overwritten during its computation.

The initial [hosted attempt](https://github.com/rudycelekli/pagemoe/actions/runs/49825028438) stopped when memory exceeded the budget. Reproducing the issue locally showed that allocating 14 slots separately took 16.125 MiB for a 16 MiB cap. Reserving the combined capacity once reduced that case to 15.375 MiB. We retained the original caps, cases and acceptance test. The new regression test covers that failure.

## What we measured

One case starts a new worker with a handle to a prepared file. The first time includes the worker, script and Wasm startup, file open, reads, integrity checks, computation and transfer back to the page. Total ends when the final output is delivered. The final call also closes the file. We alternate the starting order by case and reverse it in a second pass. Times below sum per-case medians in milliseconds. The p95 uses nearest rank across case medians. Linear memory is the highest measured per worker. MB uses decimal bytes and MiB uses powers of two.

**[Fresh depth panel](../results/window-depth.json)** · Intel Xeon 6975P-C, 30 experts across 15 layers, four different synthetic inputs in each worker.

| Layout and schedule | First | p95 first | Four calls | Peak Wasm MiB | Reads MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw full | 4382.8 | 151.4 | 7576.4 | 34.50 | 1069.5 |
| Raw full, late scale | 4331.2 | 153.3 | 7479.4 | 34.50 | 1069.5 |
| Raw 3 MiB, late scale | 3470.8 | 121.2 | 12571.7 | 2.63 | 4278.2 |
| Compact full | 3415.1 | 120.9 | 5386.1 | 34.50 | 1034.9 |
| Compact progressive, keep all | 3342.2 | 117.9 | 5298.0 | 34.50 | 1034.9 |
| Compact 3 MiB, one slot | 2897.1 | 104.5 | 10523.8 | 1.56 | 4139.6 |
| **Compact 3 MiB, two slots** | **2892.1** | **102.8** | **10503.8** | **2.63** | **4139.6** |
| Compact 16 MiB | 3089.0 | 109.2 | 8525.8 | 15.69 | 2939.9 |

The predeclared first-output gate passed. Two slots achieved 1.20× the speed of the strongest raw arm. Against the fastest raw arm selected separately for each case, the median ratio was 1.18× and the range was 1.12–1.60×. Two slots also beat the full compact load 30/30 on first output (1.18× aggregate), but lost to that same control on four-call totals. A user with room for the weights would prefer progressive retention for these four calls. Two slots beat one on only 15/30 first outputs, with a 0.17% aggregate advantage. This gives little evidence for a material overlap benefit.

**[Prompt regression panel](../results/window-routed.json)** · AMD EPYC 9V74, one call for each of eight routed experts at the last position of three [public prompts](compact-plan.md). Repeated experts are reopened and installed per case.

| Layout and schedule | First | p95 first | Peak Wasm MiB |
| --- | ---: | ---: | ---: |
| Raw full | 3557.9 | 153.6 | 34.50 |
| Raw full, late scale | 3547.8 | 151.4 | 34.50 |
| Raw 3 MiB, late scale | 3190.4 | 138.2 | 2.63 |
| Compact full | 2119.9 | 110.6 | 28.31 |
| Compact progressive | 2155.5 | 111.4 | 28.31 |
| Compact 3 MiB, one slot | 1906.4 | 97.6 | 2.06 |
| **Compact 3 MiB, two slots** | **1915.5** | **94.5** | **2.63** |
| Compact 16 MiB | 2112.3 | 102.8 | 15.69 |

Two slots achieved 1.67× versus the fastest raw arm. Per-case ratios against the fastest raw method ranged from 1.30× to 2.02× with median 1.68×. Removing the development overlap (expert 40) left 1.67×. Two slots beat one slot on 7/24 and the full compact control on 22/24. Four compact cases fit entirely in the 16 MiB budget.

## What happens on the first visit?

Both files were built from verified source pages in the same browser. Installation includes layout conversion, block and whole-file hashing, and writing and closing storage. The harness uses both hashes to support multiple schedules. It may cost more than deploying a single format. Adding installation to first output, raw 3 MiB took **11.00 s** in the depth panel and two-slot compact took **12.51 s**. The compact preparation cost outweighed the savings. The corresponding prompt sums were **12.11 s** and **9.32 s**. These figures exclude obtaining the original checkpoint and computing inputs.

The [interactive demo](../docs/window.html) uses expert 40 and separate synthetic probes. Approve the download with the button or choose a local .pmx file from the [previous lab](https://rudycelekli.github.io/pagemoe/compact.html). It stores the 20.82 MB compact file until removed or evicted. Import checks one block at a time. Building from the original download needs additional memory. The website hosts code, hashes and measurements. The weights come from [Amazon's pinned release](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26).

The [device policy](../docs/window-policy.mjs) is a **post-study heuristic**. For one call it uses a small slot even when the limit is higher. For repeats it retains a prefix or all blocks. Optional calibration measures the legal alternatives in forward and reverse order on seed 83. It favors a smaller or simpler schedule within 3% of the fastest mean time for the requested count. The selected schedule executes separately on seed 117 or seeds 117, 221 and 397. Timings stay in the tab and are reused only at the same limit. The receipt shows preparation, calibration and total elapsed time. The hosted arms were fixed in advance and do not establish an advantage for this controller.

## Limits and reproduction

* Runs used Chrome 158.0.8127.88 with NumPy 2.5.5 on Linux. Two orders on one server per panel are insufficient for a device population estimate. OS caches may be warm. Reads count bytes returned by file operations. Physical SSD traffic, process RSS, page cache and WebCrypto buffers were not measured. The cap applies only to execution linear memory per worker.
* All 2,304 projections across eight methods and two orders passed exact comparison on each of 8,192 output values with the original browser computation. Input, output and original weight digests are recorded. This tests identical inputs within a case. See the [cross-machine replay](compact.md#replay) for the distinction between input drift and arithmetic drift.
* The frontier question remains open. These measurements cover one expert at a time. They cannot predict complete Ergo memory, answer quality, tokens per second or a win against llama.cpp. A useful next test is a routed sequence under a shared cap across experts with eviction, real reuse distances and a held-out device.

With the project installed, run the first three commands offline. The Chrome checks need Playwright. The online browser test downloads both demo paths, and hosted collection requests about 1.09 GB for depth or 2.54 GB for routed. Use the frozen [trial revision](https://github.com/rudycelekli/pagemoe/tree/1ae1b643d6fab814f36732a3253bc170e38ce298) for the kernel and measurements.

```sh
python -m research.window_report
node tests/check_window.mjs
python -m unittest discover -s tests -p test_window_report.py
python tools/check_window.py --fetch
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.window_trial --fetch --study depth --record /tmp/depth.json
```

Rebuild with `sh integrations/live/window.sh` using Rust 1.99.1 and wasm32-unknown-unknown. The report verifies frozen trial and code hashes. Use `node tools/window_manifest.mjs /path/to/interleaved-expert40.bin` with the original raw page layout to regenerate the published manifest.
