# PageMoE 0.2 · what ran

13 December 2026 · Apple M4 Pro, 24 GiB · research preview

The four experiments below answer different questions. None is a measure of production Amazon Ergo throughput. [Interactive site](https://rudycelekli.github.io/pagemoe/) · [Original investigation and related work](research.md)

## 1. Can we read fewer bytes on real Ergo weights?

**Yes for five final prompt positions in the first routed layer.** One prompt was reused from the first experiment. The four additions cover code, arithmetic, Spanish and fiction. They are public regression cases. We have no protected holdout or later-layer results.

[Raw C benchmark](suite.json) · [Probe](../pagemoe/suite.py) · [Kernels](../pagemoe/cpu.c)

| Prompt | Active / 32,768 | Original down MiB | Paged down MiB | Paged reads | Dense C ms | Paged C ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compiler | 637 | 136 | 6.15 | 870 | 9.59 | 1.03 |
| Python | 1,333 | 136 | 10.66 | 1,461 | 9.97 | 1.78 |
| Arithmetic | 816 | 136 | 7.44 | 1,024 | 10.17 | 1.25 |
| Spanish | 693 | 136 | 6.64 | 915 | 10.08 | 1.26 |
| Story | 1,265 | 136 | 10.34 | 1,409 | 10.42 | 1.50 |
| Pooled | 4,744 | 680 | 41.23 | 5,679 | 9.84 | 1.40 |

The time columns are medians across the per-expert medians, in milliseconds per **down projection**. One warm-up and five timed trials per method, alternating order. Both C kernels include local warm file reads and arithmetic. The paged timing also includes building the row list. Normalization, packing, prefill, networking and the up projection are outside the timer. The baseline is our single-threaded C implementation. Optimized third-party kernels, cold flash, end-to-end throughput and physical SSD bytes were not measured.

**Accounting.** Across 40 expert calls (35 distinct experts), file payload fell by 93.94% for down projections. Adding the unchanged 680 MiB of up matrices gives 721.23 MiB versus 1,360 MiB, a 46.97% reduction for routed pairs. Reads rose from 80 to 5,679 for the downs. A cold admission reads the original and writes 17 MiB for each distinct down matrix. The benchmark creates and discards one layout per distinct expert. Reuse across a real decode workload is still unknown.

**Method.** Each prompt uses its own causal attention and positions, sharing a single read of prefix matrices. For each prompt we selected all eight experts at the final position of layer 1, using the [pinned Amazon MXFP4 checkpoint](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26). Dense NumPy up activations are held fixed for both C down kernels. The C reader gathers only nonzero 4 KiB channels and the distinct 8 KiB scale rows they touch. Each scale row covers 32 input channels. E2M1 codes and E8M0 bytes survive transposition unchanged. The runtime uses the native fast path for one-row products, with NumPy fallback for batches. Reduction order can affect low bits and subsequent routing.

All normalized outputs agreed with the independent dense NumPy calculation within absolute tolerance 2e-4 and relative tolerance 2e-5. The worst absolute differences were 1.53e-5 (dense C) and 9.54e-6 (paged C). The [first probe](research.md) additionally sampled both projections against BF16. Scale reads explain why the previous compiler result was 10.49 MiB and this one is 6.15 MiB.

To repeat, install in editable mode with a C compiler. Review [Amazon's terms](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md). Allow about 3 GB of HTTP payload plus retries and space for two temporary 17 MiB files with headroom. The raw report contains all input IDs, row IDs and timings. Use a new journal name.

```sh
python -m pip install -e '.[text]'
VECLIB_MAXIMUM_THREADS=4 python -m pagemoe.suite --fetch --journal trials.jsonl > run.json
```

## 2. Can the decoder run without a local checkpoint?

[Six greedy IDs](../results/range.json) matched the [tiny architecture reference](../results/parity.json) on input 2, 42, 123. A 64 MiB cache retained about 16 MiB of fetched payload, including only the accessed embedding rows. A complete tiny checkpoint is about 50 MB. This is a random architecture fixture. It cannot answer questions.

The reader checks HTTP 206 and Content-Range. The budget reserves requested payload before each range attempt and maximum lengths for config and index. It excludes protocol overhead, redirects and transport buffering. This is not a billing limit. The cache limit covers retained raw slices. Python, converted weights, activations and KV memory require additional RAM.

**Privacy** · A remote server can infer token IDs from embedding row offsets and observe routing. Only use public test prompts. Use trusted offline files for sensitive work. Pinned ranges use HTTPS and structural validation without independent per-range cryptographic hashes.

**Why full Ergo is difficult** · One position from an empty cache entails approximately 59.87 GB just for the required tensor payloads in our runtime. The estimate adds 1,375,929,344 bytes for block 0, 63 × 860,325,888 for routed blocks, the 4 GiB LM head and one embedding and final norm. More prompt tokens can select additional experts. The CLI supports experimental range loading of the official layout, but we have not completed a full-size decode. A small cap will stop before generation. Running against a fast local SSD is preferable to repeatedly fetching tens of GB over the internet.

## 3. Does native Qwen produce the same tokens?

The [4-bit Qwen3-0.6B checkpoint](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) uses affine groupwise weights, SiLU, GQA and a tied embedding. PageMoE evaluates packed weights directly with a separate CPU kernel. It applies the non-thinking template and limits the combined context to 1,024 tokens. This path does not use Ergo's zero skipping.

[22/22 greedy choices](../results/qwen-reference.json) including termination tokens agreed with a Transformers model expanded from the same quantized weights. Maximum absolute logit difference was below 0.000094. Two responses terminated and one was truncated to ten choices. This tests implementation parity on three prompts, not knowledge or reasoning quality.

[One CLI run](../results/native-qwen.json) with the France question measured 538,607,616 bytes maximum RSS via macOS /usr/bin/time -l, about 514 MiB. The first output took 3.47 s after loading, plus 15.59 s for fetching and loading. Python 3.9.6, NumPy 1.26.4. Memory and time depend on prompt length and machine.

```sh
# Optional reference requires PyTorch, Transformers and several GB of RAM.
python -m tools.qwen_reference
```

## 4. What happens in the browser?

The [browser worker](model.js) computes the five-layer [SparseTransformer](https://huggingface.co/AntonKorznikov/SparseTransformer) architecture trained on TinyStories. See the [original model](https://github.com/AntonKorznikov/SparseTransformer/blob/5a52813c0906278d89788985e54245f7bf0342dc/model_transformer.py). The M=8, K=8 model has 2,048 channels per layer. A layer may keep fewer than eight positive values. We count only positive values. The full model is resident. Skipping values reduces multiplication work inside the output projection, without reducing the model download. Dense checking adds work.

The worker verifies SHA-256 for both downloads, directly reads fixed float offsets in the pinned archive, and never executes pickle. The [independent PyTorch implementation](../tools/story_reference.py) uses the same input tensors and tokenizer file, separate attention and a full dense projection. [Four test prompts](../results/story.json) gave identical first prediction active sets and 112/112 matching generated IDs in Chrome. These tests use greedy decoding. A small story model can repeat itself or give incorrect facts.

```sh
# Requires torch and tokenizers. Rewrites the story reference file.
python -m tools.story_reference
# Requires Playwright for Python and Chrome. Each test downloads ~131 MB.
python tools/check_browser.py https://rudycelekli.github.io/pagemoe/
```

## 5. How quickly does Qwen respond?

[Performance dashboard](https://rudycelekli.github.io/pagemoe/#speed) · [Raw measurements](response.json) · [Runner](../pagemoe/bench.py)

Run `python -m pagemoe.bench --fetch` or use `--directory .cache/qwen` for offline runs after caching. Three prompts × three rounds per mode, alternating order after a warm-up in each mode. Apple dispatch partitions independent output rows into 16 work units, scheduled by macOS. There is no change to sum order within a row. Other operating systems currently measure the serial path only.

The timer starts before prompt encoding. First token includes prefill. Decode speed is the number of subsequent tokens divided by the interval from the first to last yield. Gaps use the 95th percentile within each response. Reported values are medians across nine responses per mode. Totals include generator completion. These times exclude loading, terminal rendering and network service. The browser separately displays worker timings and nearest-rank p95 gaps for the story model. Optional dense verification in the browser adds compute. Raw data includes a slow parallel trial, and tests ran under ordinary desktop load.

On this M4 Pro the serial and parallel median first-token times were 3,066 and 927 ms. Decode rates were 5.20 and 19.81 tokens/s. The median p95 gaps were 194 and 56 ms. All nine 24-token response pairs matched. First fetch and load was 24.86 s. Peak process RSS was 551,075,840 bytes. The earlier single-question run above used a different prompt and shorter response.
