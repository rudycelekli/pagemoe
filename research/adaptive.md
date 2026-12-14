# Can PageMoE switch readers during generation?

[Interactive comparison](https://rudycelekli.github.io/pagemoe/#adaptive) · [All 72 replies](../docs/adaptive.json) · [Controller](../pagemoe/adaptive.py) · [Benchmark](adaptive.py)

**The largest repeatable saving on Qwen3 4B came from reusing an exact prompt prefix.** The adaptive controller alone cut aggregate time by 7.4% relative to standard reads on this run. It lost to standard reads in the second round. With reuse enabled, a fixed eight readers finished about 2% sooner than the adaptive controller in aggregate. Two rounds are too few to establish a consistent advantage.

The [previous study](readers.md) found that concurrent reads could lose under load. Here we ask whether the decoder can choose a mode from timings it observes while answering. We test scheduling and reuse separately so that a reduction in work is visible.

## Results on an Apple M4 Pro with 24 GiB RAM

Each round comprises one creative prompt and two questions about the same short note. Time is in seconds. Total sums both rounds. First is the median time to the first emitted token across six replies. Decode speed pools inter-token intervals. RSS is the median process high-water mark across two processes. GB counts requested packed bytes across six replies.

### Qwen3 4B

| Readers | Reuse | Round 1 | Round 2 | Total | First | Decode tok/s | RSS MiB | GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | Off | 15.67 | 13.42 | 29.09 | 3.90 | 3.31 | 204.2 | 138.68 |
| Eight | Off | 15.43 | 15.17 | 30.59 | 4.25 | 3.49 | 195.9 | 138.68 |
| Adaptive | Off | 12.27 | 14.67 | 26.94 | 4.03 | 4.39 | 204.4 | 138.68 |
| Standard | On | 11.71 | 11.33 | 23.04 | 1.50 | 3.37 | 191.7 | 114.15 |
| Eight | On | 9.31 | 8.61 | 17.92 | 1.31 | 4.95 | 193.1 | 114.15 |
| Adaptive | On | 8.98 | 9.29 | 18.27 | 1.32 | 4.76 | 193.5 | 114.15 |

On the last question, 34 of 49 input positions matched the previous prompt. Mean first-token latency across the two adaptive runs fell from 4.04 s to 1.32 s with reuse. The model returned “Red.” and “Friday.” for the two factual questions. It hit the length limit on the writing prompt.

### DeepSeek R1 Distill Qwen 1.5B

| Readers | Reuse | Round 1 | Round 2 | Total | First | Decode tok/s | RSS MiB | GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | Off | 6.64 | 6.78 | 13.43 | 1.19 | 8.70 | 179.3 | 78.73 |
| Eight | Off | 5.38 | 6.07 | 11.44 | 1.22 | 12.34 | 180.5 | 78.73 |
| Adaptive | Off | 5.73 | 7.03 | 12.75 | 1.35 | 10.40 | 178.7 | 78.73 |
| Standard | On | 5.76 | 6.14 | 11.90 | 0.43 | 8.39 | 178.0 | 72.83 |
| Eight | On | 4.85 | 5.38 | 10.23 | 0.40 | 10.98 | 180.0 | 72.83 |
| Adaptive | On | 5.32 | 4.82 | 10.14 | 0.46 | 11.68 | 178.2 | 72.83 |

DeepSeek reused 33 positions on the last question and exhausted the 12-token limit on all three tasks. Neither factual answer appeared within that limit. The small timing gap between the two fastest configurations is inconclusive.

Every output agreed with the standard mode on its respective model. There are only six distinct model/prompt combinations. The 72 replies repeat these combinations across settings and rounds. Agreement checks the runtime. It cannot establish model quality.

### Smaller buffer check

Qwen3 4B also returned “Mars” with a 1 MiB window. The [CLI verification](../results/adaptive-1mib.json) checked both emitted IDs against the original untiled decoder. Peak RSS was 177.8 MiB and requested packed data was 10.88 GB for this one reply. The different kernels and tile sizes in this check make it unsuitable for attributing speedups to the controller.

```sh
pagemoe ask qwen3-4b --directory .cache/qwen3-4b --window-mib 1 --adaptive --verify --tokens 4 "Which planet is known as the Red Planet? One word."
```

## What the engine observes

The controller uses elapsed transformer layer time. Every dense checkpoint in this experiment repeats the same projection shapes at each layer. For each tile width separately, the controller runs six successive **required** layers with reading modes S, P, P, S, S, P. S fills the window first. P uses up to eight readers, limited by the available native implementation and visible CPU count. Each reader fills a disjoint section of the same packed-weight buffer and starts computing its rows. On systems with fewer than two supported readers PageMoE keeps standard reads.

Both modes use the same arithmetic. The faster median must beat the current choice by more than 8% for the policy to switch. Otherwise the previous choice stays in place. A new comparison starts after 128 ordinary layers or when at least three of the latest four take more than 1.4 times the reference median. The vocabulary projection uses the current choice and stays outside the samples. The last twelve decisions per width are available in the JSON trace. The controller starts fresh with each decoder.

This samples real work without an extra generation pass. It can still cost time when a sampled mode is slow. Width one generally corresponds to decoding, but it can also be the last position of a prompt. Timings include attention, memory stalls, operating system scheduling and computation. They cannot identify the cause of a slowdown. The buffer size is fixed. The controller does not directly measure available RAM, change model precision or predict physical disk bandwidth.

## Why prompt reuse is a separate switch

With `--reuse-mib 32`, chat keeps one KV allocation and the token IDs of the preceding prompt in the current process. The next prompt can reuse only its exact leading token matches. The decoder always evaluates the final input position again to obtain the next prediction. It never appends the previous answer as new context. A cancelled generation invalidates the reusable prefix. Use one session per user, and type `/clear` to drop the references. This does not securely erase memory.

The retained KV budget includes space for the requested output length. When a request exceeds that capacity the decoder releases its previous cache and allocates ordinary temporary KV for the request. Lower `--tokens` if the reservation prevents reuse. On Qwen3 4B a 32 MiB budget fits 113 positions, including reserved output. The decoder's combined prompt and output limit remains 1,024. Weights, tokenizers, process overhead, temporary tensors and OS caches use additional memory.

## Reproduction

Install from the [quick start](../README.md#quick-start). Use macOS or a Linux GCC OpenMP build and at least eight visible CPUs to reproduce the eight-reader comparison. Chat runs with fewer supported readers as well. Cache the two checkpoints with `pagemoe chat MODEL --cache .cache --adaptive` and exit with `/quit`. The experiment uses local files only.

```sh
VECLIB_MAXIMUM_THREADS=1 python -m research.adaptive qwen3-4b deepseek > adaptive-local.json
python -m unittest discover -s tests -v
```

Two rounds, six modes, one fresh process per mode and round for each checkpoint. Each process runs the same three prompts in order with greedy decoding, tiles of up to eight positions, no prompt lookup and a 12-token output limit. The second round reverses mode order. The first task is original writing. The last two questions use the same depot log. The repeated prompt is intentional. This small public test is exploratory. It has no hidden holdout.

The benchmark validates inputs, output IDs, decoded text, stop conditions, timestamps, requested bytes, prefix length, layer visits and buffer limits. Load and local file verification occur before timing. OS caching is uncontrolled. Requested bytes can be served from RAM. Peak RSS includes startup. We did not measure energy or SSD traffic. This experiment cannot establish a minimum RAM requirement, speed on another machine, or full-model Ergo performance.

## Decision

Keep both features opt-in. Omit `--reuse-mib` to disable cross-prompt reuse. Omit `--adaptive` and specify `--window-mib 8` to return to standard buffered reads. The implementation combines established scheduling and exact prefix caching techniques. The research artifact is the per-width controller, its layer accounting and a fully replayable comparison against both fixed alternatives. A future evaluation should include sustained cold-cache reads on low-RAM hardware, controlled competing load and unrelated long prompts.
