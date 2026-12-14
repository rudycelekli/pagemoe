# Running a checkpoint larger than physical memory

[Explore the trials and disk planner](https://rudycelekli.github.io/pagemoe/#scale) · [Linux evidence](../docs/scale.json) · [Laptop evidence](../results/qwen3-8b-laptop.json) · [Code](scale.py)

**Qwen3 32B returned “Paris” on a four-vCPU Linux runner with 16.76 GB of RAM.** The 4-bit weights alone occupied 18.43 GB. PageMoE read blocks through a reusable 16 MiB buffer. The first emitted token arrived in 56.37 seconds with a wide prompt pass and in 75.58 seconds with the previous width. At this speed the result demonstrates feasibility. We would choose a smaller model for interactive chat.

## What changed

The [previous experiment](adaptive.md) chose how many readers could fetch an individual block. The new question was how much useful work a decoder could get out of each block before discarding it. PageMoE can now apply the same loaded rows to up to 64 prompt positions in groups of at most eight. It keeps the causal attention mask and original four-lane FP32 reduction. It still evaluates the full dense model. Every new autoregressive step after the prompt requires another weight scan, including the step that predicts a stop token.

The loader indexes each matrix component by its own file, offset, shape and stride. Qwen3 32B actually has a projection whose components span two files. Such blocks take the general reader path. There is no need to concatenate shards or write a second copy of the checkpoint. The Linux x86 build also gained SSE2 unpacking and vector arithmetic in the second experiment. The underlying principles of blocking, vectorization and out-of-core inference are established techniques. The contribution is this implementation, its resource controls and the reproducible comparison on real weights.

## Experiment A · One-word question

[Run and logs](https://github.com/rudycelekli/pagemoe/actions/runs/49203557307) · [Exact benchmark version](https://github.com/rudycelekli/pagemoe/blob/7b59f3cf0ade2a856f0a3523ddd42fe59e9ba4f4/research/scale.py)

The prompt was “What is the capital of France? Answer in one word.” The 24 input positions took three passes at width eight and one at the wider setting. There was a two-token output limit. Both settings returned “Paris” on 8B and 32B, and “Paris.” on 14B. For 32B, stopping required a further 20.77 seconds beyond the first token. Initial staging took 105.27 seconds and local loading took 26.48 seconds before inference.

| Qwen3 | Prompt width | First token, s | Total, s | Logical reads, GB | Process peak, MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 8B | 8 → 32 | 12.36 → 12.20 | 14.96 → 14.80 | 16.33 → 8.51 | 179.2 |
| 14B | 8 → 64 | 21.66 → 21.54 | 26.15 → 26.05 | 30.60 → 15.74 | 308.1 |
| 32B | 8 → 64 | 75.58 → 56.37 | 96.31 → 77.15 | 71.09 → 35.98 | 436.6 |

The tables show width eight first for readability. **The wide setting ran first in both Linux studies.** Each setting ran once. The comparisons do not control for cache order, CPU load or different reader choices. They cannot establish a population speedup. The 8B and 14B results show why cutting requested bytes does not necessarily cut latency proportionally.

## Experiment B · Six-token sample

[Run and logs](https://github.com/rudycelekli/pagemoe/actions/runs/49204342722) · [Exact benchmark version](https://github.com/rudycelekli/pagemoe/blob/1d1f53a42e6af114affcb3ec744a9b24e29d4a07/research/scale.py)

The prompt was “Count from one to five in English. Use words separated by commas.” We stopped after six output tokens to observe several decode intervals. This limit can truncate a correct answer. This experiment used a different prompt, build and runner from experiment A. It cannot isolate the effect of SSE2. The table shows requested data alongside Linux process storage counters, which can remain zero when the OS supplies cached data.

| Qwen3 | Setting | First token, s | Decode tok/s | Total, s | Requested GB | Storage GB | RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8B | Width 8 | 11.30 | 0.707 | 18.37 | 37.26 | 0.00 | 179.0 |
| 8B | Auto | 10.93 | 0.710 | 17.98 | 25.54 | 0.00 | 179.0 |
| 14B | Width 8 | 30.99 | 0.313 | 46.97 | 69.51 | 0.00 | 307.6 |
| 14B | Auto | 28.61 | 0.313 | 44.60 | 47.22 | 0.00 | 307.6 |
| 32B | Width 8 | 130.04 | 0.026 | 322.31 | 160.60 | 127.86 | 435.9 |
| 32B | Auto | 73.51 | 0.049 | 175.26 | 107.94 | 47.86 | 435.9 |

On 32B, the 26-position prompt took one pass in automatic mode and four at width eight. Six emitted tokens took 175.26 s versus 322.31 s, a 45.6% difference in this one pair. Linux reported 47.86 GB versus 127.86 GB of storage reads. The OS cache state and the fixed execution order could affect both the storage counters and speed. Even at 0.049 tokens/s, each additional token took about 20 seconds. This remains far from interactive. All three models reached the six-token limit after counting through three. All six outputs agreed with the independent greedy-ID calculation for their respective models.

## Experiment C · A laptop with more available RAM than free disk

[Mac benchmark](laptop.py) · [Raw outputs](../results/qwen3-8b-laptop.json)

On an Apple M4 Pro with 24 GiB RAM, the internal disk could not accommodate the 4.62 GB download plus the safety reserve. We explicitly chose a memory-only download of Qwen3 8B. Download and verification took 164.2 seconds. The inference process peaked at 4.46 GiB RSS. The OS remained free to swap. This is a different storage mode from both Linux studies.

Two prompts ran twice per width with mode order reversed in the second round. All 34 paired IDs matched. The writing task used 16 output tokens. Pooled decode rates were 3.01 tokens/s at width eight and 3.37 tokens/s at width 32. The one-word prompt emitted one token per run, so its decode rate is undefined. Total time over all four replies per width was 24.45 s at width eight and 24.68 s at width 32. We have no evidence of an overall laptop speedup. Decode uses a single position either way.

## How to interpret the measurements

- Hardware for each Linux run was a separate standard GitHub-hosted Linux x86-64 VM with four logical CPUs. RAM is the total seen by the guest. GB denotes decimal bytes and GiB and MiB denote binary units. Process RSS includes Python, tokenizer, KV, buffers and activations. It excludes much of the filesystem cache and does not establish a minimum RAM requirement.
- Each Linux process loaded and verified the local checkpoint once before both runs. The clock starts before tokenization. First token means the first emitted ID. Total includes stopping. Decode tokens/s counts the intervals from first to last emitted ID. Peak RSS is the process lifetime high-water mark through each measurement. The downloader and the subsequent reference calculation are outside inference timing.
- Logical reads count bytes requested by the weight window, including embedding rows, quantization data and cache hits. They exclude setup. The Linux read-bytes counter is the operating system's process accounting, which can include readahead. It is not a direct measure of physical device bandwidth or wear.
- A [separate NumPy implementation](scale_reference.py) recomputes the complete prompt plus the emitted prefix without the native matrix kernel or KV cache. It independently unpacks the row codes, applies causal attention and compares greedy IDs. It shares the verified index, tokenization, configuration and vector data. Only emitted IDs are checked, not the stop decision or every logit. The tasks are public smoke tests, not model-quality benchmarks.
- The two Linux runs each downloaded all three pinned models, about 31.38 GB per study, to disposable runner storage. No model weights are in the repository. The Mac benchmark downloaded the 8B checkpoint separately. Energy and human time were not metered.

## Use the engine

Install from the [quick start](../README.md#quick-start). For parallel readers on Linux use a fresh GCC OpenMP build. The fit check needs no network. Select the model explicitly.

```sh
pagemoe fit
pagemoe fit qwen3-32b --cache .cache --json
pagemoe chat qwen3-8b --cache .cache --auto --stats
```

With two different mounted filesystems, give the second cache an existing directory. Repeat both paths when reusing the checkpoint. The planner accounts for existing files, leaves a 512 MiB reserve per drive receiving files and minimizes new bytes on the second drive. It places whole files. A single 8B weights file must fit on one drive. The downloaded files are checked against pinned SHA-256 digests. The initial fit check validates sizes only.

```sh
pagemoe fit qwen3-32b --cache .cache --spill /Volumes/External/PageMoE
pagemoe chat qwen3-32b --cache .cache --spill /Volumes/External/PageMoE --auto --stats
```

Auto mode uses estimated available memory, including a cgroup v2 limit when exposed at the Linux cgroup root. Below 256 MiB available it declines to start. Starting at 256 MiB, 512 MiB and 1 GiB, the buffer and prompt width are respectively 1 MiB and 8, 2 MiB and 16, and 4 MiB and 32. At 2 GiB or more it uses 16 MiB and 64 if model bytes exceed half the estimate, otherwise 8 MiB and 32. It can shrink the buffer between forward passes, grows it only at request boundaries and uses observed layer times to adjust reader concurrency. These are heuristics, not a hard memory bound. The OS, active KV and other workloads can change available memory.

To reproduce the second measurement on cached files, use the commands below. The optional Mac test downloads 8B into RAM again. It requires sufficient available memory and does not populate the disk cache.

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE python -m research.scale qwen3-32b
VECLIB_MAXIMUM_THREADS=1 python -m research.laptop --fetch
```

[Pinned 8B source](https://huggingface.co/mlx-community/Qwen3-8B-4bit/tree/545dc4251c05440727734bcd94334791f6ab0192) · [14B](https://huggingface.co/mlx-community/Qwen3-14B-4bit/tree/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4) · [32B](https://huggingface.co/mlx-community/Qwen3-32B-4bit/tree/bcaaf7f538adf166c1080a2befdb4f6019f66639)
