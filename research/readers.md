# When should CPU workers read their own weights?

[Replay all 24 pairs](https://rudycelekli.github.io/pagemoe/#readers) · [Raw times, token IDs and outputs](../docs/readers.json) · [Native implementation](../pagemoe/reader.h) · [Evaluation and tuner](../pagemoe/readers.py)

On one Apple M4 Pro with 24 GiB of memory, eight readers finished sooner in 23 of 24 paired trials. All 404 paired output IDs matched. **Keep standard reads as the default.** Qwen3-4B took longer to start, and the result for SmolLM2 reversed under load.

## Results with an 8 MiB buffer

Each cell runs from standard to eight readers. Each mode ran four replies per model. Total time sums all four. Decode speed pools the intervals between output tokens. First token is the median of four elapsed times. Peak resident set size (RSS) is the median of two fresh processes, each running two replies.

| Checkpoint | Total seconds | First token, seconds | Decode tokens/s | Peak RSS, MiB | Faster pairs | Matched IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 2.77 → 2.02 | 0.30 → 0.24 | 33.28 → 49.16 | 95.4 → 94.7 | 4/4 | 54 |
| Qwen2.5 0.5B | 4.33 → 2.95 | 0.41 → 0.32 | 20.71 → 35.97 | 117.3 → 118.5 | 4/4 | 58 |
| Qwen2.5 Coder 0.5B | 4.89 → 3.57 | 0.40 → 0.37 | 20.74 → 32.74 | 119.1 → 118.7 | 4/4 | 70 |
| Qwen3 0.6B | 5.36 → 3.19 | 0.31 → 0.24 | 15.48 → 28.40 | 188.6 → 189.3 | 4/4 | 66 |
| DeepSeek R1 Distill Qwen 1.5B | 13.91 → 10.00 | 0.62 → 0.65 | 8.14 → 12.37 | 174.3 → 174.9 | 4/4 | 96 |
| Qwen3 4B | 27.71 → 26.39 | 2.23 → 2.79 | 3.05 → 3.73 | 178.1 → 178.5 | 3/4 | 60 |

**A counterexample.** We repeated SmolLM2 with a 4B experiment running concurrently on the same computer. Eight readers lost all four pairs. Total time went from 6.92 to 8.24 seconds. All 54 paired IDs still matched. The [tuner output](../results/smol-tune-busy.json) keeps standard reads. The two runs had different background workloads, so this observation cannot isolate the cause of the reversal.

## The runtime change

The standard window fills the packed weights, scales and biases for a block, then projects the block. On Apple silicon this projection can already run in parallel. With eight readers, each worker does three positional reads for its own row range and immediately computes those rows. Another worker can still be waiting on data. Each worker writes disjoint slices of one shared buffer. The code preserves per-row accumulation order and the first index on tied maxima. Blocks below 512 rows use a single reader. Embedding lookups still use the original path.

This combines established positional I/O and row partitioning with PageMoE’s packed CPU kernels. The contribution is a working implementation under one fixed buffer budget, paired token traces and a way to decide locally when to use it. We make no priority claim for parallel I/O. We did not isolate the effects of scheduling, fewer Python calls and concurrent reads.

The 4B run requested 160.71 GB of packed data per mode across four replies. Read calls rose from 83,286 to 661,458. Requested bytes are logical reads. File verification scans the checkpoint before timing and can warm the OS cache. Actual SSD traffic was not measured. The buffer excludes model metadata, KV, activations, outputs, tokenizer, OS cache and runtime. A 178 MiB process peak on this computer cannot establish a minimum RAM requirement.

## Protocol and limits

- We selected eight workers after short development probes at four, eight and sixteen on three smaller models. These two writing tasks were separate from the probes. The study is exploratory, with no protected holdout or cross-machine validation.
- Each model ran four fresh processes in standard, parallel, parallel, standard order. Round one used the title prompt followed by the piano prompt. Round two reversed both prompt and mode order. No explicit warmup or cache flush. One request at a time, greedy decoding, eight-position tiles, prompt lookup off, 24 output tokens at most.
- Load time is separate. The clock starts before tokenization. First token means the first emitted token ID. Total includes checking for a stop if the model stops early. Decode speed divides the number of post-first tokens by the time from first to last emitted token, pooled over runs. RSS includes startup and verification.
- Agreement covers two prompts repeated twice on six checkpoints. An end-of-sequence decision has no emitted ID. Several answers hit the output limit. DeepSeek used its allowance on reasoning. Identical output does not establish answer quality.
- The [4B reference](../results/qwen3-4b-reference.json) compares the mapped decoder with independently unpacked weights in eager Transformers on two other prompts. All nine greedy decisions including a stop agreed. The eight-reader decoder also reproduced those decisions. The [offline CLI check](../results/qwen3-4b-ask.json) verifies the Paris answer against the original kernel. Its different tile settings preclude using its timing for the comparison above.

## Run it locally

Follow the [install instructions](../README.md#quick-start). The first command downloads the [pinned 4-bit Qwen3 4B checkpoint](https://huggingface.co/mlx-community/Qwen3-4B-4bit/tree/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25) and tokenizer if missing. Budget 2.28 GB on disk. For a smaller test, use `smol` instead.

```sh
pagemoe chat qwen3-4b --cache .cache --window-mib 8 --stats
# Enter /quit, then run the local comparison
VECLIB_MAXIMUM_THREADS=1 pagemoe tune qwen3-4b --cache .cache
```

The tuner reads a local cache and uses the two public prompts. It prints a suggested command without changing configuration. It checks prompt IDs, generated IDs, decoded text, termination, timing consistency, requested bytes and the window limit. A mismatch aborts the recommendation. The interactive rule requires at least three faster pairs, both rounds faster in total, a combined time reduction of at least 10% and a median first token at most 10% slower. These thresholds were chosen after examining this data. They are heuristics. Repeat under your usual load.

For raw evidence, prepare the named checkpoints first via chat. The harness accepts any subset and runs offline. The last command separately requires the adapter-reference dependencies, more memory and network access for the pinned config.

```sh
VECLIB_MAXIMUM_THREADS=1 python -m pagemoe.readers smol qwen25 coder qwen3 deepseek qwen3-4b > readers-local.json
VECLIB_MAXIMUM_THREADS=1 python tools/adapter_reference.py --fetch --directory .cache/qwen3-4b qwen3-4b
```

**Next test.** Compare standard, parallel and delayed parallel reads under controlled background load, with separate cold and warm storage trials. An exploratory delayed switch on two other prompts was inconsistent under variable load. It remains outside the shipped modes.
