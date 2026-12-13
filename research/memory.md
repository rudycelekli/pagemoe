# Local inference with a bounded weight buffer

[Interactive results](https://rudycelekli.github.io/pagemoe/#memory) · [Reader](../pagemoe/window.py) · [Decoder](../pagemoe/qwen.py) · [Batch scheduler](../pagemoe/batch.py)

We asked two questions. How far can we reduce the peak memory of a working CPU decoder while preserving its tokens? If the price is reading weights repeatedly, how much traffic can several independent answers share?

## Experiment 1 · Five models, 20 fresh processes

[Measurements and public token IDs](../docs/memory.json) · [Harness](memory.py)

We ran two short prompts per process on an Apple M4 Pro with 24 GiB of unified memory. The control memory-maps the whole verified file. The candidate reads packed rows through one reusable 8 MiB buffer. Both use the same eight-position prompt kernel and greedy decoder. Each cell shows **mapped → buffered**.

| Dense checkpoint | Median peak RSS, MiB | First token, seconds | Decode, tokens/s | Matching IDs |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 223.9 → 97.4 | 0.43 → 0.53 | 33.1 → 21.7 | 50/50 |
| Qwen2.5 0.5B | 378.3 → 119.9 | 0.73 → 0.88 | 21.5 → 13.7 | 38/38 |
| Qwen2.5 Coder 0.5B | 379.7 → 116.0 | 0.91 → 1.10 | 18.4 → 10.4 | 38/38 |
| Qwen3 0.6B | 493.1 → 179.1 | 0.81 → 0.98 | 13.2 → 8.7 | 38/38 |
| DeepSeek R1 Distill Qwen 1.5B | 1,126.8 → 175.5 | 1.60 → 1.92 | 6.9 → 4.5 | 64/64 |

**Peak process memory fell on all five models and so did decode speed.** We keep whole-file mapping as the default. The low-memory mode is useful to investigate when the observed process working set matters more than speed. Repeated reads can be especially expensive when the checkpoint exceeds available system memory.

### What the measurements mean

- Each mode ran twice. We reversed process order and prompt order in round two. Each process loaded a verified local checkpoint and ran the parcel and Python prompts, up to 16 new tokens each. No warm-up in this experiment. The OS file cache was uncontrolled. Major faults were concentrated in the first mapped runs. Load times should be interpreted cautiously.
- Peak RSS is the lifetime high-water mark reported by the OS, including Python, tokenizer construction, checksum verification, weights, activations and KV state. Read-only mapped pages can be reclaimed. Buffered file data may remain in the system cache outside RSS. **These results cannot establish minimum machine RAM or a reduction in total system memory.**
- The peak and load figures are medians over two processes. Generation metrics use the four individual prompt trials per mode. First token includes tokenization and prompt processing, excluding model load. Decode rate is the reciprocal of the mean inter-token gap. A one-token response has no measurable decode rate.
- Token matching counts the repeated trials. Each of the two prompts was evaluated twice. We checked the complete generated ID sequence up to EOS or the length cap, input IDs and termination reason. The DeepSeek distillation exhausted the cap on both prompts. These comparisons test the implementation, not answer quality or full-size DeepSeek or Ergo inference.

### How the buffer works

The loader verifies the pinned SHA-256 in chunks, parses tensor offsets and retains small one-dimensional vectors. It reads embedding rows by token ID. For a projection it divides the buffer size by the combined byte width of one packed row, its scales and biases. That determines how many complete rows fit. Each refill reads those three ranges from the same open file, calls the existing CPU kernel and places each tile of output in order. It never writes a converted checkpoint.

Only the packed matrix buffer is capped. The memory budget excludes vectors, gathered embeddings, outputs, KV state, tokenizer, interpreter and OS cache. The same handle is reused after verification. Use immutable trusted files and one decoder per caller. The window counters track requested matrix and embedding bytes and successful read calls during inference, excluding verification, headers and fixed vectors. For example the DeepSeek process requested **30.73 GB in 22,914 reads** for two prompts. Repeated reads can hit cached pages. Physical SSD traffic was not measured.

## Experiment 2 · Share one weight scan across four answers

[Raw pairs](../docs/lanes.json) · [Harness](lanes.py)

Four short coding prompts, up to eight tokens each, the same 8 MiB window in both modes. The control already reuses common prompt prefixes with one KV allocation. The candidate sorts by token IDs and copies computed prefix states within each group. It defers the last prompt position until every lane is ready, then runs a single tiled projection over the active sequences at each step. Position, attention and stop decisions stay separate. Finished requests leave the active group and responses return in original order.

Each model ran a short warm-up, then one sequential and one four-lane batch in each order. The table reports median wall time over two batches per mode, including tokenization, KV allocation and decoding. Extra KV is the difference between explicitly allocated array payloads. This experiment targets batch throughput. The first answer can wait longer.

| Model | Sequential | Four lanes | Fewer packed bytes | Extra KV, MiB |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct-8bit | 2.09 s | 1.98 s | 54.4% | 6.9 |
| Qwen2.5-0.5B-Instruct-4bit | 4.96 s | 4.03 s | 55.8% | 3.6 |
| Qwen2.5-Coder-0.5B-Instruct-4bit | 4.56 s | 3.94 s | 55.8% | 3.6 |
| Qwen3-0.6B-4bit | 5.39 s | 4.79 s | 54.4% | 22.5 |
| DeepSeek-R1-Distill-Qwen-1.5B-4bit | 19.04 s | 17.23 s | 56.8% | 4.5 |

All 40 paired continuations matched across 320 generated IDs. The amount of packed data requested fell in every pair. Four lanes finished sooner in eight of ten pairs. The second SmolLM2 and Coder rounds were slower. The DeepSeek four-lane runs took 10.84 and 23.62 seconds under varying system load. Two rounds are insufficient to predict speed on a different workload.

## Reproduce locally

Install from [source](../README.md#quick-start). A cache must contain the pinned files in `.cache/MODEL`. Use `pagemoe chat smol --cache .cache` followed by `/quit` to prepare one model. Repeat for any other model you want. The experiments themselves run offline. Use a subset of the model names to run with less disk space.

```sh
export VECLIB_MAXIMUM_THREADS=1
python -m research.memory smol qwen25 coder qwen3 deepseek > local-memory.json
python -m research.lanes smol qwen25 coder qwen3 deepseek > local-lanes.json
python -m unittest discover -s tests -q
```

The memory harness requires macOS or Linux. This run used Python 3.9.6, NumPy 1.26.4 and tokenizers 0.22.1 under variable concurrent load. The single-request experiment preceded the addition of shared decode lanes. The single-request path still uses the same math. Generated inputs, outputs, per-process peaks and timings are in the linked data. These are development runs on one computer. Longer held-out tasks, hardware with genuinely scarce RAM and cold storage measurements remain open.

### Decision

Keep both features opt-in. Use `--window-mib 8` with `--directory` or `--cache` for a smaller resident process. Try `--lanes 4` with `ask` for four simultaneous continuations. Each lane needs separate KV storage. Group size cannot exceed the selected tile width. The CLI reports KV payload and window counters before optional verification. `--verify` repeats every prompt separately with the original kernel, using the selected storage path. The separate memory comparison checks across storage paths. Omit both flags to return to the mapped, single-answer default.
