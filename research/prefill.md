# Fewer weight scans before the first token

Gradia Labs · 13 December 2026 · [Replay the responses](https://rudycelekli.github.io/pagemoe/#speed) · [Raw timestamps](../docs/prefill.json)

## What changed

Previously every prompt position triggered a separate pass over the packed transformer matrices. The new [CPU kernel](../pagemoe/tile.h) decodes four weight values at a time and reuses them across up to eight positions. It never expands the whole matrix. For example, a 44-token Qwen3 prompt now needs six passes over each transformer projection. This counts logical matrix traversals. It does not measure physical memory or disk traffic.

The [decoder](../pagemoe/qwen.py) advances one layer across a small block of tokens, rotates keys and queries using shared angles, then restricts attention to the history visible at each position. Only the final prompt position needs vocabulary logits. After prefill, tokens are generated sequentially. The Arm NEON path also handles single-token projections. Other CPUs use portable C for tiles and the earlier kernel for one position. This implementation targets the five dense CPU checkpoints. The browser and Ergo paths are separate.

Tiling and SIMD are established techniques. The contribution here is an inspectable implementation that works directly on these 4-bit and 8-bit checkpoints, preserves four-lane summation order, composes with prefix reuse and can be checked against its original kernel.

## Paired measurements

One Apple M4 Pro with 24 GiB. Two distinct prompts, two rounds, twelve generated tokens each. Each model was loaded once and both modes warmed up. The order alternated across prompts and rounds. Both modes used the same Python driver and Apple row dispatch. Each prompt was independent, with no prefix reuse. Tile 0 runs the original packed C kernel one token at a time. Tile 8 combines prompt tiling with NEON. The comparison measures their combined effect.

| Model | First token, original → new | Ratio | Decode, tokens/s | 12 tokens, original → new |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 1,460 → 313 ms | 4.66× | 33.0 → 38.7 | 1.80 → 0.61 s |
| Qwen2.5 0.5B | 1,920 → 535 ms | 3.59× | 20.1 → 32.7 | 2.79 → 0.87 s |
| Qwen2.5 Coder 0.5B | 1,884 → 626 ms | 3.01× | 22.3 → 24.7 | 2.38 → 1.08 s |
| Qwen3 0.6B | 1,888 → 526 ms | 3.59× | 12.8 → 20.1 | 2.72 → 1.05 s |
| DeepSeek R1 Distill Qwen 1.5B | 3,712 → 1,395 ms | 2.66× | 5.4 → 10.6 | 5.75 → 2.58 s |

Each cell reports a median of four trials per mode. Ratios use unrounded medians. Time to first token includes tokenization and excludes loading. Decode speed uses the eleven intervals after the first token. The replay reconstructs text from the saved token IDs and shows it at the original timestamps. It runs no inference.

The tiled path reached the first token and finished the twelve-token sample sooner in all 20 pairs. It decoded more slowly in two Coder pairs. All 240 generated IDs agreed. This is a small timing test on one machine under variable load. The answers are fragments. It cannot establish general quality, low-end speed or a ranking against other runtimes. Do not multiply these ratios by the [prefix experiment](batching.md) or the earlier serial vs parallel results.

## Reproduce offline

After [installing the runtime](../README.md#quick-start), fetch only the models you want. Check each model's terms first. All five together need about 2.1 GB of downloads.

```sh
pagemoe ask smol --cache .cache --tokens 2 "Hello"
python -m pagemoe.prefill smol --resume .cache/pilot > pilot.json
```

With all five cached, run the entire comparison and replay earlier independent checks.

```sh
python -m pagemoe.prefill smol qwen3 coder qwen25 deepseek --resume .cache/pilot > speed.json
PYTHONPATH=. python tools/check_prefill.py
```

Resume saves one validated report per completed model in local JSON. An interrupted model restarts from its warm-up. Repeating the command reuses completed reports, even if the original weights are no longer present. Changing the prompt suite, token limit, rounds, model revision, relevant source files or compiled extension invalidates the saved comparison. Keep the directory on the same host. Use a new directory or omit the option to collect fresh timings. Checksums detect accidental edits and are no guarantee of provenance.

For an individual request, use `pagemoe ask smol --directory .cache/smol --verify "Tell a short story"`. Verification reruns the prompts independently with the original kernel and checks generated IDs. The `--tile 0` option restores that kernel for chat, ask and qwen. Values 1 through 8 set the maximum number of prompt positions per pass.
