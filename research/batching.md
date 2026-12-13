# One note, five local models

Gradia Labs · 13 December 2026 · [Comparison](https://rudycelekli.github.io/pagemoe/#models) · [Data](../docs/models.json)

## Can a second question skip reading the same note?

Yes, in this small offline test. Give PageMoE several prompts together. It sorts the complete token sequences, stores attention keys and values for a single path and rewinds to the matching prefix before each new prompt. It always evaluates the final prompt token for logits. Generated text never becomes a subsequent user's input. Answers return in the supplied order. A new batch starts fresh.

At most one sequence of KV is allocated, sized for the longest tokenized prompt plus the output limit. The inputs, weights, outputs and scratch space also consume RAM. A matching prefix avoids computing transformer layers for those positions. It does not reduce the initial download. A single prompt has no opportunity to benefit. Separate users and documents should use separate calls.

Prefix reuse and offline scheduling have substantial prior art, including [SGLang and RadixAttention](https://arxiv.org/abs/2312.07104). We contribute a small CPU implementation with auditable per-request accounting, a matched comparison across five quantized checkpoints, and a separate experiment on channel and scale sharing in Ergo. We make no priority claim.

## Results

One Apple M4 Pro, 24 GiB, two paired batches per model after warm-up. Each batch contains three questions about one synthetic note. The same greedy decoder ran independently, then with reuse. We reversed the order in round two. Values are means of whole-batch wall times including tokenization and decoding, excluding model load. Speedup divides the unrounded means. The machine had other activity, including some overlapping validation work. Absolute results varied between runs. These small samples are exploratory.

| Adapter | Download | Independent | Shared | Speedup | Peak RSS | Reference IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [SmolLM2 135M](https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-8bit) | 147 MB | 5.83 s | 2.83 s | 2.06× | 241 MiB | 12/12 |
| [Qwen2.5 0.5B](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit) | 285 MB | 9.25 s | 3.32 s | 2.79× | 392 MiB | 8/8 |
| [Qwen2.5 Coder 0.5B](https://huggingface.co/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit) | 285 MB | 7.36 s | 3.49 s | 2.11× | 399 MiB | 8/8 |
| [Qwen3 0.6B](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) | 347 MB | 8.38 s | 6.58 s | 1.27× | 510 MiB | 8/8 |
| [DeepSeek R1 Distill Qwen 1.5B](https://huggingface.co/mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit) | 1,011 MB | 23.93 s | 12.64 s | 1.89× | 1,153 MiB | 12/12 |

All 30 matched reply pairs had identical token IDs. Token limits, templates and output lengths affect time, so compare each row with itself. Peak RSS covers the entire benchmark process, including loading. The eight-token cap exposes a failure. DeepSeek began reasoning and never reached an answer. SmolLM2 and Qwen2.5 included the requested facts with additional words or punctuation. Qwen3 and Coder returned all three exact one-word answers ignoring case. This is a timing fixture, far too small to rank models.

The independent check uses two other prompts and up to six decisions each, including EOS. It loads the pinned config, expands one matrix at a time via Torch word shifts, and scores the native continuation with an eager Transformers causal forward pass. All 48 argmax choices agreed. Maximum absolute logit error was under 0.00016. Both paths use the same input IDs and checkpoint loader, so this does not independently validate chat templates, original unquantized weights or answer quality.

## Two kinds of reuse in Ergo

[Ergo.generate_many](../pagemoe/engine.py) batches unequal prompts. Each sequence has its own attention history. Each step reads shared matrices once and visits the union of routed experts. Finished rows leave the batch. This uses more KV memory than sequential execution. On the [tiny random checkpoint](../results/ergo-batch.json), all 24 IDs matched, and requested shard bytes fell from 403,213,008 to 100,815,024. Its large output matrix dominates. Extrapolating that ratio to full Ergo would be misleading.

For warm paged experts, the [C kernel](../pagemoe/cpu.c) now indexes a compact table of E8M0 exponent rows. Every 32 channels share one scale row. Multiple requests can share the same channel record while each accumulates only its own nonzeros in order. The earlier single-row kernel expanded the exponent table to one row per active channel.

[Trace replay](../results/union.json) uses the real [40 layer-1 activation masks](../docs/suite.json) across five final prompt positions. We replayed those masks with unit activations and a single seeded synthetic MXFP4 matrix. All 40 outputs matched both dense and separate sparse calculations exactly. Five experts had two callers each. Grouping reduced warm down-projection requests from 43,229,184 to 40,828,928 bytes, another 5.6%. For the same grouped masks, compact scale rows plus 32-bit indices total 22,071,200 bytes versus 37,552,128 for an expanded scale array. This counts array payloads across calls, excluding other temporary objects. Neither number measures peak RAM, physical disk I/O, nor the performance of a full-size Ergo response. Full Ergo generation remains unverified.

## Reproduce

Run from the repository root after the [native setup](../README.md#quick-start). Check license terms on each model card. The two replay scripts below use saved masks and a downloaded random checkpoint respectively.

```sh
python -m research.union
pagemoe tiny --dir .cache/tiny
python -m research.ergo_batch .cache/tiny
pagemoe run .cache/tiny --ids 2 42 123 --also-ids 2 54 --tokens 6
```

To measure a dense model, replace smol with the desired adapter name. Each fetch below downloads the selected checkpoint. Use a separate virtual environment for the Transformers comparison if you use the newer Ergo reference dependencies.

```sh
python -m research.batch smol --fetch
python -m pip install -e '.[adapter-reference]'
PYTHONPATH=. python tools/adapter_reference.py smol --fetch
```

The next useful replication is on a low-memory laptop with no competing jobs. Include unrelated prompts as a negative control, a longer output limit and an optimized third-party runtime using comparable weights. Keep failed answers in the report.
