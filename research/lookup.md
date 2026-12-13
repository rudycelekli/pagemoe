# Can one CPU weight scan produce several verified tokens?

[Step through every pass](https://rudycelekli.github.io/pagemoe/#lookup) · [Paired timing data](../docs/lookup.json) · [Exact-answer checks](../docs/lookup-tasks.json)

In two rounds of address extraction, Qwen3 accepted 15 guesses out of 20 generated tokens each time. That reduced the number of passes after the first token from **19 to 4**. Its story prompt accepted zero guesses and both runs were slower. Lookup stays opt-in.

## What changed

This work builds on [Apoorv Saxena’s Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding). We reuse the current request as a source of candidate tokens. Our implementation combines agreement across repeated suffixes, causal verification on packed CPU weights and an incremental vocabulary reduction for the [bounded reader](memory.md). We have no evidence of priority for these techniques.

1. After producing the first token normally, look for the longest repeated suffix of two through eight token IDs in the prompt and output so far. When several occurrences tie, propose only the beginning they agree on, up to seven tokens. Ambiguous or missing matches can yield no proposal. The search never consults another request.
2. Process the last confirmed token and the proposed continuation together. Causal attention hides later proposals at every position. The existing model produces one greedy decision per row. The C kernel now specializes all eight tile widths.
3. In window mode, keep one best score and vocabulary index per row as each block of output weights passes through the buffer. Strict score comparisons retain the earliest index on ties. This avoids allocating the full vocabulary-by-proposal score matrix. Scores for the current block, attention state and other allocations still need memory beyond the weight buffer.
4. Emit the matching prefix and the model’s first correction, or its extra prediction if all proposals matched. Stop at EOS or the output cap. Rejected KV slots remain outside the visible prefix and are overwritten before reuse. No second model or converted checkpoint is needed.

[Proposal and acceptance](../pagemoe/lookup.py) · [Decoder](../pagemoe/qwen.py) · [Vocabulary reduction](../pagemoe/window.py) · [Edge cases and evidence tests](../tests/test_lookup.py)

## Five-model comparison

Both modes ran in the same process with an 8 MiB packed weight buffer, the same kernel, a short warm-up and a 20-token limit. Each task ran twice per mode with alternating order. The table reports median total generation time per prompt in seconds, including prompt processing and excluding model loading. Weight reductions cover the entire address request. The machine was an Apple M4 Pro with 24 GiB of unified memory under variable load.

| Model | Address, standard → lookup | Fewer address weight bytes | Story, standard → lookup |
| --- | ---: | ---: | ---: |
| SmolLM2 135M | 1.15 → 0.66 | 59.0% | 0.85 → 0.87 |
| Qwen2.5 0.5B | 2.96 → 1.39 | 56.6% | 2.92 → 2.38 |
| Qwen2.5 Coder 0.5B | 3.80 → 2.51 | 56.6% | 3.25 → 2.83 |
| Qwen3 0.6B | 2.85 → 1.89 | 59.6% | 1.98 → 2.34 |
| DeepSeek R1 Distill Qwen 1.5B | 5.25 → 5.41 | 4.0% | 3.76 → 3.87 |

All 400 paired generated IDs matched. This counts repeated trials. All continuations reached the cap. The three Qwen models returned the requested synthetic address. SmolLM2 included the recipient and truncated the address. The DeepSeek distillation started reasoning. Output agreement alone cannot establish task success.

Lookup finished sooner in 9 of 10 address pairs and 5 of 10 story pairs. The Coder story runs were faster even though they made no proposals. This is a useful indication of timing noise. These few runs do not establish a general speedup. On the story prompt, SmolLM2 and Qwen3 each requested slightly more bytes with lookup because rejected guesses still require embeddings.

We count requested bytes, including embedding rows. The expected savings equal the number of accepted tokens times the bytes in one full decode pass, less one embedding row for every proposed token. The harness checks this identity in each pair. The OS may serve repeated reads from cache. Physical disk traffic and peak process memory were not measured here. The earlier memory study used different prompts. Decode rate uses time between emitted tokens, which can arrive in bursts. Check total time and individual timestamps as well.

## Six additional Qwen3 tasks

After fixing the lookup algorithm, we ran six other tasks once in each of three modes, rotating the starting mode. The mapped and buffered decoders were both loaded in the same process for this timing check. Each answer stopped at EOS before the 32-token limit. All three modes agreed on every ID. The evaluator trims outer whitespace and otherwise requires an exact match.

| Task | Mapped | 8 MiB | 8 MiB with lookup | Exact answer |
| --- | ---: | ---: | ---: | --- |
| Reference extraction | 1.72 s | 2.23 s | 1.42 s | Yes |
| Quote | 1.07 s | 1.34 s | 0.97 s | Yes |
| Sentence edit | 1.12 s | 1.48 s | 1.21 s | Yes |
| Sort numbers | 1.77 s | 2.44 s | 1.65 s | No, wrong order |
| Arithmetic | 0.92 s | 1.18 s | 1.35 s | No, correct sum with extra text |
| Translation | 0.54 s | 0.58 s | 0.68 s | No, repeated the English input |
| **Total** | **7.14 s** | **9.27 s** | **7.27 s** | **3/6** |

These are small public development checks, with no protected holdout. Exact token decisions can be sensitive to floating-point differences on other systems. Keep independent verification when evaluating a new workload. The next experiment should compare longer, unseen extraction and editing tasks with a non-copying control and measure memory and physical I/O on a constrained machine.

## Reproduce

Follow the [source installation](../README.md#quick-start). The first command fetches Qwen3 once. Run the two offline comparisons from the checkout. Supply other model names to the first harness only after preparing their caches. No weight files are included in this repository.

```sh
pagemoe ask qwen3 --cache .cache --window-mib 8 --lookup --verify --tokens 32 "Repeat exactly: An orange kite floated above the empty railway station."
export VECLIB_MAXIMUM_THREADS=1
python -m research.lookup qwen3 > local-lookup.json
python -m research.lookup_tasks > local-answers.json
python -m unittest discover -s tests -q
```

For the full matrix, use `python -m research.lookup smol qwen25 coder qwen3 deepseek`. This run used Python 3.9.6, NumPy 1.26.4 and tokenizers 0.22.1. Source and raw measurements include the two prompt sets, revisions, ordered trials and generated IDs. The research scripts use only public examples. The CLI accepts private prompts locally and prints their outputs, so review any logs before sharing.
