# How much does it cost to check one guess?

[Explore all 108 replies](https://rudycelekli.github.io/pagemoe/pair.html) · [Raw measurements](../docs/pair.json) · [Frozen comparison](pair-plan.md) · [Secondary protocol](pair-transfer-plan.md) · [Run locally](../integrations/llama/README.md#compare-two-column-verification)

**The implementation reduced the cost of the same one-token speculative schedule in every comparison. Only one of eight model and task combinations met the full speed and quality criteria against the fastest tested llama.cpp configuration. That win failed to replicate.**

## Intervention

A one-token neural draft often gives the target two activation columns to process together. For eligible dense projections the [pinned CPU loop](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/ggml-cpu.c) can visit a packed weight row separately for each column. [Pair](../integrations/llama/pair.h) shares the unpacked weights, scales and minima across both dot products. It retains distinct activation sums and the reduction order used by the [upstream x86 implementation](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/arch/x86/quants.c). It needs no second copy of the target or offline repacking. The 0.6B Q8_0 draft is still needed.

[Dispatch](../integrations/llama/pair_dispatch.h) is opt-in and limited to the two-column shape, supported K-quants and x86 AVX2/FMA builds. Each job compared 4,096 synthetic scalar outputs bit for bit under each of two compiler configurations. The 14B runs logged Q4_K and Q6_K. The 32B runs logged Q2_K, Q3_K, Q4_K and Q6_K. These markers show a path was taken. They do not measure how often, memory traffic or cycle counts. The compared executables differ in other adapter code too. A same-binary on/off comparison remains necessary for stronger attribution.

## Original eight jobs

[Run 49426327751](https://github.com/rudycelekli/pagemoe/actions/runs/49426327751) used [these prompts and orders](https://github.com/rudycelekli/pagemoe/blob/fc9271652ee1ddb376917ef00d0772a71fc253cb/research/pair_trial.py). One VM per cell, four CPU equivalents, four threads, no swap, network disconnected for inference. Qwen3 14B Q4_K_M used a 10 GiB ceiling with 9.67–9.71 GiB observed group peak. Qwen3 32B Q2_K used 14 GiB with 12.95–13.04 GiB peak. The processors were AMD EPYC and Intel Xeon. These limits approximate constrained machines. Laptop bandwidth, power, heat and battery life remain unmeasured. Quantization also changes between model sizes.

Each entry gives first order / reversed order. Request seconds include prefill and streaming. Each request uses a fresh server. Setup, file checks, downloads and teardown are separate. The five clean b13171 settings are plain greedy, neural draft depths one and two, and prompt lookup caps eight and 24. All runs disable repacking, warmup, GPU layers and prompt caching. The winning control can change between orders. A strict win requires a shorter request than every control in both orders plus the frozen answer requirements. A practical win also saves at least 5% twice. No control was removed for short or incorrect text.

| Model and task | Pair (s) | Draft 1 (s) | Fastest clean (s) | Strict outcome |
|---|---:|---:|---:|---|
| [14B tags](https://rudycelekli.github.io/pagemoe/pair.html?size=14B&task=unique) | 62.35 / 61.18 | 75.30 / 74.53 | Plain 69.77 / 69.31 | Pass, 10.6% / 11.7% saved |
| 14B longest run | 75.79 / 70.71 | 89.49 / 90.57 | Draft 2 86.27 / 86.43 | Plain IDs differ |
| 14B clinic | 43.97 / 43.17 | 49.45 / 49.42 | Plain 41.85 / 42.07 | Slower, 82 words and 101 tokens |
| 14B receipt | 52.46 / 52.77 | 58.55 / 60.54 | Lookup 8 then 24, 41.77 / 41.55 | Slower, different text, 105 words |
| 32B tags | 132.91 / 134.95 | 178.17 / 182.37 | Plain 162.55 / 162.95 | Different IDs, two incorrect assertions |
| 32B longest run | 171.51 / 174.69 | 221.49 / 222.10 | Plain 217.35 / 215.30 | Different IDs, missing trailing maximum case |
| 32B clinic | 81.06 / 81.00 | 97.58 / 98.23 | Plain 84.25 / 83.76 | 81 words and 109 tokens |
| 32B receipt | 105.56 / 101.16 | 129.31 / 127.85 | Plain 118.99 / 116.56 | 107 words |

Pair had lower raw request time than the fastest clean control in 12 of 16 runs, including all eight 32B runs. This mixes different outputs. Only the 14B tag task passed every check. Against **Draft 1** alone, all 16 pairs had the same input and output IDs, stop, proposed count and accepted count. Median per-run time reduction was **14.1% for 14B** and **21.1% for 32B**, 17.7% pooled. The range was 10.4–26.0%. These are descriptive paired ratios. The two orders share a VM and prompt. Treating them as independent samples would inflate confidence.

| Median over eight requests per model | First ID (s) | Decode IDs/s | p95 gap (ms) | Longest gap (ms) | Setup (s) |
|---|---:|---:|---:|---:|---:|
| 14B Pair | 5.44 | 3.93 | 521 | 611 | 1.46 |
| 14B fastest clean by request | 4.77 | 3.71 | 415 | 579 | 1.17 |
| 14B Draft 1 | 5.39 | 3.21 | 612 | 635 | 1.54 |
| 32B Pair | 18.50 | 1.74 | 1021 | 1059 | 2.14 |
| 32B fastest clean by request | 17.76 | 1.42 | 743 | 785 | 1.95 |
| 32B Draft 1 | 18.38 | 1.33 | 1362 | 1396 | 2.36 |

A gap is between received token IDs, including near-simultaneous arrivals in a speculative burst. Each p95 and maximum is computed per request, then summarized by its median. Faster completion can still mean a slower first ID and less even delivery.

### Fresh runner

After seeing the 14B tag win we selected it for a [12-reply repeat](https://github.com/rudycelekli/pagemoe/actions/runs/49430965845/job/152155696029) on another VM. AMD EPYC 7763 replaced EPYC 9V45. The [only intervening change](https://github.com/rudycelekli/pagemoe/compare/fc92716...e6db512) was the secondary protocol. Pair took 76.65 / 76.72 seconds against 76.75 / 77.83 plain. The advantage shrank to 0.1% / 1.4%. Pair emitted 233 content IDs, plain 239. Draft 1 again produced the same sequence as Pair, taking 89.95 / 89.75 seconds. The matched savings of 14.8% / 14.5% persisted. The strict result did not. This is a selected repeat, outside the original denominator.

### Quality and replay

An assistant reviewed all 18 distinct replies across the two runs, without independent blinding. [The verifier](pair_report.py) checks literal examples against separate Python oracles without executing generated code. Manual review covers the implementation and required cases. For the 14B longest run, the test heading counted as a comment where the algorithm was documented in the docstring. For tags, accented pairs counted as Unicode examples although they do not distinguish lower from casefold. The 32B streak example [5, 3, 3, 3, 4] returned the right integer but missed the requested ending. Prose required 110–170 whitespace words including titles. Some answers were useful despite missing the minimum. Every 32B failure also occurred with the matched draft control. No model quality improvement is established.

The [prefix selector](../pagemoe/pair_route.py) compares the elapsed time through any observed stopping point from token 128 to the last content ID and at completion. It includes setup. In a first-order to reverse-order replay the acceptance, finish and prefix selectors all chose Pair once, on the original tags task. Each saved 7.81 seconds in aggregate over plain and otherwise fell back. Six of eight selected answers failed quality or eligibility. The worst observed delay relative to plain was zero, with no delay over 5%. The repeat fell back to plain. **Inconclusive** for any benefit of the prefix rule over the simpler selectors. There was no unseen task transfer test.

A post-study check addresses file costs. Let P and B be Pair and plain elapsed time at a stop. With shared file cost c and extra draft cost d, keeping at least 5% requires P+c+d ≤ 0.95(B+c). Across all measured stops and both orders this holds exactly when

    d + 0.05 c ≤ min(0.95 B − P)

On the original tags run the smallest allowance was 109 ms at token 135. Even 2.2 seconds of shared checks alone would use that margin. New local comparisons time verification once and apply this extra guard when saving a preference. The pilot omitted those costs. File cache, launch overhead, cancellation, changed prompts and future hardware load can invalidate the estimate. The rule certifies only an arithmetic property of recorded traces.

## Reproduction and next tests

From the checkout after installing the text dependencies, use the pinned tokenizer from the [laptop instructions](../integrations/llama/README.md#compare-two-column-verification).

```sh
python -m research.pair_report --tokenizer .cache/gguf/tokenizer.json
python -m research.pair_report --tokenizer .cache/gguf/tokenizer.json --verify-jobs
python -m unittest discover -s tests -p 'test_pair*.py'
node tests/check_pair.cjs
```

The second command optionally fetches original job logs using authenticated GitHub CLI while retained. The first works offline with the tokenizer and the committed dataset. Neither re-runs inference. The [manual workflow](../.github/workflows/pair.yml) runs the full models. Across nine jobs, GitHub timestamps show 305.25 runner minutes including builds and staging, about 207.9 minutes in the comparison steps. No paid inference API was used. Energy and monetary cost were not measured.

Small-batch reuse and adaptive speculation are established ideas. [SubTernary](https://arxiv.org/abs/2610.28671) studies CPU graph execution, KV isolation and SIMD. [Lossless but Not Free](https://arxiv.org/abs/2607.17283) investigates verification parallelism on consumer hardware. [Compiler-assisted sampling](https://arxiv.org/abs/2602.08060) models the cost of speculative execution on edge devices. Our testable contribution is a specific two-column K-quant implementation coupled to an interruption-aware local selection rule. A priority claim or conference readiness would be premature.

1. Isolate kernel effects with a randomized same-binary toggle, per-format dispatch counts, hardware counters and native default repacking where it fits. Compare against tuned upstream widths on a separate development set.
2. Freeze the policy, quality rubric, model hashes and prompt split before a new evaluation. Test two physical CPU families on laptops with 12–16 GiB RAM, report unsupported and out-of-memory cases, power mode, thermals, energy, file checks and full time to text. Repeat across days and randomize order.
3. Include independent coding tests such as [EvalPlus](https://github.com/evalplus/evalplus) in an isolated evaluator, and independently blinded writing review with objective constraints. Keep errors in the denominator. Evaluate transfer to new prompts, include training time and compare against always plain, fixed drafts, acceptance and finish. Report paired uncertainty clustered by laptop and task. Review the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) before making claims.
