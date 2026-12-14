# When to guess ahead · PageMoE / Gradia Labs

[Explore measured replies](https://rudycelekli.github.io/pagemoe/metered.html) · [Raw records](../docs/metered.json) · [Frozen plan](metered-plan.md) · [Run the engine](../integrations/llama/README.md)

A correction can predict a later edit. It is a much weaker guide to a new paragraph. In the [previous CPU study](sustained.md), drafting hurt open-ended answers. Even a policy that never uses more verifier calls than lookup can waste work relative to ordinary decoding. This experiment asks whether a single policy can exploit copying while limiting that downside.

On a single CPU quota with 3 GiB and no swap, PageMoE finished a 161-token edit in **23.00 and 23.01 seconds**, saving about 21% against the fastest of four unmodified llama.cpp controls. The edit, model and token IDs were identical. Plain decoding had much shorter pauses. On general Python and prose requests we saw no qualifying speed win. All [102 measured requests](../docs/metered.json) are retained. The 32 metered or paced traces passed reconstruction. The largest observed excess was five of eight permitted score units. All 102 runs ended naturally with 155–362 visible IDs. The correctness screen passed 82 replies, counting all controls and repeated prompts. This fraction is specific to the study mix. This study covers Qwen3 4B, with no extrapolation to the separate 32B trials.

## Measured replies

All times are seconds from request to final stop, with prompt processing and without setup. Each pair is forward / reversed order. The first token includes prompt processing. Compare only within a row. A proxy machine with a CPU quota is not equivalent to a physical low-power laptop. Peak container usage can include file cache, downloads or compilation depending on the workflow.

### One CPU equivalent, 3 GiB, zero swap

[Job](https://github.com/rudycelekli/pagemoe/actions/runs/49334885633) · [Local replication command](../integrations/llama/README.md#compare-on-your-own-computer) · [Workflow](../.github/workflows/three-gib.yml)

A fresh copy of the weights was written inside a network-disabled container. The 3 GiB cap covers that copy's cached pages and inference, with staging and compilation outside it. Peak cgroup usage was **2.89 GiB**. The underlying VM had 4 vCPUs and about 16.76 GB of RAM. The CPU quota and inference thread count were both one. All 12 runs on this AMD EPYC 9V74 produced the same correct 161-token train notice.

| Method | Request seconds | Longest gap, ms |
| --- | ---: | ---: |
| Plain greedy | 30.29 / 30.16 | 157 / 173 |
| Lookup 8 | 30.53 / 31.19 | 1,091 / 1,152 |
| Lookup 24 | 29.08 / 29.06 | 1,765 / 1,778 |
| Lookup 48 | 36.65 / 36.15 | 3,035 / 3,011 |
| **Paced** | **23.00 / 23.01** | 1,630 / 1,645 |
| Paced 4 | 27.54 / 27.53 | 663 / 674 |

Paced used 23 calls and 161 positions after prefill. Compared with the fastest unmodified control in each order it saved **20.9% / 20.8%** of total request time. Compared with plain the reductions were 24.1% / 23.7%. Server setup added about 0.79 seconds. The first token still took 6.55 / 6.46 seconds. Decode rate was 9.78 / 9.73 IDs per second.

Paced 4 used 42 calls and the same 161 positions. It finished ahead of all three lookup settings, yet **failed** the predeclared 500 ms longest-gap target. Plain streamed most evenly. The original [workflow attempt](https://github.com/rudycelekli/pagemoe/actions/runs/49333204276) failed in shell setup before inference. We fixed the indentation without changing the policy or task.

### One CPU equivalent, 4 GiB, zero swap

[Job](https://github.com/rudycelekli/pagemoe/actions/runs/49329482199) · [Reproduction](../.github/workflows/paced.yml)

The 4B Q4_K_M file is 2,497,280,256 bytes. Both builds and the download ran outside the limit. Inference used one thread, no network and a fresh server per request on an AMD EPYC 9V45 VM. The cgroup charged only 0.45 GiB at peak despite the paced server reaching 2.66 GiB RSS. Shared file pages can be charged to another group. Do not interpret the first peak as the memory required by the model.

| Prompt | Visible IDs | Plain | Lookup 8 | Metered | Paced |
| --- | ---: | ---: | ---: | ---: | ---: |
| River notice | 155 | 18.23 / 18.00 | 14.84 / 15.84 | 12.54 / 13.33 | 12.24 / 13.08 |
| Python | 301–319 | 32.23 / 32.42 | 44.85 / 44.67 | 31.89 / 32.04 | 31.39 / 32.02 |

The river revision was exact across all modes. Paced cut request time by **17.5% and 17.4% against lookup 8**, and 32.9% and 27.3% against plain. It needed 22 calls for 157 positions. Metered needed 20 calls for 166 positions. The first paced ID arrived in 2.89 / 3.12 seconds. Decode speed was 16.57 / 15.57 IDs per second. The longest gaps were 969 / 957 ms, up from 620 / 658 ms for lookup and 106 / 107 ms for plain. This is a tradeoff in perceived responsiveness.

On Python the two policies proposed nothing. Both matched all 301 plain IDs and the function passed static review. Lookup diverged at token 37, returned 319 IDs, and one of two doctests was wrong. There is no strict speed win on this task.

### Offline replication with a fresh file copy and wider controls

[Job](https://github.com/rudycelekli/pagemoe/actions/runs/49332435057) · [Workflow](../.github/workflows/bursts.yml)

This run charged the fresh copy to the 4 GiB group. Peak usage was 2.89 GiB on a different host, an Intel Xeon 6975P-C VM. Both edits passed exact answer and token checks in every mode. The new book fair letter asked for a day change and singular and plural noun changes.

| Prompt | Plain | Lookup 8 | Lookup 24 | Lookup 48 | Paced | Paced 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| River, 155 IDs | 61.69 / 63.19 | 33.77 / 33.98 | 29.02 / 29.21 | 29.11 / 29.69 | **26.23 / 26.48** | 31.61 / 32.24 |
| Book fair, 218 IDs | 90.43 / 88.62 | 55.55 / 54.89 | **40.52 / 39.41** | 46.13 / 45.77 | 42.63 / 41.72 | 48.23 / 48.32 |

The river result survived the wider controls. Paced saved 9.6% / 9.4% compared with lookup 24 and had slightly shorter maximum pauses. **It lost on the book fair letter**, taking 5.2% / 5.9% longer than lookup 24. Comparing only with lookup 8 would have reversed the conclusion. First ID took 5.70 / 5.83 seconds on the river edit and 9.33 / 8.96 seconds on the letter. Paced 4 reduced maximum pauses to 805–833 ms, still above the target on both edits.

### Two CPU equivalents, 6 GiB, zero swap

[Job](https://github.com/rudycelekli/pagemoe/actions/runs/49328594378) · [Reproduction](../.github/workflows/metered.yml)

On an AMD EPYC 7763 the previous guard finished both edits fastest, but also took 86–88 seconds on Python. Metered stayed within 0.45 seconds of plain on Python and was slightly faster than plain on both edits. These small differences need more repetitions. This container also covered compilation and staging. Peak usage was 4.49 GiB.

| Task | Visible IDs | Plain | Lookup 8 | Neural control | Previous guard | Metered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 161 | 23.52 / 23.69 | 28.06 / 28.24 | 29.97 / 29.95 | 20.45 / 20.50 | 22.33 / 22.14 |
| Visitor guide | 333 | 49.47 / 49.17 | 67.83 / 66.98 | 64.87 / 64.97 | 39.61 / 39.39 | 48.48 / 48.05 |
| Memory guide | 271–299 | 28.81 / 28.88 | 38.20 / 38.09 | 48.98 / 48.70 | 50.29 / 49.68 | 28.56 / 28.40 |
| Python | 301–362 | 32.07 / 31.93 | 47.13 / 45.78 | 43.34 / 43.30 | 87.67 / 86.01 | 32.34 / 32.37 |

For edits the neural control was lookup with a 0.6B draft fallback. For prose and Python it was the same draft model at depth two. All edit IDs matched. On the visitor guide metered used 33 calls and 347 positions, cutting request time by 25.3% / 26.0% against the faster speculative control and 2.0% / 2.3% against plain. First ID took 13.22 / 13.27 seconds. The longest gap fell from about 3.48 seconds with the previous guard to 1.83 seconds with metering. Plain had gaps up to 136 / 119 ms.

Metered abstained throughout both open-ended tasks. The Python output matched plain and the faster speculative control, with two correct examples. Plain was faster in both orders. Lookup and the previous guard gave an incorrect first example. All four distinct guides exceeded 190 words (237–261 words). Neither task qualified as a win.

### Windowed native decoding on a 24 GiB Mac

On an M4 Pro, we ran the native MLX-format Qwen3 4B decoder with adaptive readers, a 32-token tile and an 8 MiB weight buffer. This process had no enforced CPU or RAM limit. The buffer excludes OS cache, activations and other allocations. Keep these rows separate from the GGUF measurements.

| Prompt | Visible IDs | Plain | Previous guard | Metered |
| --- | ---: | ---: | ---: | ---: |
| Train notice | 161 | 50.52 / 50.93 | 38.58 / 37.09 | 30.81 / 30.86 |
| Python | 313 | 74.95 / 76.19 | — | 76.80 / 75.78 |

The train answers were exact in every mode. Metering saved 39% of total time versus plain in both orders, even though time to first ID was still about 13 seconds. The previous guard used fewer calls (13 versus 21) but processed more positions (262 versus 165). The longest pause fell from 3.18 / 3.08 seconds to 1.78 / 1.90 seconds. Plain streamed more smoothly at 0.42 / 0.48 seconds.

The Python runs all returned the same IDs. The policy issued zero guesses and tied plain on work. Wall time flipped ordering. Both examples are arithmetically correct but the docstring states that a nonpositive window returns an empty list. The implementation raises the requested exception. We count this as a failed answer check.

## Decision and bound

**Metered** uses the earlier [source alignment and substitution](../pagemoe/lookup.py) with a stricter threshold. Look back up to 24 tokens, scoring a match +1 and a mismatch −2, stopping at the second mismatch. Require a unique best anchor scoring at least eight. This can abstain for an entire reply. A draft is at most 16 tokens. Every proposed token still needs target approval. No additional model is loaded.

**Paced** adds two decisions. Stop a draft before a model end marker to avoid offering chat-template tokens beyond the source. Start with one guess. Double the width after a fully accepted block up to 16. Reset to one on rejection. The budget below is enforced in both modes. **Paced 4** changes the maximum to four to test the tradeoff between pauses and completion time. No rule inspects the benchmark task or expected answer.

### A tight bound on a linear work score

Count calls A and issued verifier positions U after the first token. Let D count predictions committed since prefill, including the final stop prediction. Plain decoding costs D calls and D positions. Charge one unit per call and two per issued position. This price is a modeling choice made before observing the results. It does not estimate latency on a particular processor.

Define remaining credit **B = 8 + 3D − A − 2U**. A candidate may issue k guesses only if **2k ≤ B**. The verifier processes one position for the last committed token and k for the guesses. If it advances by d predictions, then

```
B_next = B + 3(d − 1) − 2k
```

Every nonempty call advances at least one prediction, so credit stays nonnegative. Starting with B = 8 proves **A + 2U ≤ 3D + 8** at each completed call boundary. With no side information ruling out immediate rejection, any larger k would violate the bound when d = 1. The allowance before applying the width and source limits is therefore maximal for this worst case. This observation does not imply optimal average speed.

Equivalently, each saved call pays for half an extra position, with four positions of initial slack. Since A ≤ D, the same additive allowance of four positions holds for a linear cost of U + cA whenever c ≥ 0.5. Below that relative call price, the dashboard demonstrates why the same decisions can be unfavorable. The bound is relative to a **fixed transcript**. It excludes prefill, search, fallback bookkeeping, hardware padding, memory traffic and nonlinear batch effects. It cannot guarantee lower wall time, uninterrupted streaming or output parity under different floating-point batch shapes.

The [native policy](../pagemoe/meter.py) and [C++ integration](../integrations/llama/repair.h) compute the allowance online. The [report](metered_report.py) separately derives each allowed width from the already committed IDs, replays candidate blocks and checks issued widths, counts and balances. This is an accounting check. It cannot independently authenticate timing or machine state.

## External replay and the correction that mattered

The [JFLEG corpus](https://github.com/keisks/jfleg/tree/ee06ff806a208aba815ac45313f4e750a48330a5) supplies four fluency corrections per sentence. We used the split named test first. It is now development data. References stand in for target transcripts, with only the committed prefix exposed to the proposer. These are simulated verifier costs, with no sampled outputs, timings or model accuracy claims.

The initial meter increased aggregate work score by 3.41% on the 747 test sentences. We found a specific cause. Near the end of a sentence the draft can extend beyond the source into the chat wrapper. Ending before the first end marker left a 0.26% penalty. We tried initial widths 1, 2 and 3 followed by doubling on full acceptance. Total scores were 173,087, 174,105 and 174,718. Lower is better. We froze width 1 before opening the separate dev split.

| Dev split, 754 sentences and 3,016 references | Calls | Positions | Work score | Lower / tied / higher vs plain |
| --- | ---: | ---: | ---: | ---: |
| Plain | 61,284 | 61,284 | 183,852 | 0 / 3,016 / 0 |
| Previous guard against lookup | 28,280 | 265,705 | 559,690 | 77 / 6 / 2,933 |
| Same anchor, 16 guesses without a budget | 51,693 | 87,704 | 227,101 | 161 / 1,487 / 1,368 |
| Metered | 53,517 | 67,792 | 189,101 | 353 / 1,481 / 1,182 |
| Metered + end boundary | 53,491 | 64,861 | 183,213 | 736 / 1,585 / 695 |
| Paced | 54,115 | 63,290 | 180,695 | 893 / 1,610 / 513 |

Paced used 11.7% fewer calls and 3.3% more positions than greedy. It saved **1.72% of the chosen work score**. A descriptive paired bootstrap interval was 1.36–2.10% (5,000 draws of whole sentences with all four references, seed 215, percentile 95% interval). This post-hoc uncertainty estimate concerns one corpus and one price model. It does not cover hardware, sampling, training or selection uncertainty. No budget violations were observed among the 6,004 paced replays. There were 513 individual losses on dev. The guarded method targets a different comparison, [lookup](guard.md), and its higher score here is compatible with its original bound.

[Per-reference development records](../docs/metered-replay.json) · [Separate split](../docs/metered-dev.json) · [Replay script](metered_replay.py) · [Bootstrap script](work_sensitivity.py)

## Related research and open questions

[SpecDec++](https://arxiv.org/abs/2405.19715) studies adaptive candidate length. [ForeSpark](https://arxiv.org/abs/2611.13442) jointly budgets drafting and verification in parallel serving. [BASTION](https://arxiv.org/abs/2605.29727) allocates speculative tree work using latency and acceptance estimates. Source matching and position-aware reuse are established approaches in [prompt-based grammatical correction](https://arxiv.org/abs/2612.01605).

Our narrower hypothesis is that a causal work constraint relative to plain greedy can make online edit transfer more predictable on CPU. We supply two implementations, a worst-case accounting argument, an intervention on the draft boundary and counterexamples. Research priority has not been established. The next tests should cover physical 4–8 GiB devices, different tokenizers, sustained energy, independent data, several cost ratios and stronger tuned decoders. Two orders per request and a few prompts are inadequate to estimate general speed.

## Reproduction

The dashboard replays the measured ID arrivals, decoding each prefix up to the last complete character shared with the final answer. GGUF streams include the final stop ID in inter-ID statistics. Native timing ends at the last visible ID for these statistics. Full request timing includes termination on both backends.

The [frozen harness](metered.py) uses vanilla and patched executables from the same b13171 source archive. The [paired build](../integrations/llama/build.sh) first copies the unmodified static executable, then applies the patch and relinks. Digests and host details are in the records. Both use CPU only, greedy decoding, a fresh process per request, one slot, no prompt cache, no warmup and no repacking. File cache is uncontrolled. File checks and setup are excluded from full request timings. Expected wait from a uniformly random instant between first and last token arrivals is the sum of squared gaps divided by twice the sum of gaps.

A win needs 128–512 visible IDs, EOS, a correct answer, matching IDs with plain and the fastest upstream speculative control where applicable, and a lower request time than the fastest upstream choice in each order. The two wider lookup studies add a secondary test for Paced 4. It must also keep the longest inter-ID gap below 500 ms and shorter than Paced in both orders. The native primary control is plain. The review includes static inspection of model code, a separate [arithmetic check](example_checks.py) of literal doctests and word counts. Model code is never executed. All task prompts and full completions are included.

From a checkout installed with the text extra and a verified local Qwen3 tokenizer, use the following commands. Only the two replay commands fetching JFLEG need network access.

```sh
python -m research.metered_report .cache/qwen3/tokenizer.json docs/metered.json --recheck
python -m research.metered_replay .cache/qwen3/tokenizer.json /tmp/test-counts.json
python -m research.metered_replay .cache/qwen3/tokenizer.json /tmp/dev-counts.json --split dev
cmp /tmp/test-counts.json docs/metered-replay.json
cmp /tmp/dev-counts.json docs/metered-dev.json
python -m research.work_sensitivity docs/metered-dev.json
python -m unittest discover -s tests -q
node tests/check_metered.cjs
```

To rerun inference, use the linked workflows for Linux, or run `python -m research.metered_native .cache/qwen3-4b` with the existing native checkpoint. For personal prompts use the private CLI in the [adapter guide](../integrations/llama/README.md). The benchmark runner prints every answer.
