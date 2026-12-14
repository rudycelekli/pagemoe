# What is one more guess worth on a CPU?

[Interactive results](https://rudycelekli.github.io/pagemoe/duel.html) · [Machine-readable measurements](../docs/duel.json) · [Run logs](https://github.com/rudycelekli/pagemoe/actions/runs/49210233640) · [Benchmark code at the measured revision](https://github.com/rudycelekli/pagemoe/blob/9ef3e1e7ed281b991e08f2d674ddabcab89995fa/research/duel.py)

**Result in brief.** Qwen3 0.6B drafting reduced the number of streamed Qwen3 32B passes on the two short prompts. Speculative llama.cpp won both head-to-head generation comparisons. Our most useful result was predicting an avoidable scan by running only the small draft over recorded output. A [frozen test](depth-plan.md) then checked the prediction on the large model and one new prompt. The prompts are short and highly predictable, and the adaptive heuristic has yet to beat fixed drafting.

## Research question

On a machine that streams a dense model from storage, how should we spend spare RAM and extra compute? We can keep some packed weights across scans. We can also run a smaller model to guess the next few tokens and check those guesses in one scan. The two decisions interact. If a scan gets cheaper, a speculative guess needs to save more work to pay for itself.

## Measurements

### Counting with and without the two changes

[Original job](https://github.com/rudycelekli/pagemoe/actions/runs/49210233640/job/151388001165) · 16.46 GB RAM · Intel Xeon 6975P-C · eight tokens · one run per mode. All five PageMoE modes emitted the same prefix, “One, two, three, four,”. The table groups modes by feature. Execution order was auto, joint, residency, adaptive draft, fixed draft with residency.

| PageMoE | First token (s) | Total (s) | Decode tok/s | Peak RSS (GiB) | Linux reads (GB) |
|---|---:|---:|---:|---:|---:|
| Auto | 49.36 | 270.16 | 0.0317 | 0.17 | 116.54 |
| Residency | 56.79 | 228.74 | 0.0407 | 4.15 | 95.35 |
| Adaptive draft | 54.72 | 117.90 | 0.1108 | 0.55 | 44.06 |
| Residency + adaptive draft | 56.58 | 108.18 | 0.1357 | 4.51 | 37.90 |
| Residency + fixed draft | 56.19 | 107.61 | 0.1361 | 4.51 | 37.90 |

The joint mode took 60.0% less generation time than auto in this pair. First emission was 7.22 seconds slower. The largest improvement came from drafting. Keeping 4 GiB of target weights brought a smaller incremental gain and a large increase in process RSS. Both draft policies used two target decode passes instead of seven. Neither the controller nor the residency policy is independently proven superior. Fixed drafting actually finished 0.57 seconds sooner than adaptive drafting with residency.

### Same-runner counting comparison with llama.cpp

The original counting job failed **after** completing all five PageMoE modes. Both llama.cpp attempts tried to allocate a 19,735,321,600-byte AMX buffer. A load failure is not a throughput measurement. We disabled weight repacking with `--no-repack` and reran PageMoE and both llama.cpp configurations together on a [fresh 16.46 GB VM](https://github.com/rudycelekli/pagemoe/actions/runs/49213176041/job/151397422825). This table contains only the retry, in execution order.

| Stack | Setup (s) | First token (s) | Total generation (s) | Decode tok/s | Peak RSS (GiB) | Linux reads (GB) |
|---|---:|---:|---:|---:|---:|---:|
| PageMoE with residency and adaptive draft | 32.3 | 56.67 | 108.99 | 0.134 | 4.51 | 38.42 |
| llama.cpp | 70.5 | 23.58 | 185.77 | 0.043 | 14.64 | 87.69 |
| llama.cpp with draft | 71.3 | 17.17 | 72.51 | 0.126 | 14.62 | 34.27 |

**Speculative llama.cpp was fastest to first token and fastest overall for this measured generation.** Its first ID was 603 (“one”) versus PageMoE's 3966 (“One”). All seven subsequent IDs agreed. The lower PageMoE process RSS is interesting, but file-backed mappings and file caches are accounted for differently. We did not demonstrate a proportionate reduction in required physical RAM.

The average decode rate can obscure the experience. PageMoE emitted at 56.67 seconds, delivered six IDs around 83.98 seconds, then the last at 108.99 seconds. Speculative llama.cpp delivered its corresponding bursts at 17.17, 47.82 and 72.51 seconds. Neither provides interactive 32B chat on this hardware.

### Python prompt

[Python job](https://github.com/rudycelekli/pagemoe/actions/runs/49210233640/job/151388000817) · 16.76 GB RAM · AMD EPYC 9V74 · default llama.cpp repacking. All seven configurations emitted identical IDs. The eight-token limit captured only “Sure! Here's a simple Python function”. No code was produced within the limit.

| Stack in execution order | First token (s) | Total (s) | Decode tok/s | Peak RSS (GiB) | Linux reads (GB) |
|---|---:|---:|---:|---:|---:|
| llama.cpp with draft | 61.54 | 154.22 | 0.0755 | 14.97 | 27.92 |
| llama.cpp | 42.69 | 343.21 | 0.0233 | 15.02 | 72.26 |
| Residency + fixed draft | 84.85 | 157.91 | 0.0958 | 4.47 | 43.11 |
| Adaptive draft | 81.05 | 167.79 | 0.0807 | 0.55 | 51.24 |
| Residency | 86.75 | 338.75 | 0.0278 | 4.14 | 107.73 |
| Residency + adaptive draft | 109.59 | 183.48 | 0.0947 | 4.50 | 43.10 |
| Auto | 84.64 | 381.54 | 0.0236 | 0.16 | 137.28 |

On this VM, fixed drafting plus residency finished within 3.69 seconds of speculative llama.cpp. The adaptive policy accepted the same number of draft IDs as fixed but finished later. The gap was mostly before the first token. The two prompts used different CPUs. Differences across prompts cannot be attributed to their content alone.

### An optimization that lost

[Separate run](https://github.com/rudycelekli/pagemoe/actions/runs/49211459758) · [Four raw trials](../docs/fusion.json). With fixed depth five and residency held constant, proposing in the final prompt group increased Python generation time from 129.63 to 139.25 seconds and counting from 145.09 to 154.11 seconds. The target rejected the first proposal on both. Both modes still needed two decode passes and produced identical IDs per task. Keep `--draft-prefill` off by default.

### From diagnosis to a prospective prediction

[Replay on the small draft](../docs/teacher.json) used only Qwen3 0.6B on an Apple Silicon CPU. It consumed the actual committed 32B prefixes from the fusion study. The draft missed the first output of both tasks but matched the seven decisions following that first token. The incomplete counting trace alone gave `+++++??`. The two missing labels arose from a bonus and a final single-token step. The draft-only replay resolved both, predicting that cap six could replace the last two target passes with one. This is a hypothesis about an eight-token horizon.

[Plan committed before the run](https://github.com/rudycelekli/pagemoe/blob/f24ffd0554aa52756082316aecd60607b05dece6/research/depth-plan.md) · [Independent depth run](https://github.com/rudycelekli/pagemoe/actions/runs/49213387535) · [Six raw trials](../docs/depth.json)

| Task | Five guesses (s) | Six guesses (s) | Target decode scans | Linux reads (GB) |
|---|---:|---:|---:|---:|
| New disk question | 179.57 | 136.19 | 2 → 1 | 42.30 → 27.58 |
| Python | 144.28 | 111.36 | 2 → 1 | 42.68 → 29.88 |
| Counting | 173.63 | 135.44 | 2 → 1 | 42.26 → 29.69 |

**Both prespecified checks passed.** All 24 paired emitted IDs agreed. The new question was run first. Six guesses cut its generation time by 24.2% and Linux reported 14.72 GB fewer storage reads. The answer stopped at “Storing model weights on a disk can”. It never reached the requested drawback. The transfer result concerns prefix speed alone.

The ceiling matters. With seven predictions left after prefill, five correct guesses and a bonus still leave one prediction for a second scan. Six correct guesses and a bonus exactly fill the remaining budget. This discrete boundary and high draft agreement favor the larger cap. We have no evidence that six is better in general. This test held depth fixed, excluded prefill guesses and ran on a separate VM from the llama.cpp comparisons. Its results cannot be subtracted from those earlier times.

To rerun with the measured settings, use `--fixed-draft --draft-tokens 6 --resident-mib 4096` alongside `--auto --draft .cache/qwen3`. The default remains five with confidence and cost gating. The [test harness](depth.py) records output IDs, first emission, total time, per-scan decisions and Linux counters.


## How the engine works

**Keep a stable set of packed blocks.** Every dense layer runs on every step. A small least-recently-used cache can miss on every block of this cycle. PageMoE keeps whole packed row groups in admission order, including their scales and biases, and streams the remainder without evicting them. This is ordinary, swappable memory. At each forward pass it estimates a byte budget as the smaller of the user limit and one third of available memory plus current holdings after subtracting a 1 GiB reserve. It drops the most recently admitted blocks first, invalidates the cache when the window is resized, and never changes a checkpoint. File cache and the new allocations compete for RAM. A cache hit saves a logical read, which might otherwise have been a cheap OS cache hit.

**Verify greedy continuations.** A pinned Qwen3 0.6B model consumes the exact target prefix. The target evaluates the current ID and the guesses together with a causal mask. Only the matching prefix is emitted. The first mismatch is replaced by the target choice, or one bonus token is emitted if the whole proposal matches. Both KV cursors advance only to committed positions. Draft EOS stops proposals. Target EOS ends the response. Only deterministic greedy decoding is supported. Matching IDs in the experiment do not establish bitwise logit equality on all hardware.

**Measure the price of another position.** On the first prompt tile, every 64th packed projection block starting with the first is timed at width one and up to five using the same bytes. The sampled reads use the standard reader. Extra compute and any lost read parallelism count towards first-token time. The probe never rereads a block. A one-position tile without probes uses a fallback marginal ratio of 0.15. The untiled output head is outside this calibration.

For sampled single-position compute time $C$, estimated I/O time $I$ scaled to the sample size, resident fraction $r$ and nonnegative incremental compute estimate $D$, the heuristic uses

$$m = D / (C + (1-r)I).$$

At depth $k$ let $S$ be the product of the draft's top-token probabilities so far. Let $E$ be one plus the sum of these prefix products. Include a candidate of probability $p$ if

$$S p (1 + k m) > E m.$$

This follows by comparing $(1+(k+1)m)/(E+Sp)$ with $(1+km)/E$. It approximates the expected target time per emitted token. Top-token confidence can be poorly calibrated for agreement with a different model. The rule ignores draft overhead, nonlinear kernel costs, correlated reads and future cache replacement. The fixed-depth comparison tests whether paying for this heuristic was worthwhile. A single observed speedup over plain decoding cannot answer that question.

**Fit proposals in the last prompt group.** In a separate experiment, `--draft-prefill` gives the 0.6B model the prompt before the target finishes it. For a final tile with $n$ input positions and capacity $W$, propose up to $\min((-n) \bmod 8, W-n, k, L-1)$ tokens for output limit $L$ and draft cap $k$. The runtime computes the vocabulary head only on the last true prompt position and the proposed positions. It reuses the validated prefix of both KV buffers. This adds arithmetic and delays first emission but never adds another eight-position kernel group to a weight block. A full group has zero spare positions. This option always uses a fixed cap during prefill, since sampling the same target pass cannot inform guesses already submitted.

## A scan bound from incomplete traces

[Analysis code](frontier.py) · [Exhaustive checks](../tests/test_frontier.py)

Fix the prompt, greedy target ID sequence and deterministic draft. Exclude the token produced by prefill. At each subsequent transition, label a known match with `+`, a known mismatch with `-`, and an untested position with `?`. A full-match bonus does not tell us whether the draft would have guessed that token. Nor does an early stop. Merge only traces with identical inputs, outputs, and draft configuration apart from how many guesses were requested. Contradictory observed decisions invalidate the analysis.

A scan with at most $k$ guesses covers at most $k+1$ transitions, and a mismatch has to end a scan because the continuation beyond it is invalid. Split the trace just after each mismatch. For each nonempty segment of length $L$, at least $\lceil L/(k+1)\rceil$ scans are necessary. Filling each scan to capacity or the next mismatch attains that bound if the available proposal depth can be freely chosen. Summing gives the minimum. Replacing all unknowns with matches or all with mismatches gives the two tight endpoints **over completions of the partial Boolean trace**. The real draft has a single continuation. We cannot infer which unseen choices it would make or whether its EOS handling would allow every hypothetical extension.

The solver is linear in response length per depth. Tests compare it to independent shortest-path enumeration on all 1,023 complete masks of lengths zero through nine at eight depths and every completion of all 729 partial masks of length six at four depths. This bounds scans within one greedy proposal path. It does not bound wall time, tree proposals, or algorithms that speculate during prompt processing.

## Controls and limitations

- The first comparison uses two separate Ubuntu 24.04 GitHub-hosted runners with four logical CPUs each. Each runner attempts all configurations **sequentially** on one prompt. The second prompt reverses the order. The retry, fusion check and depth study ran separately. One trial per setting on each prompt cannot isolate differences in cache state, host speed or order. There is no confidence interval.
- PageMoE uses [MLX 32B 4-bit](https://huggingface.co/mlx-community/Qwen3-32B-4bit/tree/bcaaf7f538adf166c1080a2befdb4f6019f66639) and [MLX 0.6B 4-bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8). All modes use the automatic window and reader policy. Resident modes cap additional packed blocks at 4 GiB. Drafts are capped at five, including the fixed policy, subject to the remaining output budget and draft EOS.
- [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) uses the official [Q4_K_M 32B](https://huggingface.co/Qwen/Qwen3-32B-GGUF/tree/938a7432affaec9157f883a87164e2646ae17555) and optionally [Q8_0 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a) with draft-simple, five guesses maximum. The server uses four threads, one slot, 1,024 context, no warmup, no prompt cache, and greedy generation. This compares usable stacks. Different quantizations prevent a kernel-only or matched-weights interpretation.
- Each process starts fresh. The elapsed timer excludes download, model loading and startup. PageMoE verifies the full target digest before timing and tokenizes inside the timed call. llama.cpp receives the same input IDs through a loopback streaming request and may fault mapped pages during generation. PageMoE times generator yields. Decode speed is seven intervals divided by time between first and eighth emission. The p95 gap describes seven intervals only. Inspect individual timestamps for bursts. Neither prompt measures general quality or conversational speed.
- RSS includes mapped pages present in the process, excludes some filesystem cache and is sensitive to the loader. Linux storage counters include readahead and omit cached reads. Server counters cover the server process. The storage counter for PageMoE includes draft activity, while its weight-window counters include only the target. Downloaded weights stay outside git. Energy, price per token and human effort were not measured.

## Reproduce

Start with the [installation instructions](../README.md#quick-start). Check both downloads and their combined footprint before fetching. The small model needs about 347 MB. The 32B target needs another 18.44 GB. Use an existing verified draft directory. The first `ask` below stages the draft if absent.

```sh
pagemoe fit qwen3-32b --cache .cache
pagemoe ask qwen3 "Hello" --cache .cache --tokens 1
pagemoe ask qwen3-32b "Write a Python function to add two numbers." \
  --cache .cache --auto --resident-mib 4096 --draft .cache/qwen3 --tokens 8
```

Use `--fixed-draft` to skip probes and always attempt the cap, `--draft-tokens 1..7` to change the cap, and `--verify` for a separate slow comparison against PageMoE's original greedy path. Remove either the draft or resident flag for ablations. Replace `--cache .cache` with `--directory .cache/qwen3-32b` for fully offline operation.

The original run used the [initial workflow](https://github.com/rudycelekli/pagemoe/blob/9ef3e1e7ed281b991e08f2d674ddabcab89995fa/.github/workflows/duel.yml) with default repacking. The current launcher disables repacking, as used in the counting retry. The [integration workflow](../.github/workflows/duel.yml) pins the Linux build and validates download hashes. The local comparison needs Linux, both MLX model directories and both GGUF files under the same root, the specified llama-server on PATH, and the OpenMP build. Use the thread environment in the workflow.

```sh
python -m research.duel .cache count
python -m research.duel .cache code
python -m research.duel .cache count --paired
python -m research.fuse --root .cache
python -m research.teacher .cache/qwen3
python -m research.depth --root .cache
python -m research.frontier docs/duel.json
python -m unittest discover -s tests
```

## Prior work and a falsifiable next study

[Leviathan et al.](https://arxiv.org/abs/2211.17192) established speculative decoding. [SpecExec](https://arxiv.org/abs/2406.02532) and [SpecOffload](https://arxiv.org/abs/2505.10259) address offloaded inference. [DISCO](https://arxiv.org/abs/2405.04304) studies dynamic lookahead. [SpecDec++](https://arxiv.org/abs/2405.19715) also addresses adaptive proposal length. [LibraSpec](https://arxiv.org/abs/2608.08721) applies marginal-gain optimization to diffusion proposals. [SpecSearch](https://arxiv.org/abs/2611.22296) considers hardware-aware optimization. [LLM in a Flash](https://arxiv.org/abs/2312.11514) considers flash access on memory-limited devices. This pilot establishes no claim of priority.

The hypothesis worth testing is that measurements taken from borrowed weight blocks improve draft depth decisions as the CPU storage bottleneck changes. Freeze the controller, then compare against the best fixed depth selected on separate development data, a confidence-only policy, both llama.cpp modes, and a no-residency control. Randomize execution order within hardware and workload, separate cold and warm starts, and include sustained 128-token continuations on 8, 16 and 24 GiB machines with different drives. Report paired latency intervals, stalls, memory pressure, bytes read and every target mismatch. Reject a speed claim if it disappears after draft cost, calibration and first-token time are included or fails to generalize to held-out machines.

## Can a partial trace rule out a fixed draft depth?

[Exact solver](breakeven.py) · [Independent exhaustive tests](../tests/test_breakeven.py)

**Model, separate from the measured timings.** Consider a deterministic draft that always proposes the full allowed depth, except for the output length cap. Exclude EOS, variable confidence cutoffs and prefill fusion from this counterfactual. Let $T$ be the number of post-prefill predictions, $P$ the number of target passes and $Q$ the number of proposals including those thrown away after a rejection. Normalize a target pass to one. At constant extra cost $c$ per proposal, the modeled savings over greedy decoding are $T-P-cQ$. The break-even price is $(T-P)/Q$. This hypothetical cost includes both extra target arithmetic and draft work. It omits fixed setup, burst latency and nonlinearities. It is not the sampled runtime price used by the controller.

A simple scan bound cannot generally give the correct price interval. The number of proposals and the number accepted depend on the **same** hidden decisions. For each cursor $i$ and chosen depth $d$, let $k=\min(d,T-i-1)$. For every possible accepted length $a$ between zero and $k$, add an edge to $i+a+1$ if the first $a$ labels allow matches and either $a=k$ or label $i+a$ allows a mismatch. Assign the edge savings $a-ck$. This charges all $k$ guesses even when the first one fails.

Each completion of the unknown labels follows one path. Conversely, any such path is attainable by a completion because successive edges constrain disjoint positions. After a mismatch the uncommitted guesses have no effect. Thus shortest and longest path values **exactly** bound modeled savings over all compatible Boolean completions. The graph has $O(Td)$ edges. For $d>0$ and $T>1$, every path has $Q>0$. The extremal savings functions are strictly decreasing in $c$. Starting at zero, repeatedly find the extremal path at the current price, then replace the price with that path's exact ratio of saved scans to proposals. A nonzero residual strictly improves the chosen ratio after the first iteration. Finitely many paths and rational arithmetic give termination at the extremal break-even price.

The lower endpoint is the price below which *every* completion saves modeled work at this depth. Above the upper endpoint *none* save work. Between them, unknown decisions matter. A maximin depth can instead maximize the worst-case savings at a specified price, allowing depth zero to abstain. This is a retrospective diagnostic. It uses observations from the evaluated trace and cannot be reported as a prospective scheduling win.

### Independent evaluation plan

1. Freeze model revisions, generation rules, prompts, runner image, depth candidates, estimator parameters and exclusion criteria before held-out timing. Treat both pilot prompts as development. Keep task families and physical machines disjoint across development and test.
2. For a second measurement of a trace, replay only the small draft along each true committed prefix. Recover missing decisions without another target scan. Test whether the reconstructed trace reproduces actual fixed-depth passes, recording draft EOS separately. Treat disagreements as failures of the model assumptions.
3. Compare the best development-tuned constant, confidence-only, sampled-cost, sampled-cost without residency correction, and fused variants. Include direct and speculative llama.cpp. For a same-weight control compare only PageMoE modes with identical target hashes.
4. Cross available RAM, drive type, prompt length, output horizon and workload. Measure latency to first useful output, end-to-end time, gaps, throughput, memory pressure, read traffic and calibration overhead. Publish timeouts and failed jobs. Use randomized blocked repeats and cluster uncertainty by machine and prompt, avoiding token-level pseudo-replication.
5. Require zero greedy mismatches under a fixed target. A latency advantage must survive calibration, draft and positioning costs and reproduce on independent machines. Test whether the break-even model predicts gain direction on held-out hardware, including cases where plain decoding wins. If these fail, retain the bounds as a diagnostic and withdraw the general speed claim.
