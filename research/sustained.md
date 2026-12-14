# Complete CPU replies · PageMoE / Gradia Labs

[Interactive results](https://rudycelekli.github.io/pagemoe/sustained.html) · [All token IDs, answers, timestamps and traces](../docs/sustained.json) · [Run an edit locally](../integrations/llama/README.md) · [Why guard the verifier?](guard.md)

**An edit can teach a decoder what to guess next.** When a source says “west” eight times, the first change to “east” tells us something about the other seven. The policy only sees the source and text already verified. It can propose a change elsewhere once two matching tokens on either side support the alignment. The target model still decides every token. A later conflicting example blocks reuse for that token in the current alignment.

This CPU pilot separates the effects of looking up text, aligning after a correction, transferring the correction, and limiting how much extra work a bad guess can create. It also tests a separate neural drafting policy on edits and open-ended responses. The two techniques have different results.

## Repeated edits under a hard resource limit

The [predeclared pilot](repair-plan.md) used a [Linux container](https://github.com/rudycelekli/pagemoe/actions/runs/49219512704) on an Intel Xeon 6975P-C. The cgroup reported 200,000 / 100,000 CPU time, 6 GiB memory and zero swap. This limits the container to two CPU equivalents on a four-vCPU VM. The highest cgroup memory observed across the job was 4.38 GiB, including build, downloads and file cache. No claim of a physical 6 GiB laptop or energy equivalence follows.

Times are seconds from sending the request through the final stream event, including prompt processing. Each cell gives forward / reversed order. The comparator is the fastest tested upstream speculative method for each prompt and repetition. All 36 runs reached EOS, passed the exact edit check and had identical IDs within task.

| Source | Visible IDs | Plain | Fastest speculative llama.cpp | Alignment alone | Transfer | Speed ratio vs fastest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Visitor notice | 153 | 34.92 / 34.79 | 22.53 / 22.35, lookup 24 | 15.20 / 15.09 | 10.14 / 9.91 | 2.22× / 2.26× |
| Meeting notes | 156 | 35.06 / 35.34 | 20.34 / 19.21, lookup 24 | 15.14 / 15.27 | 10.39 / 10.46 | 1.96× / 1.84× |
| One-off memo edits | 135 | 30.32 / 31.18 | 9.95 / 9.81, lookup 48 | 8.65 / 8.62 | 8.82 / 8.63 | 1.13× / 1.14× |

The visitor and meeting tasks each triggered six proposed substitutions per run. Removing transfer while keeping the 48-token cap and alignment raised request time by about five seconds. The negative control triggered zero substitutions. Alignment by itself accounts for its improvement. For the repeated edits, first tokens still took 2.95–3.05 seconds and the longest later gap was 1.43–1.48 seconds. Decode rates of 20.9–22.0 tokens/s describe bursts, not a constant stream.

The three upstream speculative controls were ngram-simple with a three-token key and caps of 24 or 48, and ngram-simple 24 with draft-simple fallback. Plain used the same target. All ran in one patched build with PageMoE disabled for controls. This tests those configurations only. A stronger lookup configuration, a different build or different documents may change the ordering.

## Guarded lookup on a longer source

The [guarded study](https://github.com/rudycelekli/pagemoe/actions/runs/49221432981) used an AMD EPYC 7763 host with the same two-CPU, 6 GiB, zero-swap ceilings. Peak container memory was 4.41 GiB. Host and batch performance differ from the earlier Intel VM. All 20 replies ended naturally and matched the expected text and target IDs.

| Source | Plain, s | Lookup 48, s | Lookup + draft, s | Guarded, s | Unrestricted, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| New 333-token guide | 48.41 / 48.83 | 79.30 / 79.16 | 64.70 / 63.84 | 39.43 / 38.64 | 38.46 / 38.48 |
| Meeting notes, 156 tokens | 22.13 / 22.60 | 40.80 / 40.78 | 33.53 / 34.57 | 19.66 / 19.56 | 21.16 / 20.82 |

On the long guide, the guard delivered 1.64× / 1.65× the speed of the faster speculative control, and took 18.5% / 20.9% less time than ordinary greedy llama.cpp. The fastest method in both runs was unrestricted transfer. This study omitted standalone lookup 24. The result concerns the two tested speculative configurations. The guard protects lookup 48 only.

Replaying the pinned upstream lookup on the identical 333-token transcript gave 36 verifier calls and 995 positions. The guarded trace matched [reconstruction](guard_audit.py) at each of its 11 calls and totaled 379 positions. These counts exclude prefill. The corresponding meeting numbers were 35 → 7 calls and 555 → 207 positions.

**Latency tradeoff.** The long guide took 12.90 / 12.87 seconds to first ID and then averaged 12.55 / 12.92 IDs per second. Its longest gaps were 3.52 / 3.37 seconds. On the first run a uniformly timed glance between first and last IDs would wait 1.55 seconds on average for the next ID, against 54 ms for plain greedy. A p95 taken over gaps conceals that difference because whole batches arrive together. For gaps g, the dashboard computes the mean residual wait as Σg² / (2Σg).

## Adaptive neural drafting

[Original plan](sustained-plan.md) · [CPU policy](../integrations/llama/policy.h) · [Backend integration](../integrations/llama/install.py)

The draft model normally processes proposals before knowing whether the target will keep them. We defer that work, batch only committed positions into the next draft call, and sometimes skip the call by finding a matching source suffix. A partial neural guess can also identify a source continuation within the same verification. The adaptive rule estimates agreement by confidence bin, updates only through the first disagreement and uses measured draft and verification costs to stop early. The probabilities use the draft sampler's candidate set. The threshold and smoothing terms are heuristics.

In the 4B study, fixed neural controls propose up to 2, 5 or 12 tokens. The lookup control adds neural fallback. Deferred replay alone uses a cap of five. Splicing alone permits up to 32 guesses. Adaptive limits neural guesses to 12 within a total of 32. Consequently the latter comparison also changes the cap. No single-mechanism attribution follows from those two modes. Each trace tuple records neural guesses, copied guesses, accepted guesses, pending positions, draft microseconds and remaining round microseconds. A pending count on a copy-only round is outstanding work, not an actual replay. The eager position field is a counterfactual sum of block sizes at the observed depths.

On the [first 32B Linux VM](https://github.com/rudycelekli/pagemoe/actions/runs/49218174872), a four-vCPU Intel Xeon Platinum 8370C with 16.76 GB RAM, every mode produced the same correct 135-token memo. The 19.76 GB Q4_K_M target exceeded physical RAM. All three modes used a 639 MB Q8_0 draft. The adaptive run mixed neural and copied guesses three times and used three copy-only rounds. It accepted 121 copied IDs and actually replayed 43 positions. Eager replay at the same proposed depths would present 195 positions. That last number is an accounting scenario.

| First 32B VM | Setup, s | First token, s | Request, s | Process reads during request, GB |
| --- | ---: | ---: | ---: | ---: |
| Lookup + draft | 88.3 | 39.74 | 291.86 | 114.8 |
| Adaptive | 76.5 | 40.53 | 203.63 | 78.4 |
| Draft 5 | 64.3 | 35.98 | 747.61 | 293.9 |

The adaptive request took 30.2% less time than the faster upstream arm, but ran at just 0.83 decode tokens/s. The longest post-first gap was 29.13 seconds. The measured I/O difference is consistent with fewer target scans. It does not isolate a causal effect of draft replay.

The [fresh 32B run](https://github.com/rudycelekli/pagemoe/actions/runs/49222761817) reversed the common pair and added two draft-free modes on a four-vCPU Xeon Platinum 8573C with 16.76 GB RAM. All outputs again matched. This replication followed the first result and used the same memo.

| Second 32B VM | Setup, s | First token, s | Request, s | Process reads during request, GB |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 164.4 | 68.8 | 380.12 | 79.8 |
| Lookup + draft | 185.7 | 55.0 | 543.50 | 118.5 |
| Lookup 48 | 131.4 | 53.8 | 599.83 | 133.7 |
| Guarded | 124.5 | 55.1 | 446.15 | 97.3 |

Adaptive drafting used 30.1% less request time than the common lookup-plus-draft control here. The ratio was 1.43× on each VM. Both comparisons are CPU-only on one copy-heavy task. The slower VM also shows the user cost clearly. Adaptive reached 0.43 decode IDs/s, with one pause of 59.27 seconds. Faster completion came with a longer initial wait. Wider lookup and guarded lookup were each measured only on this second VM. Against the replayed lookup 48 baseline, the guard reduced 12 calls to 8 while increasing positions from 204 to 210, within the eight-position allowance. Neither 32B test included plain decoding.

On the [6 GiB Linux run](https://github.com/rudycelekli/pagemoe/actions/runs/49218297044) with an Intel Xeon Platinum 8573C, the adaptive method beat all four tested speculative controls on the memo in both orders. The splice heuristic alone performed similarly. The other two prompts failed the strict comparison. Raw seconds below include outputs of different lengths for those prompts, so ratios would conflate speed with changed text.

| 4B task | Adaptive content IDs | Adaptive, s | Fastest upstream speculative, s | Plain, s | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Memo | 135 | 11.92 / 12.09 | 14.02 / 13.99, lookup + draft | 26.55 / 26.63 | Exact, faster both orders |
| Memory guide | 301 | 73.11 / 72.58 | 67.07 / 67.02, draft 2 | 51.96 / 51.38 | Different IDs, too long |
| Python function | 319 | 57.70 / 57.70 | 53.62 / 54.04, draft 2 | 52.77 / 52.78 | Different IDs, incorrect example |

All 48 replies ended naturally and passed the structural checks. Static inspection found five distinct guides of 255–268 words instead of the requested 190. The adaptive Python example gives 2.0 as the first full-window average of 1 and 2. It should be 1.5. The lookup-plus-draft response describes the wrong behavior for a nonpositive window. The plain version passed static review. No generated code was executed. These are assistant reviews, with the notes attached to each exact answer digest. Greedy verification cannot be assumed to imply bitwise output parity across batch shapes. We did not isolate the numerical cause of the observed divergence.

A setup smoke test initially indexed the wrong logit row after replay. The first hosted job was [cancelled](https://github.com/rudycelekli/pagemoe/actions/runs/49217427368) before evaluation. The [fix](https://github.com/rudycelekli/pagemoe/commit/e3b9577) selects the final input row. Smoke results are excluded. On the Mac the separate GGUF comparison stopped at 446,140,416 free bytes during the eighth run. Seven complete records survive, including slower adaptive drafting than lookup plus fallback on the memo. No reversed run was available. The Mac had substantial concurrent work and temporary weights were removed.

## Native Mac measurements

The native verifier used a previously cached 4-bit MLX-format Qwen3 4B checkpoint on a 24 GiB M4 Pro CPU, a 32-token tile, adaptive readers and an 8 MiB weight window. The window is only one buffer. Same-backend comparisons use original PageMoE lookup. This is a separate [native experiment](native_repair.py). Do not compare native and GGUF timing as if the model files or host conditions matched.

| Source | Original native lookup, s | Alignment, s | Transfer, s | Verification calls in that order |
| --- | ---: | ---: | ---: | ---: |
| Visitor notice | 69.7 / 59.6 | 45.6 / 51.0 | 40.2 / 34.8 | 22 / 11 / 8 |
| Meeting notes | 63.7 / 63.8 | 46.6 / 46.8 | 39.6 / 40.4 | 26 / 12 / 9 |
| One-off edits | 36.1 / 33.1 | 33.4 / 33.4 | 38.9 / 32.9 | 11 / 8 / 8 |

On the separate 333-token source the native guard took 79.83 / 76.08 seconds against 123.20 / 140.99 for native lookup. All IDs matched. Verification fell from 33 calls and 720 positions to 13 calls and 361 positions. Unrestricted transfer took 75.18 / 74.93 seconds. The guard imposes a constraint and did not beat unrestricted transfer here. First tokens under the guard took 33.86 / 31.57 seconds. This remains a substantial wait.

## How far does this transfer?

The [external Java stress test](guard.md) rejected unrestricted transfer on general code refinement. The guard addresses that failure by replaying a deterministic baseline on the committed prefix and preserving its unfinished guesses whenever there is no lead. The bound covers calls and issued positions on the same transcript. It does not cover elapsed time. The published counts are simulations on reference code. No model generated those repairs.

In a separate [scope intervention](scope.py), we enumerated all 256 subsets of eight substitutions in each of two documents at four widths. At width 32, transfer saved calls compared with alignment on 20 visitor patterns, tied on 211 and lost on 25. For meeting notes the counts were 16 / 219 / 21. The all-changed transcript saved three calls on each document, matching the native pass counts. These patterns are not sampled user requests. The dashboard lets readers introduce exceptions.

## Relationship to prior work

[SpecDec++](https://arxiv.org/abs/2405.19715) addresses adaptive draft length. [AdaptiveSD](https://arxiv.org/abs/2607.03876) studies CPU policy selection. [AdaPLD](https://arxiv.org/abs/2606.05742) studies adaptive model-free retrieval and branching. [EfficientEdit](https://arxiv.org/abs/2506.02780) reuses source code during edits. [PAN-SD](https://arxiv.org/abs/2612.01605) uses source position to improve prompt matching. Upstream already implements [lookup and neural drafting](https://github.com/ggml-org/llama.cpp/blob/b13171/common/speculative.cpp). These precedents rule out a broad claim to inventing adaptive speculation or edit reuse.

The narrower research question is whether a virtual baseline with a protected residual can make aggressive online correction transfer useful under two simultaneous work bounds. We provide a proof under stated assumptions, an implementation on two backends, the failure that motivated it and tests. We have not established research priority. A credible follow-up needs a new sealed corpus, more devices including physical low-power laptops, stronger tuned baselines, unpatched-build controls, per-document paired uncertainty, energy measurements and a parity study across quantizations. The present sample is too small to infer a general speedup or a conference-level result.

## Reproduce and audit

Build with the [adapter instructions](../integrations/llama/README.md). Use the same executable for every arm. The frozen commands are in [the 4B study](../.github/workflows/constrained.yml), [32B study](../.github/workflows/sustained.yml), [transfer experiment](../.github/workflows/repairs.yml) and [guard experiment](../.github/workflows/guard.yml). For local runs use verified files and omit the CI-only download flag. Set the environment variables shown in the workflows. The research runners use public prompts and write complete transcripts to stdout. Only the one-shot CLI accepts private prompts over a local Unix socket.

Each GGUF trial starts a fresh process with one slot, greedy text, 1,536 context, no GPU layers, no repacking, no prompt cache and no warmup. Filesystem cache is uncontrolled. Native trials reconstruct the decoder in one Python process. Time to first ID includes prefill. Decode rate uses intervals between streamed IDs. Streamed EOS may be included in timings but is excluded from content length. The stricter content gate requires natural termination, 128–512 IDs, the task check and equal IDs. The transfer and guarded tests require parity with all arms. The neural test compares adaptive against all upstream controls and plain where available. Forward and reversed orders must both win. Setup is separately selectable. Linux process read bytes count I/O charged to the process during the request. They are not the model size.

To check the published records without loading model weights, point the command at the pinned local tokenizer. It checks prompt IDs, decoded text, token timing, order, uncached prompt accounting, gate outcomes and guard replay. Independent review of writing and code is still needed. The summary file is derived from the included rows, so this check cannot authenticate the machine or independently prove the measured times.

```sh
python -m research.sustained_report .cache/gguf/tokenizer.json docs/sustained.json --recheck
node tests/check_sustained.cjs
python -m unittest discover -s tests -q
```
