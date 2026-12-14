# Learning when a CPU should speculate

[Explore the recorded replies](https://rudycelekli.github.io/pagemoe/device.html) · [Frozen study](device-plan.md) · [Raw data](../docs/device.json) · [Run locally](../integrations/llama/README.md#learn-device-costs)

**A 32B model finished one Python rename in 78.67 and 77.72 seconds.** The fastest of six unmodified llama.cpp controls took 109.75 and 108.17 seconds. That is 28% less request time. All 18 runs produced the same correct 138-token edit. This was Qwen3 Q2_K on a four-CPU Linux VM with a 14 GiB limit. The first token still took 24–25 seconds. The longest pause was 8.86 seconds. Calibration cost 182 seconds, equivalent to about six similar savings. [Inspect the answers](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=rename).

**The 32B letter went the other way.** Wide took 132.36 and 130.69 seconds. Lookup 24 took 84.80 and 84.35. Across the two studies the candidate met the timing, quality and token requirements on two of eight original large-model comparisons and two of four follow-ups. All four were edits to Python code. No open-ended Python or email case passed the quality screen. No large-model candidate recovered first-use calibration on one request. We did not test a physical low-end laptop.

**The scientific question is still open.** A separate simulation on 1,789 public reference edits did not establish that learning from skipped positions beats learning from issued guesses. The [14B rename repeated on AMD](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=rename&rep=1), while the [32B refactor lead disappeared](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=refactor&rep=1). The new scheduler combines several changes. The end-to-end wins alone cannot establish which one matters.

## What changes on your machine

When a model writes a reply, the CPU often reads the same weights over and over. If the next few words are predictable, the target can check several guesses together. A wrong guess wastes work. The time to check a block also varies with the machine and the model. PageMoE measures that time and learns when the text is predictable enough to justify it.

The [earlier controller](pulse.md) could get stuck after skipping a neural draft. Each skipped step made the smaller model more expensive to restart. This experiment removes the second model. A candidate is a deterministic function of the input and already committed IDs. We can reconstruct the guess even if we chose to do nothing at that point. This lets us learn how often guesses would have worked without scheduling extra target passes to label them.

### Measure a device

The [GGUF probe](../pagemoe/device.py) makes one separate greedy request on a fixed public prompt about bookshelves. The prompt and answer are unrelated to the measured requests. Each of five cycles measures five widths in a rotated order. With w guesses, the verifier processes w+1 input positions. We deliberately submit dummy proposals to time the work, including rejections. Each next decision closes the preceding interval. The persisted profile contains five median microsecond values, a version, a creation time and a fingerprint. No prompt, token IDs or reply text is stored there. It expires after seven days. A different CPU description, OS release, reported memory, thread count, CPU allowance, binary digest or target hash can trigger a new profile. Similar hardware can share a fingerprint. This does not identify a unique physical machine or measure its temperature.

The native implementation directly times five passes at each supported width with private scratch KV and synthetic IDs. It keeps the estimates on the decoder instance. The experiments count calibration separately. Setup includes opening the server or constructing the decoder. Initial GGUF checkpoint verification and downloads sit outside the request clock. The private Unix socket includes streaming and prompt processing in request time. For native runs each ID arrival is recorded in the calling process.

### Learn from positions the scheduler skipped

The [C++ controller](../integrations/llama/device.h) and [Python implementation](../pagemoe/horizon.py) each search for a matching ending in the prompt or earlier reply. They inspect up to 24 tokens per possible alignment. A prompt alignment can contain one mismatch at a two-point penalty. A longer prompt match can transfer a consistent single-token correction supported by two exact neighbors on either side. Earlier reply matches require exact suffixes. Ties favor earlier support. The original candidate contains up to eight tokens and stops before an end marker. The follow-up extends that maximum to 32 and adds widths 16 and 32.

For each origin n with a candidate, the controller stores the match class and its proposed tokens until the labels mature. There are four classes, split by source or generated text and a match score threshold of eight. For every candidate prefix of length j, the label becomes observable at n+j. The label equals one exactly when all j guesses match the next j committed IDs. A miss is still a label at each later horizon. This happens whether the controller asked for zero, one or many guesses. It also happens at positions passed over by a successful block. At most eight outstanding origins and eight guesses per origin are needed in addition to the existing token history for Device. Wide uses a bound of 32 for each.

**Partition invariance on a fixed token stream.** Given a fixed prompt and a committed sequence through position N, each origin i and supported horizon j with i+j ≤ N contributes exactly one label. Both its proposal and class depend only on the prefix through i. Its outcome depends only on the next j IDs. Advancing a block in chronological order therefore adds the same multiset of labels as advancing its tokens individually. By induction over blocks, the counts and outstanding labels at N are independent of earlier scheduling choices. Timing estimates and spent credit still depend on those choices. Real batch shape changes can change numerical decisions and the token stream, so this statement does not guarantee equality across executions.

### Decide and bound the downside

For each match class and horizon j use the empirical fraction of matching prefixes with eight prior observations. The hand-set priors and integer rounding are in [the implementation](../integrations/llama/device.h). The estimated progress for width w is one plus the sum of these fractions through w. This follows from writing matched prefix length as a sum of indicators. The fractions are heuristics and can be noisy.

Let C(w) be the measured median time to verify w guesses, with S = C(0). Each request starts with live costs equal to C. After observing a step the controller updates that width’s live cost with weight 1/8 and clips the new sample to between half and twice its original price. It selects the feasible width with lowest live cost per expected token and requires more than 2% predicted savings versus a plain step. The separate spending check always uses the original profile.

**A bound in calibrated microseconds.** After prefill has produced the first ID, let m count subsequent committed predictions and W the sum of the calibrated costs of completed calls. Initially m = W = 0. The available credit is 4S + mS − W. Allow a call of width w only when C(w) ≤ S + credit. Every call advances at least one ID, even if all guesses fail. Thus after a call advancing a IDs,

```
new credit = credit + aS − C(w) ≥ (a−1)S ≥ 0
W ≤ (m+4)S
```

Zero guesses always remain feasible. This is an accounting result at fixed calibrated prices. It does not bound observed wall time, model loading, memory traffic, token pauses or output quality. In particular, a no-guess pass through the speculative infrastructure can cost more than plain llama.cpp.

### What could a better scheduler save?

For a fixed transcript with T predictions including the terminal ID, let A(n,w) be the matching length at prefix n, truncated to width w. The [offline evaluator](device_replay.py) solves a shortest path over candidate prefixes.

```
D(T) = 0
D(n) = min_w [ C(w) + D(n + 1 + A(n,w)) ]
```

Edges move strictly forward. The oracle sees the future and drops the credit constraint. It lower-bounds the calibrated score of schedules using the same candidate generator and actions. It has no access to alternative guesses or kernels. The dashboard compares it with fixed-price replays that observe either every available prefix or only the guesses actually issued. The real controller also updates timing estimates. A separate exploratory simulation switches price tables between VMs running the same model, then charges every scheduled call at the original VM’s prices. This isolates the arithmetic effect of price changes. It cannot predict actual hardware transfer.

### The price of a spending limit

An additional diagnostic computes the exact lower bound **with** the four-step reserve. For an edge starting at n, extending a path that has already spent P is feasible if P+C(w) ≤ (n+4)S. At each prefix keep only the cheapest feasible cost. It dominates every more expensive path there, because future candidates depend only on the committed IDs and a smaller P leaves at least as much credit. Plain steps ensure reachability. The difference between this optimum and D(1) isolates the price of the constraint in this model.

We also compute the smallest starting reserve that would allow an unrestricted optimal path. For each unrestricted path prefix keep the lexicographically smallest pair of total cost and required reserve. On an edge the new reserve is max(previous reserve, P+C(w)−nS). A higher-cost path to the same prefix cannot be globally optimal, because replacing its prefix preserves every possible continuation and lowers total cost. At equal cost the lower reserve dominates. Both passes cost linear time in answer length times the number of widths once the candidates are known. [Exhaustive path tests](../tests/test_transfer.py) check the recurrence on small examples. Both additional diagnostics are exploratory.

## Measurements

Each pair is forward / reverse order, in seconds, measured from request through final stop. Setup and calibration are separate. IDs count visible tokens for the candidate. Fastest clean names the best unmodified control in each order. Select a trial for the full distribution of timings and original job.

### Device · primary pilot

[Eight jobs](https://github.com/rudycelekli/pagemoe/actions/runs/49370008514) · [Frozen protocol](device-plan.md) · 120 measured requests.

| Trial | IDs | Device | Plain | Fastest clean | Fixed | Paced | Calibration | Verdict |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| [14B revision](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=revision) | 158 / 158 | 40.30 / 42.26 | 67.64 / 69.24 | lookup24 39.85 / 40.11 | 48.94 / 49.25 | 36.42 / 39.32 | 34.90 | Time |
| [14B refactor](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=refactor) | 169 / 169 | 45.81 / 46.25 | 63.92 / 64.33 | lookup24 49.36 / 49.36 | 46.65 / 47.32 | 44.41 / 44.71 | 32.25 | **Win** |
| [14B code](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=code) | 217 / 217 | 88.83 / 89.68 | 88.42 / 88.59 | stock2 79.88 / 79.84 | 89.00 / 88.91 | — | 35.61 | Quality or length, Time |
| [14B writing](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=writing) | 119 / 119 | 36.47 / 36.61 | 33.17 / 33.65 | lookup8 30.52 / 30.52 | 32.66 / 32.29 | — | 23.62 | Quality or length, Time |
| [32B-Q2 revision](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=revision) | 158 / 158 | 108.82 / 109.06 | 138.38 / 137.84 | lookup24 105.80 / 105.21 | 110.11 / 109.47 | 95.13 / 95.63 | 78.48 | Time |
| [32B-Q2 refactor](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=refactor) | 169 / 169 | 124.15 / 122.98 | 147.56 / 148.74 | lookup24 124.23 / 123.51 | 122.62 / 120.21 | 112.69 / 111.75 | 77.64 | **Win** |
| [32B-Q2 code](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=code) | 199 / 199 | 157.68 / 160.74 | 156.87 / 153.51 | stock2 149.50 / 149.97 | 157.73 / 156.30 | — | 96.83 | Quality or length, Time |
| [32B-Q2 writing](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=writing) | 129 / 129 | 112.68 / 111.05 | 109.53 / 107.43 | plain 109.53 / 107.43 | 114.35 / 110.40 | — | 78.04 | Quality or length, Time |

### Wide · new tasks

[Four jobs](https://github.com/rudycelekli/pagemoe/actions/runs/49374925845) · [Follow-up plan](wide-plan.md) · 72 measured requests. The code rename and letter are new examples. Each job uses one seven-width calibration. Device receives its first five prices. Wide uses all seven. These are distinct from the original prompts and machines.

| Trial | IDs | Wide | Plain | Fastest clean | Device | Paced | Calibration | Verdict |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| [14B letter](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=letter) | 148 / 148 | 26.74 / 44.23 | 45.77 / 44.62 | lookup24 19.95 / 20.05 | 28.66 / 28.58 | 43.69 / 44.14 | 49.71 | Time |
| [14B rename](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=rename) | 138 / 138 | 28.48 / 27.79 | 61.81 / 61.73 | lookup8 43.08 / 41.82 | 38.38 / 36.53 | 35.35 / 34.32 | 75.82 | **Win** |
| [32B-Q2 letter](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=letter) | 148 / 148 | 132.36 / 130.69 | 127.78 / 130.27 | lookup24 84.80 / 84.35 | 114.94 / 115.86 | 130.47 / 128.89 | 176.77 | Time |
| [32B-Q2 rename](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=rename) | 138 / 138 | 78.67 / 77.72 | 123.73 / 123.00 | stock2 109.75 / 108.17 | 98.62 / 100.23 | 89.89 / 87.02 | 181.98 | **Win** |

### Native Mac · separate runtime

24 requests. All four tasks shared one 10.70 s calibration. Here the candidate must beat native plain and native Paced. These rows are excluded from the llama.cpp results.

| Trial | IDs | Device | Plain | Paced | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| [4B revision](https://rudycelekli.github.io/pagemoe/device.html?size=4B&task=revision) | 158 / 158 | 34.13 / 32.10 | 55.08 / 52.98 | 35.15 / 35.50 | **Win** |
| [4B refactor](https://rudycelekli.github.io/pagemoe/device.html?size=4B&task=refactor) | 168 / 168 | 40.03 / 36.63 | 62.06 / 62.74 | 38.92 / 35.90 | Quality or length, Time |
| [4B code](https://rudycelekli.github.io/pagemoe/device.html?size=4B&task=code) | 222 / 222 | 58.65 / 58.97 | 55.49 / 60.84 | 66.97 / 55.58 | Quality or length, Time |
| [4B writing](https://rudycelekli.github.io/pagemoe/device.html?size=4B&task=writing) | 172 / 172 | 61.48 / 67.89 | 46.94 / 63.00 | 62.46 / 60.35 | Quality or length, Time |

### How long do readers wait?

Times in seconds for the candidate in each order. Last column uses the smaller of the two verified savings versus the fastest clean control, before setup. A dash means the full speed and quality test did not pass.

| Trial | First token | p95 gap | Maximum gap | Replies to recover calibration |
| --- | ---: | ---: | ---: | ---: |
| [14B revision](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=revision) | 9.41 / 9.39 | 1.60 / 1.69 | 1.64 / 1.89 | — |
| [14B refactor](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=refactor) | 11.03 / 11.01 | 1.53 / 1.52 | 1.61 / 1.63 | 11 |
| [14B code](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=code) | 5.12 / 5.18 | 0.58 / 0.60 | 1.80 / 1.76 | — |
| [14B writing](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=writing) | 3.49 / 3.73 | 0.91 / 0.84 | 0.97 / 0.97 | — |
| [32B-Q2 revision](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=revision) | 27.04 / 27.34 | 4.45 / 4.46 | 4.54 / 4.51 | — |
| [32B-Q2 refactor](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=refactor) | 28.52 / 27.55 | 2.66 / 2.61 | 4.51 / 4.44 | 931 |
| [32B-Q2 code](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=code) | 15.14 / 15.50 | 0.76 / 0.77 | 1.65 / 1.24 | — |
| [32B-Q2 writing](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=writing) | 17.10 / 16.98 | 0.76 / 0.78 | 2.70 / 2.62 | — |
| [14B letter](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=letter) | 5.29 / 5.23 | 0.95 / 0.38 | 1.96 / 0.96 | — |
| [14B rename](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=rename) | 8.86 / 8.72 | 0.60 / 0.57 | 3.28 / 3.18 | 6 |
| [32B-Q2 letter](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=letter) | 24.22 / 24.42 | 0.75 / 0.73 | 6.50 / 6.38 | — |
| [32B-Q2 rename](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=rename) | 25.10 / 24.19 | 1.92 / 2.58 | 8.86 / 8.50 | 6 |

The fixed-price comparison helps separate the device profile from the rest of the algorithm. Among the four original large-model edits, Device beat Fixed twice on each notice and on the 14B refactor. It lost twice on the 32B refactor. Paced beat Device in all eight edit runs. In the follow-up, Wide beat both Device and Paced on the new rename in both orders on each model. It split orders against each method on the 14B letter and lost both on the 32B letter.

The 32B refactor’s original winning margins were only 0.08 and 0.53 seconds. That qualifies by the predeclared sign rule. These differences are too small to support a practical advantage. The code generation examples on all three sizes expected Python to print a bare None in two doctests. The two 32B email variants and the 14B email were under 115 words. The Mac invitation invented a date. All reviews are keyed by output hash.

The optional [local workload selector](../pagemoe/routes.py) was added after seeing pilot data. It uses one checked local example and minimizes the worse of the two time ratios to plain, including setup. If no matching, correct target-only result saves at least 5% twice it falls back to plain. Retrospectively it picks Paced on both models for the first two edits, lookup 24 on both letters and Wide on both renames. It falls back to plain on new code and writing. These are decisions on the same examples used for selection. Measuring their transfer to new requests requires a fresh study.

### Reading the results

- The 14B model uses Q4_K_M and the 32B model uses Q2_K. Use the within-job controls. CPU models, quantization, prompts and virtual machines differ. Containers used a four-CPU quota, 10 or 14 GiB of memory and zero swap. No inference network. Staging and compilation were separate. Cache eviction is advisory. Cgroup peak includes reading the verified files.
- Each GGUF job built [unmodified llama.cpp b13171](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa) before applying the adapter. The original five clean arms were greedy, neural widths one and two with Qwen3 0.6B Q8_0, and lookup limits eight and 24. All used the same CPU flags with repacking disabled, one slot, 1,536 context positions, temperature zero, no prompt cache and a 512 prediction cap. These controls do not exhaust llama.cpp configurations. Paced is the prior PageMoE method for edits. Fixed starts with a generic price curve at the measured single-step scale. Both fixed and measured versions adjust prices while decoding.
- A win on GGUF requires correct, complete 128–512-token answers and identical IDs with plain and the fastest clean speculative control in each order. The candidate must be stable and finish before all five clean controls twice. Fixed and Paced are additional comparisons. The paired native run instead compares with native plain and Paced. The native target uses a different checkpoint format and runtime. It runs on a 24 GiB M4 Pro with a 32-token tile, adaptive readers and an 8 MiB weight window. The window excludes KV, scratch, other process memory and OS caches. No native CPU or RAM ceiling was enforced.
- The dashboard’s calibration payback uses the smaller request saving across the two orders. It assumes repeated equal savings and omits setup. Its cold view adds setup and one full calibration to each Device request as an arithmetic scenario. The real trials reused calibration across orders. Startup, prompt length and pauses may dominate the choice on an interactive machine.
- Review was by an assistant, without independent grading. The Python check parses literal doctest expressions and compares them with a separate oracle. It does not execute generated code. In particular, Python does not print a bare None as a doctest result. Both edit checks ignore outer whitespace. The two writing checks cover an exact notice revision and a new invitation, separately.

### Trace completeness and independent repeats

Three original controller traces each lack one internal step record. Full client timestamps, output IDs, durations and server counters were present. At 135 committed IDs on the first 14B rename, the difference between the server total and recorded guesses is two. At 123 IDs on the reverse 32B refactor it is four. For the Device comparator at 136 IDs on the forward 32B letter the difference is zero. These are the three **inferred widths**. Exact missing timer values remain unknown. Neither timer was imputed in the measured results.

The [audit](device_replay.py) fails ordinary incomplete traces. For these three specific job, method and order combinations, it also tests consistency with a single unknown timer. The prior width is nonzero. With earlier choices fixed, only that width’s live cost varies monotonically with this sample. The progress estimate, feasibility and ranking of the other widths stay fixed. Thus selecting the affected width implies an upper bound, selecting its best rival a lower bound, and a third choice is impossible. Intersecting these restrictions along the recorded path gives one interval of compatible clipped samples. The verifier checks both endpoints, token progress, all observed decisions, the ledger and server totals. This shows **compatibility** with the policy. It cannot recover the original clock reading. The original records remain in the data. The inferred step is marked separately with a null timer.

For the rename the entire clipped range from 1,528,804 through 6,115,218 microseconds is compatible. For the refactor only 2,607,466 through 2,686,777 is compatible. For the Device comparator on the letter the compatible clipped range is 2,213,465 through 8,853,860. The parser now handles progress text immediately before a trace marker on stderr. The cause of the original gaps is unconfirmed. We repeated the two comparisons with gaps in the primary candidate in separate jobs. The third gap affects a secondary control. Repeats appear separately in the dashboard and never replace the originals or enter the eight-profile simulation.

Both repeats ran on AMD EPYC 9V74 VMs, whereas both original comparisons ran on Intel Xeon 6975P-C VMs. The new traces are complete. Repeated prompts test reproducibility on a different VM. They add no new task diversity.

| Repeat | Candidate | Best clean | Paced | Calibration | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| [14B rename](https://rudycelekli.github.io/pagemoe/device.html?size=14B&task=rename&rep=1) · [job](https://github.com/rudycelekli/pagemoe/actions/runs/49380469199/job/151977448168) | Wide 28.50 / 28.51 | Lookup 8 40.34 / 40.44 | 33.52 / 33.51 | 70.40 | Win repeated |
| [32B-Q2 refactor](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=refactor&rep=1) · [job](https://github.com/rudycelekli/pagemoe/actions/runs/49380475930/job/151977475444) | Device 167.84 / 165.91 | Plain 165.20 / 163.91 | 174.96 / 174.96 | 92.26 | Win reversed |

The 14B rename repeated with 138 identical content IDs. Wide’s first ID took 9.66 / 9.70 seconds. Its longest gap took 3.32 / 3.30 seconds. On the 169-token 32B refactor the plain control moved ahead. Device’s first ID took 61.57 / 61.46 seconds. Its longest gap took 2.87 / 2.88 seconds. The 32B **rename** is a separate prompt with no second-host repeat. The full release has 250 measured replies, comprising 120 in the initial pilot, 72 in the follow-up, 24 native and 34 repeats.

### Keeping one more attempt available

In the reverse 14B letter, an early miss stranded the policy. At six committed tokens the previous pass took 386 ms. The controller tried eight guesses, all wrong. Credit fell from 915,220 to 199,697 microseconds. The cheapest nonzero width needed a premium of 292,941 microseconds. Even perfect later matches could not be taken. A plain step earns exactly its own fixed cost, so this state is absorbing. The full request took 44.23 seconds, versus 26.74 in forward order.

We added an opt-in retry rule after observing this. Let R be the smallest nonnegative premium max(0, C(w) − S) among nonzero widths for which C(w) < 0.98(w+1)S. Use zero if the set is empty. For a weak source match or an output match require C(w) + R ≤ S + credit. A strong source match uses the original check. A weak speculative call leaves credit of at least R even on total rejection. Ordinary steps preserve it. When a productive width exists and initial credit suffices, at least one such width therefore remains affordable until a strong source match spends the reserve. Candidate availability, predicted gain and successful verification are separate requirements. Any policy with a finite credit balance and strictly positive premiums can eventually exhaust it under repeated misses.

The [fork replay](device_replay.py) uses recorded intervals only until the two decisions diverge. From there both paths use profile medians on the same output. Scores include the common prefix at calibrated prices and exclude prefill. On this reverse-order example the simulated cost fell from 34.58 to 21.36 seconds of estimated work. On the forward order it **rose** from 20.20 to 21.36. These are development simulations. The flag is off in every measured comparison. [Try the experimental rule](../integrations/llama/README.md#learn-device-costs).

## Does learning from skipped positions help?

[Prespecified comparison](label-plan.md) · [Replay code](labels.py) · [Scores by line and VM](../docs/labels.json) · [CodeXGLUE input source](https://github.com/microsoft/CodeXGLUE/tree/ac74a62802a0dd159b3258c78a2df8ad36cdf2b9/Code-Code/code-refinement/data/medium)

**Inconclusive.** Across 1,789 Java reference corrections and eight measured price profiles, the estimated mean saving over updating only issued guesses was **0.073%**. The paired 95% interval was **−0.041% to +0.192%**. The prespecified test required a positive lower endpoint. It did not pass. Learning from all positions cost 0.400% more on average than the best fixed cap chosen separately for each profile in hindsight.

Of 6,546 validation rows, 4,757 were outside the length range. There were no further exclusions for exact duplicates, overlap with the earlier test sources or context length. The target here is a **reference correction** with 128–511 content tokens and a terminal ID. These are simulated schedules, not 14,312 generated answers. No model solves Java tasks here. The simulation holds prices fixed, includes rejected positions in the width cost, and excludes model setup, prefill and controller overhead.

Positive means lower cost for all-prefix learning. Compute each paired percentage relative to its comparator, average across profiles within an input and then across inputs. Sample inputs with replacement 2,000 times using seed 1432, keeping all profiles together. The interval is conditional on these eight profiles and input sampling. Correlated code patterns, public-data exposure and differences between reference and model outputs limit interpretation.

| Comparison | Mean saving | Helped | Tied | Hurt |
| --- | ---: | ---: | ---: | ---: |
| Issued guesses only | +0.073% | 1083 | 0 | 706 |
| All horizons at decision points | -0.109% | 666 | 9 | 1114 |
| Ignore all feedback | +0.037% | 1066 | 0 | 723 |
| Plain | +27.760% | 1788 | 0 | 1 |
| Best fixed cap in hindsight | -0.400% | 840 | 0 | 949 |
| Unconstrained oracle | -14.762% | 0 | 0 | 1789 |

| Profile from job | All prefixes vs issued only | Helped | Tied | Hurt | Best fixed cap |
| --- | ---: | ---: | ---: | ---: | --- |
| 14B code | -0.338% | 554 | 21 | 1214 | cap8 |
| 14B refactor | -0.536% | 766 | 29 | 994 | cap8 |
| 14B revision | -0.140% | 806 | 411 | 572 | cap8 |
| 14B writing | +0.028% | 129 | 1570 | 90 | cap8 |
| 32B-Q2 code | +0.399% | 356 | 1200 | 233 | cap4 |
| 32B-Q2 refactor | +0.734% | 1308 | 3 | 478 | cap2 |
| 32B-Q2 revision | +0.631% | 1301 | 5 | 483 | cap4 |
| 32B-Q2 writing | -0.195% | 927 | 3 | 859 | cap4 |

The best fixed cap minimizes summed cost for one profile. It uses the largest feasible candidate prefix up to that width without the spending limit. A per-input average percentage can therefore favor a different cap. The perfect oracle has future information. The other feedback variants have the same priors and spending limit as Device.

## Research context and limits

[SuffixDecoding](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7aea253ab34a773967f1e4cdea9e4fb-Paper-Conference.pdf) studies suffix-based proposals. [Not-a-Bandit](https://arxiv.org/abs/2510.20064) studies richer feedback for selecting draft models. [SpecRouter](https://arxiv.org/abs/2612.00644) separates text payoff from system cost and computes offline committed lengths for deterministic drafters at every prefix. [CORE-DRAFT](https://arxiv.org/abs/2612.06332) studies cost-aware draft length in batching. Adaptive speculation and cost modeling have substantial prior work.

Our testable question is narrower. Can reconstructing guesses at every committed origin, including the interior of accepted blocks, improve target-only CPU scheduling with a fixed bound on estimated excess work? The proof describes this implementation. It does not demonstrate priority or measured superiority. One or two tasks per category and two orders cannot support population estimates. A next experiment should randomize label visibility and pricing separately, compare against a tuned suffix implementation, and use independently maintained prompts, functional tests in isolation, blinded writing review and physical low-memory laptops. Report device-level uncertainty and energy per correct answer.

## Verify

Use the [workflow](../.github/workflows/device.yml), [local comparison](../integrations/llama/README.md#learn-device-costs) and [native runner](device_native.py). Recheck the published traces without model weights using a verified local Qwen3 tokenizer.

```sh
python -m pip install -e '.[text]'
python -m research.device_report .cache/gguf/tokenizer.json docs/device.json
python -m unittest discover -s tests -q
```

To regenerate the label simulation, run `python -m research.labels .cache/gguf/tokenizer.json .cache/my-labels.json`. It fetches four pinned files, checks each Git blob and runs locally. The stored simulation includes scores and indices only.

The verifier checks order, tokenization, exact answers, timestamps, calibration, policy traces and conclusions. It cannot authenticate a host, elapsed time or manual review. Public GitHub job links and build hashes supply provenance.
