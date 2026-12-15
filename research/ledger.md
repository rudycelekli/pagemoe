# Does a skipped guess help the next decision?

[Gradia Labs](https://gradiahq.com) · [Explore the study](https://rudycelekli.github.io/pagemoe/ledger.html) · [Data](../docs/ledger.json) · [Method and derivation](ledger-method.md) · [Laptop protocol](#laptop-protocol)

**The kernel helped. The extra learning did not show a reliable speed benefit.** On two logical CPUs, sharing weight unpacking across positions reduced median request time by **15.5%** with an identical executable, output IDs and draft counts. The primary adaptive policy, Ledger, passed **zero of eight** strict comparisons against the best stock llama.cpp setting. A simpler secondary policy, Always, passed **two of eight**. We kept both opt-in.

## What ran

[Original jobs](https://github.com/rudycelekli/pagemoe/actions/runs/49440059213) · [Frozen plan](https://github.com/rudycelekli/pagemoe/blob/724c8afd4bc6461e662ca2d62f23e88baade8b69/research/ledger-plan.md) · [Prompts and order](ledger_trial.py) · [Workflow](../.github/workflows/ledger.yml)

Eight Linux VMs each ran a single model and task. Qwen3 14B Q4_K_M had a 10 GiB limit and 32B Q2_K had 14 GiB. Each VM allowed two logical CPUs, two inference threads, no swap and no network during inference. These machines use server CPUs. Laptop power, bandwidth, cooling and sustained performance remain unmeasured.

We asked each model for two Python functions, a studio email and a backup guide. Each task used ten settings twice, once in a seeded order and once in reverse. Every reply started a fresh server with greedy decoding, one slot, no repacking, no warmup and no prompt reuse. That gives 160 original responses. The two orders are repeated observations of the same task. The four prompts are public development examples shared across sizes. We make no population inference.

* **Clean controls** use unmodified llama.cpp b13171 in plain mode, neural draft depths one and two, or prompt lookup widths eight and 24. Neural drafts use Qwen3 0.6B Q8_0.
* **Off** and **Pair** use a single patched executable with stock one-token drafting. Only Pair enables the [two-position kernel](../integrations/llama/pair.h).
* **Always** adds delayed replay of committed positions in the draft and submits every guess. **Censored** learns the cost of verification and updates agreement rates on submitted guesses. **Ledger** also learns from declined guesses. All three share the same paired build and public tracing. The state resets on each request.

Wall time starts at file verification and ends after streaming, server shutdown and trace parsing. It includes tokenizer preparation and excludes building, downloading, admission and checking executables. Request time covers the local completion call and stream. Time to text adds file checks and server setup to the first nonempty fragment. We measure gaps between streamed token IDs. Initial file eviction was requested, then the filesystem cache and VM load were uncontrolled. A fresh process does not imply cold files.

## How much faster?

Savings below are medians of 1 − candidate time / reference time across the two orders of each task. The fastest clean setting is chosen by wall time separately in every order. A raw timing can cover a different answer.

| Comparison | Lower wall time | Median saved | Same IDs | Strict wins | Strict and ≥5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ledger vs fastest clean | 14/16 | 12.4% | 4/16 | 0/8 | 0/8 |
| Censored vs fastest clean | 16/16 | 11.4% | 4/16 | 0/8 | 0/8 |
| Always vs fastest clean | 16/16 | 11.1% | 12/16 | 2/8 | 1/8 |
| Pair vs fastest clean | 15/16 | 8.1% | 12/16 | 2/8 | 1/8 |
| Off vs fastest clean | 2/16 | −7.5% | 12/16 | 0/8 | 0/8 |
| Always vs clean Draft 1 | 16/16 | 18.1% | 16/16 | — | — |
| Pair vs Off | 15/16 | 14.8% | 16/16 | — | — |

Strict wins require lower wall time than **all five** clean controls in both orders. The candidate, plain, Draft 1 and the fastest clean speculative setting must all produce the same IDs across both orders, end naturally with 128–512 content tokens and pass review. The last two rows isolate engineering changes. Both have identical proposed and accepted token counts in every comparison. The kernel alone lowered request time in **16/16**. In the 14B backup task, Pair went first and file preparation took roughly 19 seconds versus six for Off, erasing the request advantage.

| Always on this host group | Wall saved vs fastest | Wall saved vs Draft 1 | Median time to text | Median decode | Median p95 gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14B | 8.2% | 14.4% | 19.57 s | 2.21 tokens/s | 840 ms |
| 32B Q2 | 14.9% | 20.8% | 42.23 s | 1.21 tokens/s | 1,545 ms |

On the fastest complete runs among clean controls, median time to text was 18.46 and 41.58 seconds respectively. **Finishing sooner did not remove the wait for the first text.** A two-thread VM at these speeds is still slow for live chat.

### Which answers passed?

* [14B shipping](https://rudycelekli.github.io/pagemoe/ledger.html?size=14B&task=batches&policy=always) took 175.67 and 175.84 seconds with Always versus 184.68 and 184.40 with plain. Both savings were below 5%. Ledger was slightly faster but omitted a period from an exception message.
* [32B accounts](https://rudycelekli.github.io/pagemoe/ledger.html?size=32B-Q2&task=balances&policy=always) took 334.24 and 291.71 seconds with Always versus 360.00 and 359.61 with plain. This was the sole Always win above 5% in both orders. The answer retains a stray Korean character in the docstring. Its one-pass sums, signed amounts, examples and stated complexity passed.
* All four coding tasks passed content review. The 14B email shifted the authorization duty to a friend. The 32B email switched languages. The guides fell short of 130 words. The systems should receive no quality credit for finishing an inadequate response faster.

An assistant reviewed 22 distinct original outputs by digest without blinding. Eleven passed. [Static checks](ledger_quality.py) verified literal Python examples against independent implementations without running generated programs. Function behavior and complexity received manual inspection. Writing checks counted whitespace words including headings and checked contact text, then review covered facts, instructions and structure. Unseen outputs remain unreviewed. A post-study diagnostic compares the Python function syntax tree with docstrings, formatting, comments and top-level examples omitted. Always matched the fastest control on all eight coding orders by this measure. This cannot establish behavioral equivalence and changes no score.

### Selected repeat on a fresh runner

After inspecting the original shipping result, we selected it for a [separate 20-response repeat](https://github.com/rudycelekli/pagemoe/actions/runs/49451630934) on a Xeon 6975P-C. The original ran on an EPYC 7763. Only the secondary analysis plan changed between the workflow commits. The repeat is excluded from the eight-task totals.

**The strict shipping win did not repeat.** [Always](https://rudycelekli.github.io/pagemoe/ledger.html?size=14B&task=batches&policy=always&repeat=1) finished in 140.00 and 137.26 seconds versus 145.75 and 145.05 for clean Draft 2, the fastest setting here. Its IDs matched the required controls. All three distinct answers failed the exact-multiple example requirement. Five items in pairs and four in threes both leave one item over. The generated comment called one case exact. The independent example checker caught it. Ledger saved 2.7% in one order and lost 3.5% in reverse. The runner, CPU, cache and outputs varied together, so the cause of the change remains unresolved.

Across both workflows, nine jobs took about 700 summed runner minutes, including 621 minutes in the offline comparison steps. This includes concurrent work. It is neither elapsed user time nor a billing statement. No inference API was used. We did not measure energy, user effort or the provider's bill.

## What did the extra feedback buy?

[Secondary plan](ledger-bound-plan.md) · [Cost identity and bounds](ledger-method.md) · [Replay](ledger_audit.py)

Ledger observed 1,947 nonterminal decisions. Of 1,780 offers, 1,415 were accepted. Of 167 skips, **102 guesses agreed** with the next committed token. Hiding the skipped outcomes changed just 34 decisions when scoring the same observed positions. The mean squared probability error was 0.136366 with all outcomes versus 0.136063 with submitted guesses only. Lower is better. When run live, Ledger saved a median 0.2% versus Always and took 0.1% longer than Censored. **No task** met the repeated 5% incremental benefit test against both on matched, reviewed answers.

The secondary analysis was specified after dispatch and before inspecting replies. Under a fixed transcript and fixed one-token candidate at each prefix, accepted pairs form a matching on a path. With missing outcomes, we can bound the maximum number of disjoint hits. Revealing the skipped outcomes narrowed the sum of interval widths from **123 to 60** across 16 paths, a **51.2% reduction in uncertainty by this measure**. No individual path became fully identified. Across 96 shared prefix and candidate combinations with both actions observed, we found zero disagreements on the next ID. That small overlap cannot establish invariance at other prefixes. The dashboard’s hypothetical cost curve uses normalized units. It does not predict seconds.

## Would a reader who stops early see the benefit?

This exploratory analysis was added after looking at the results. [Arrival bounds](../pagemoe/arrival.py) check every content token starting at 128 and also check full process exit. Require matching prompt IDs, output IDs and stop reason. For arrival i, add file and setup time to the observed request timestamp. Assign all remaining wall overhead to the candidate before streaming and to the reference after streaming. This bounds the candidate unfavorably even when we cannot assign the residual exactly.

For each allowed stop, subtract the candidate upper time from 95% of the reference lower time. The minimum is the extra startup cost the candidate could absorb while retaining the margin. A nonnegative minimum implies a 5% lead for any common distribution over these observed stops, by averaging the pointwise inequalities. It says nothing about new requests, cancellation overhead or generating with a shorter cap.

Against **Draft 1**, Always held this lead in all 16 comparisons, with at least 3.35 seconds to spare. Applying review to the first order selected just the four coding tasks, and all four retained the lead in reverse order. Against **plain**, the first 32B accounts run only sustained the lead from token 196. The reverse did so from token 29. The full-answer result obscures this difference. A conservative local selection rule retained plain on all eight original tasks.

## Recompute the study

Use a checkout with the text extra and the pinned Qwen3 tokenizer. Replaying the published JSON needs no model weights. The optional last command uses authenticated GitHub CLI access to compare the input rows with the original jobs while their logs remain available.

~~~sh
python -m research.ledger_report --tokenizer .cache/gguf/tokenizer.json
python -m research.ledger_report --tokenizer .cache/gguf/tokenizer.json --summary
python -m research.ledger_report --tokenizer .cache/gguf/tokenizer.json --verify-jobs
~~~

The [replay tests](../tests/test_ledger_evidence.py) change costs, CPU limits, posterior scores, orders, draft counts and job identities to check rejection. [Synthetic tests](../tests/test_ledger.py) also check cost accounting and bounds exhaustively on short examples. The descriptive summaries separate the selected repeat from the original jobs. Published reviews are inputs to replay. Recomputing the scores cannot validate human judgment.

## Laptop protocol

Use a physical x86-64 Linux laptop with AVX2, F16C and FMA. Run from a PageMoE checkout using Python 3.12, a C++17 toolchain, CMake, Ninja, curl, tar and shasum. This experiment is opt-in. ARM Macs can inspect the data and run the verifier. They cannot run this x86 kernel.

```sh
python -m pip install -e '.[text]'
python -m research.ledger_laptop 14B
python -m research.ledger_laptop 32B-Q2
```

Preflight alone downloads nothing. It checks estimated headroom, files and the paired build. Roughly 9.98 GiB available memory is needed for 14B and 13.09 GiB for 32B-Q2, before allowing for other applications. Use a new build directory. For missing weights the example below downloads approximately 9.65 GB for 14B or 13 GB for 32B-Q2. Change the size consistently. Allow extra disk space for compilation. Never use an untrusted executable.

```sh
sh integrations/llama/build.sh .cache-llama-pair --pair
pagemoe gguf --directory .cache/gguf --size 14B --binary .cache-llama-pair/metered --threads 2 --mode always --download 'Explain how to archive notes.'
python -m research.ledger_laptop 14B --threads 2 --run batches --out .cache/ledger-first
```

Open `.cache/ledger-first/batches.html` locally. Choose `batches`, `balances`, `move`, `backup` or `all`, always using a new output folder. Each task runs 20 full requests and may take hours. Model files remain local and are checked before every run. Reports use public prompts, include the model's replies, guessed token IDs, clocks, CPU model, memory and optional battery and temperature readings. No upload is performed. Unknown outputs require review and cannot confer a strict win. To rebuild a report from a complete local record, use

```sh
python -m research.ledger_report --local .cache/ledger-first/batches.jsonl --report .cache/ledger-first/replay.html
```

Record laptop model, OS, RAM, power mode and whether the device is on AC separately. Avoid unrelated load, let the machine cool before each new comparison, preserve failures and repeat on another day. Keep devices separate. The runner records two inference threads by default. It does not impose the hosted cgroup, memory cap or CPU affinity on a laptop. Sensor snapshots cannot measure energy or rule out transient throttling. Do not treat a low thread count as physical validation.

### Opt in to a local preference

Use a new result directory and add `--learn` to the laptop comparison. The two modes `--mode ledger` and `--mode always` can also be tried explicitly without creating a preference.

~~~sh
python -m research.ledger_laptop 14B --threads 2 --run batches --out .cache/shipping --learn
pagemoe gguf --directory .cache/gguf --size 14B --binary .cache-llama-pair/metered --threads 2 --profile-dir .cache/shipping/profiles --workload batches 'Write a Python function to group orders by destination.'
~~~

The experimental selector checks Ledger and Always against the full strict rule with 5% savings in both orders. It also requires the sustained lead from token 128 over plain, Draft 1 and each order’s fastest speculative control. Among qualifying methods it chooses the largest minimum wall saving. Otherwise it records plain. This rule is separate from the study score. It uses the chosen task as a proxy and offers no guarantee on another prompt.

The profile contains a configuration fingerprint, workload key, mode, wall margin, timestamp and an empty price list. It contains no token traces. The private report beside it contains full public trials. Preferences expire after seven days. Request the same workload, model, build and thread count with `--profile-dir`. Missing profiles, caps under 128, an uncached draft or inadequate draft headroom favor plain. The runtime stops if the target itself cannot fit. An explicit paired mode enforces the CPU and memory checks and never silently changes the requested algorithm.

## Next experiment

The current evidence supports a narrow implementation result and a conditional analysis of missing labels. It leaves the incremental learning hypothesis open. Before a broader performance claim, freeze new coding and writing tasks with independent review and a held-out device split. Separate power sources and repeat after cooling. Include sustained throughput, energy, thermal throttling, first text, paging and full wall time on physical low-memory laptops. Compare against a tuned upstream configuration including repacking, warm reuse and alternative adaptive methods. The current b13171 grid covers five fixed CPU settings. No benchmark here establishes priority, conference acceptance or broad performance on other model families.
