# PageMoE · Gradia Labs

**Run language models on a CPU and see exactly where the time goes.** PageMoE experiments with small memory windows, adaptive reads and speculative decoding. Choose a local model, inspect the replies and compare them with unmodified llama.cpp.

[**Try the browser demo →**](https://rudycelekli.github.io/pagemoe/) · [**14B and 32B results →**](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=rename) · [**CPU setup →**](integrations/llama/README.md) · [Research](research/README.md) · [Gradia Labs](https://gradiahq.com)

[**Project scope and release checks**](PROJECT_SCOPE.md) · What is open, which experiments remain reproducible and where to find historical grades.

| What you want to do | Start here |
| --- | --- |
| See a model running without installation | [TinyStories in your browser](https://rudycelekli.github.io/pagemoe/). The first run downloads 131 MB. |
| Check a laptop before downloading weights | [Install locally](#quick-start) and run `pagemoe gguf-fit` for GGUF or `pagemoe fit` for native checkpoints. |
| Run 14B or 32B on CPU | [Choose a quantization](integrations/llama/README.md#check-your-machine-first) or [try native windowed reads](#check-what-fits-before-downloading). |
| Keep a model open for several requests | [Run a local session](integrations/llama/README.md#keep-a-model-open-for-multiple-requests) or [use an existing Ollama Qwen3 4B Instruct file](integrations/llama/README.md#reuse-an-existing-ollama-qwen3-model). |
| Audit a result | [Inspect recorded replies](https://rudycelekli.github.io/pagemoe/device.html), [replay an edit](https://rudycelekli.github.io/pagemoe/metered.html) or [repeat the comparison](integrations/llama/README.md#compare-on-your-own-computer). |

### Do small models help each other on scientific work?

[Explore the new two-model experiment](https://rudycelekli.github.io/pagemoe/team.html) · [Run the local ranker](research/science-team.md#try-it-locally) · [Protocol](research/science-team-plan.md)

The team, each model alone and fixed tools all scored **0/2** in eight new Terminal-Bench-Science trials. In a separate CPU replay, the new scoring path cut peak worker RAM from **1,012 to 170 MiB** and scoring time from **412 to 239 seconds** versus loading both models together. All eight score vectors matched. On a 24 GiB Mac, peak worker RSS was **209 MiB**. This covers ranking six choices with two small Qwen models. The solver and grader require additional memory.

[Explore the earlier pilots](https://rudycelekli.github.io/pagemoe/pilots.html) · [Public benchmark pilots and limitations](research/public-pilots.md) · [Official Harbor run](https://github.com/rudycelekli/pagemoe/actions/runs/49911579515)

On one Terminal-Bench-Science task a constrained agent tried six statistical methods and submitted a program. The official grader returned **0**. On 70 MMLU-Pro questions, voting tied the strongest single model at **12 correct**. Neither is a full benchmark score. These trials used complete small models, separately from the news classifier.

### Can several models teach one small file?

[**News in 398 KB →**](https://rudycelekli.github.io/pagemoe/votes.html) · [Build an offline classifier](research/votes.md#build-your-own)

We combined word representations from five models into a standalone file for sorting news. On 2,048 held-out AG News items it got **1,803 right**, versus **1,778** for the best classifier using one source. The browser needs no other checkpoint after compilation. This experiment is limited to four news topics. It cannot generate answers.

### Can a laptop borrow parts of several AI models?

[**Explore the results →**](https://rudycelekli.github.io/pagemoe/online.html) · [Methods, raw records and local commands](research/online.md)

We built a translator for parts of two large AI models, Amazon Ergo and Kimi K2. Eight selected components totaling **319 MB** became a **6.12 MB** file for sorting short news snippets. The file still needs the first part of Ergo to read text. Calling the extra components only on difficult cases saved time compared with always calling them. Leaving out Kimi scored better in the latest comparison.

Separately, we streamed a new four-token input through **32 of 64 Ergo blocks** on a hosted CPU. All 128 output rows exactly matched our reference. The paired run requested 47.78 GB and took 18.7 minutes. Faster generation on a modest laptop remains an open goal.

### How much of an expert can we leave on disk?

[**Explore 16 Ergo blocks →**](https://rudycelekli.github.io/pagemoe/union.html) · [Study, raw trials and reproduction](research/union.md)

On a fixed four-token compiler prefix, PageMoE kept the neurons needed by any token using each expert. A prepared file shrank from **20.14 GB to 8.98 GB**. Chrome replay fell from **93.33 to 29.58 seconds** and Node from **51.01 to 19.97 seconds**. Every block matched the original packed run bit for bit across 16 measured passes. Building and checking both files took **521 seconds** on a hosted CPU. The study covers prefill through 16 of 64 blocks. It stops before generation.

Run the synthetic comparison in the browser without model downloads. For a local MXFP4 checkpoint, the [native modes](research/union.md#reproduce) can read original rows in the same order as transformed pages or wait for repeated demand before transforming. On changing first-layer inputs, the simpler ordered kernel won. Predictive reads also failed to beat confirmed reads consistently.

### Can a laptop learn when to compress and queue?

[**Try the calibration lab →**](https://rudycelekli.github.io/pagemoe/adaptive.html) · [Study, failed hypotheses and raw trials](research/adaptive-ergo.md)

Chrome and Node ran **eight consecutive Amazon Ergo blocks** on a four-position compiler prefix. Both computed the routes and matched every intermediate output bit across methods. One Wasm allocation used 2.69 MiB. The dual-layout file occupied 15.32 GB on disk. JavaScript, preparation and process memory are extra.

In a separate five-block story test, verifying neighboring tiles together cut file calls from 22,279 to 7,070 at the same payload. Elapsed time fell **24.1% in Chrome and 10.8% in Node**. Timing profiles transferred between inputs, but the controller chose the same schedule as the best fixed policy. The speed gain came from grouped reads. These short prefill tests ran on hosted CPUs. Full generation and weak-laptop validation remain open.

From a checkout with Node 22+, try `node tools/chain.mjs --self-test four learn` with synthetic data. For real weights after installation, allow 12 GiB free and run `python -m research.chain_pack --adaptive --depth 5 --study math --fetch --run math.pmx`. Open the same file in the lab. The [instructions](research/adaptive-ergo.md#reproduce-from-the-repository-root) cover reusable profiles and eight blocks.

### Can a browser and a local CPU run three consecutive Ergo blocks?

[**Try the three-block test →**](https://rudycelekli.github.io/pagemoe/chain.html) · [Methods, controls and raw data](research/chain.md)

Run the dense first block and two routed blocks with the same 2.69 MiB Wasm allocation. Both Chrome and Node computed the routes and matched all output bits across layouts on four five-token prefixes. In the follow-up, SIMD unpacking and queued reads cut elapsed time **1.4–4.2%** against the fastest other method per case. One real prepared bank took **3.65 GB** on disk and a standalone Node comparison peaked at **166.5 MiB**. These are prefix computations. Text generation and weak-laptop validation remain open.

From a checkout, run `node tools/chain.mjs --self-test` with Node 22+ for a synthetic check without downloading weights. After installing PageMoE, use `python -m research.chain_pack --fetch --run repeat.pmx` for the real fixed prefix. Allow 6 GiB free and about 5 GB of downloads. Open that same file in the browser test.

### Can eight routed experts share a 3 MiB Wasm limit?

[**Run multiple experts in Chrome →**](https://rudycelekli.github.io/pagemoe/fleet.html) · [Code, raw results and limits](research/fleet.md)

One worker combines normalized outputs from eight real Amazon Ergo experts per prompt position. All experts share four weight slots and 2.69 MiB of Wasm linear memory. With prepared files, returning the first position separately and queuing the rest cut file reads by **39–45%** and total time by **20–24%** on two new prompts versus processing one position at a time. First delivery was slightly slower against that baseline. The learned prefetch extension had mixed results.

Try three or eight experts with synthetic inputs. The demo downloads 107 or 285 MB on request. The recorded real-prompt studies cover the selected expert branch of the first routed layer. Preparation, browser overhead and local storage are extra. Full-model text generation remains open.

### How little memory can an Ergo expert use?

[**Try the 3–24 MiB memory slider →**](https://rudycelekli.github.io/pagemoe/window.html) · [Results and limits](research/window.md)

Run one real Amazon Ergo expert from local browser storage. A 3 MiB WebAssembly memory limit was enough to stream the weights and reproduce every reference output. On 30 new deeper experts with synthetic inputs, first output from prepared files was 1.20× faster than the strongest raw control. Keeping the whole compact file in memory was nearly twice as fast for four calls. Initial conversion and browser overhead use extra memory. Full Ergo generation remains open.

### How fast is an Amazon Ergo expert on your device?

[**Measure in your browser →**](https://rudycelekli.github.io/pagemoe/compact.html) · [Study and raw measurements](research/compact.md)

Download 35.65 MB on request, compare two WebAssembly kernels and save a 20.82 MB execution file locally. PageMoE skips neurons disconnected from every output, applies a shared scale once per group and decodes adjacent outputs together.

On 32 fresh deeper experts with a synthetic input, warm time fell from 1,114.4 to 672.1 ms in total against our raw Wasm baseline. Each output matched the browser reference bit for bit within the run. Conversion made first use **slower**. The files were only 4.2% smaller across that panel. This is one operation inside Ergo. Full text generation and weak-laptop speed remain open.

### Compare cross-expert compression and precision

[**Test 67 million weights locally →**](https://rudycelekli.github.io/pagemoe/expert.html) · [Protocols and measured failures](research/expert.md)

A 36.8 MB download tests one complete pair of expert projections with synthetic inputs. Separately, on three public prompt positions in the first routed layer, the shared table bank used 2.3–2.4% fewer logical bytes than indexed Zstandard with the same zero skipping. All 24 expert outputs matched the raw browser computation. One expert overlapped training. Processing was about three times slower than resident raw weights. Full Ergo generation remains untested.

### Can we cut a model in half and still use it?

[**Try the compression lab →**](https://rudycelekli.github.io/pagemoe/codec.html) · [Method, results and failures](research/codec.md)

Run SmolLM2-135M in your browser, save the packed weights and compare replies. A 147 MB first download converts locally. At 71.5 MB our 4-bit Switch format matched 39 of 58 reference predictions and 3 of 8 free responses. A simpler Half control matched 42 of 58 predictions and 1 of 8 free responses. The smallest format failed badly. On 24 Amazon Ergo weight samples, Switch reduced reconstruction error at the same size as a two-scale control. Full Ergo inference remains unverified.

### How much of an Amazon Ergo layer can we avoid reading?

[**Compare real Ergo weight reads →**](https://rudycelekli.github.io/pagemoe/common.html) · [Method and reproduction](research/ergo-common.md)

On one shared expert, PageMoE used 63.21 MiB of cache payload to cover 84 MiB of weights and skipped an average 118.34 MiB of zero rows. Repeats requested 53.66 MiB instead of 256 MiB. Median time fell from 309.75 to 115.50 ms with matching output bits on the same host. An equal-budget raw cache with the same row selection won on total time including fill. Five public positions, one layer, hosted CPU. Full-size Ergo generation remains unverified.

### What happens after the first token?

[**Inspect Relay on two new prompts →**](https://rudycelekli.github.io/pagemoe/relay.html) · [Study and reproduction](research/relay.md) · [Evidence scorecard](research/readiness.md)

Relay schedules draft work using measured CPU costs. On Qwen3 14B and 32B, median time to first token fell 3.0% and completion time fell 15.9% against the fastest of four llama.cpp settings per clock. The longest early pause grew 66.1%. **Zero of four jobs passed all speed, identity and content checks.** The unmodified settings themselves produced different answers on every job. These are fresh processes on two-thread Linux VMs with pre-read files. Relay remains opt-in.

### What happens when both models are already loaded?

**9.1% less time to first token and 23.1% less time to finish** for PageMoE Stripe against unmodified llama.cpp with one draft token. These are medians across four [second requests](https://rudycelekli.github.io/pagemoe/start.html?view=warm&pair=second) on two Linux VMs. All four matched token for token. The 32B Python response took 193.87 seconds instead of 254.65. The 32B notice missed the word count with both engines.

[Inspect the 48 responses](research/start.md) or [compare the cost of a new process](https://rudycelekli.github.io/pagemoe/start.html?view=fresh&pair=fastest). The two public prompts are development tests. The sessions disable prompt caching. The CPU and memory limits do not establish laptop performance.

### Can the same answer start and finish sooner?

**9.3% less time to the first token and 15.6% less time overall** in a small [AVX2 comparison](https://rudycelekli.github.io/pagemoe/stripe.html?study=panel). PageMoE Stripe beat unmodified llama.cpp at draft depth one in **8/8** paired timings, with identical token IDs, stops and draft counts. Medians include file verification and startup after an initial cache read. Both coding jobs passed all checks. Both emails were too short.

This covers two public prompts, Qwen3 14B and 32B, two orders and four Linux VMs. The [native builds and other baselines](https://rudycelekli.github.io/pagemoe/stripe.html?arm=best) show where the lead breaks down. [Inspect all 96 replies or run your CPU](research/stripe.md). Physical laptops and new prompts still need testing.

### What does a two-thread CPU gain?

**18.1% less median wall time with identical answers and draft counts** versus llama.cpp at the same one-token draft depth. [Always](https://rudycelekli.github.io/pagemoe/ledger.html?policy=always) shares weight unpacking and defers draft replay. It beat the fastest of five stock settings on time in 16/16 runs, with matching IDs in 12/16. Only **two of eight** tasks met all quality, token and speed checks in both orders. [The selected 14B repeat](https://rudycelekli.github.io/pagemoe/ledger.html?size=14B&task=batches&policy=always&repeat=1) missed a required test case. The [adaptive controller](https://rudycelekli.github.io/pagemoe/ledger.html) had zero strict wins.

These are 14B and 32B Qwen3 results from Linux VMs capped at 10 and 14 GiB. [Inspect the measurements](research/ledger.md), [see how skipped guesses constrain the best possible schedule](research/ledger-method.md) or [run the offline laptop check](research/ledger.md#laptop-protocol).

### Can two positions share one weight read?

**A faster one-token draft on both models. One strict win in eight tests.** [PageMoE Pair](https://rudycelekli.github.io/pagemoe/pair.html) shares quantized weight unpacking across two positions on x86 CPUs. With matching token IDs and draft counts, median request time fell **14.1% on 14B** and **21.1% on 32B** versus unmodified llama.cpp at the same draft depth.

Against the fastest of five settings, only a 14B Python task passed all speed and quality checks. [That win did not repeat](https://rudycelekli.github.io/pagemoe/pair.html?size=14B&task=unique&rep=1). The trials used four-CPU Linux VMs under 10 and 14 GiB limits. [Inspect the 108 replies](research/pair.md), including short articles and incorrect Python tests, or [measure your own laptop](integrations/llama/README.md#compare-two-column-verification).

### When should a laptop guess ahead?

PageMoE can measure how much it costs your CPU to check several tokens at once. It learns from the target’s output, including positions where it chose to make no guess. [Try it without a second model](integrations/llama/README.md#learn-device-costs) or [learn a local preference from two run orders](integrations/llama/README.md#learn-a-preference-for-one-workload).

**One 32B Python rename took 28% less request time.** On a four-CPU Linux VM capped at 14 GiB, Qwen3 Q2_K finished in 78.67 and 77.72 seconds with PageMoE Wide. The fastest of six unmodified llama.cpp controls took 109.75 and 108.17. All 18 answers matched. Calibration alone took 182 seconds. The longest streaming pause was 8.86 seconds. [See the timing and answers](https://rudycelekli.github.io/pagemoe/device.html?size=32B-Q2&task=rename).

**On a letter, the same method lost by 46–48 seconds.** Four of twelve large-model comparisons passed the full test in the two original studies, all on Python edits. Open-ended writing and Python generation missed quality requirements. The 14B rename win repeated on a second CPU family. A separate 32B refactor win reversed. These machines are CPU and memory proxies. [Read the study, the repeat runs and the inconclusive feedback experiment](research/device.md).

<details>
<summary>Earlier CPU results, including losses and memory limits</summary>

**Same 145 tokens, different winner.** On one Qwen3 14B email, [PageMoE Screen](https://rudycelekli.github.io/pagemoe/pulse.html?size=follow&task=writing) finished before the faster of two fixed llama.cpp drafts in all four runs. It beat plain decoding on one Linux VM and lost on the other. First tokens arrived later. [Inspect all 70 replies, including Python failures and 32B results](research/pulse.md).

The GGUF CLI now checks memory and storage by default and avoids downloading an extra model unless requested. For free-form generation start with `--mode plain`. [Repeat the study on your laptop and open your own offline HTML report](integrations/llama/README.md#repeat-the-coding-and-writing-experiment).

**[Replay a 4B model under a 3 GiB limit](https://rudycelekli.github.io/pagemoe/metered.html)** · In an offline Linux container with one CPU quota and zero swap, Qwen3 4B completed a 161-token edit in **23.00 and 23.01 seconds**. Unmodified llama.cpp took 29.08 and 29.06 seconds at its fastest tested lookup width. The token IDs matched. PageMoE reused the prompt without another model. Plain decoding streamed more evenly. Python and open-ended prose showed no qualifying speed win. [Run the paired benchmark](integrations/llama/README.md#compare-on-your-own-computer) · [Methods, counterexamples and work bound](research/metered.md)

**[When a correction predicts the next edit](https://rudycelekli.github.io/pagemoe/sustained.html)** · In a Linux container limited to two CPUs and 6 GiB, Qwen3 4B revised a 333-token guide in **38.6–39.4 seconds** with PageMoE on llama.cpp. Plain greedy took 48.4–48.8 seconds. The faster of two tested speculative controls took 63.8–64.7 seconds. All produced identical IDs. First tokens still took about 13 seconds. We built a [guard with two work bounds](research/guard.md) after unrestricted transfer regressed on general Java edit replay. [Try it locally](integrations/llama/README.md) · [Read the results and limits](research/sustained.md)

**[32B full-reply replication](research/sustained.md#adaptive-neural-drafting)** · On two separate four-vCPU VMs, adaptive drafting took 203.6 and 380.1 seconds to produce the same 135-token memo. The common llama.cpp lookup-plus-draft control took 291.9 and 543.5 seconds. This is a 1.43× ratio on one editing task. Plain greedy was faster on separate 4B writing and Python tasks.

**Qwen3 32B ran on a CPU machine with less RAM than the checkpoint.** A 16.76 GB Linux VM read 18.43 GB of weights in blocks. It took 56.4 seconds to produce the first token of a one-word answer. In a separate six-token test, automatic sizing took 175 seconds versus 322 seconds at the earlier prompt width. That is one paired measurement and remains slow for chat. The 16 MiB weight buffer is only part of memory use. [Inspect the times, answers and machine specs](https://rudycelekli.github.io/pagemoe/#scale).

**[32B vs llama.cpp · explore the CPU runs](https://rudycelekli.github.io/pagemoe/duel.html)**

On one eight-token counting prompt, Qwen3 0.6B drafting and a 4 GiB packed cache reduced PageMoE generation time from 270.16 to 108.18 seconds. In a separate same-VM comparison, speculative llama.cpp won at 72.51 seconds versus PageMoE at 108.99. The formats differ. [Inspect the timestamps, the failed AMX allocation and the prefill experiment](research/duel.md).

A [follow-up test](research/depth-plan.md) predicted that six guesses would finish the remaining seven predictions in one scan. It worked on the two development prefixes and one new prompt. The new prefix took 136.19 seconds versus 179.57 at depth five. All runs stopped after eight tokens. [Read the result and the limitations](research/duel.md#from-diagnosis-to-a-prospective-prediction).

</details>

## What works

| Try | What runs | Evidence |
| --- | --- | --- |
| [Large Qwen3 checkpoints](https://rudycelekli.github.io/pagemoe/#scale) | 4-bit 8B, 14B and 32B on CPU, including projections split across files | [Linux generation and NumPy parity, plus an 8B Mac test](research/scale.md) |
| [Browser lab](https://rudycelekli.github.io/pagemoe/) | TinyStories SparseTransformer in a CPU worker, 131 MB first download | [112/112 generated IDs matched PyTorch](results/story.json) |
| [Adaptive inference](https://rudycelekli.github.io/pagemoe/#adaptive) | Switch reader settings during generation and optionally reuse a matching prompt prefix | [Six Qwen3 4B replies took 29.09 s with standard reads, 26.94 s with adaptive reads and 18.27 s with adaptive reads plus reuse](research/adaptive.md) |
| [Parallel reads](https://rudycelekli.github.io/pagemoe/#readers) | Compare six models under the same 8 MiB packed weight limit | [23/24 faster pairs on one Mac, 404/404 IDs matched. A busy repeat reversed the SmolLM2 result.](research/readers.md) |
| [Qwen3 4B](results/qwen3-4b-ask.json) | Chat locally with a 2.28 GB download | [9/9 greedy decisions matched Transformers on two prompts](results/qwen3-4b-reference.json) |
| [Verified prompt lookup](https://rudycelekli.github.io/pagemoe/#lookup) | Let one weight scan check several guesses for a single reply | [Qwen3 used 4 decode passes instead of 19 on one extraction task. Stories showed mixed results.](research/lookup.md) |
| [Low-memory inference](https://rudycelekli.github.io/pagemoe/#memory) | Five dense CPU models, one reusable buffer for packed weights | [56–84% lower peak process RSS, slower decode, 228/228 paired token IDs matched](research/memory.md) |
| [One document, three questions](https://rudycelekli.github.io/pagemoe/#models) | SmolLM2, Qwen2.5, Coder, Qwen3 and DeepSeek R1 Distill Qwen on CPU | [30/30 replies matched separate runs, 48/48 choices matched Transformers](research/batching.md) |
| Native Qwen3-0.6B | Direct 4-bit inference in C and NumPy, 347 MB fetch, no GPU or daemon | [22/22 choices matched Transformers](results/qwen-reference.json) |
| [Amazon Ergo](https://rudycelekli.github.io/pagemoe/#ergo) | First sparse layer, 5 prompts, 40 expert calls from the real 626 GB checkpoint | [All 40 normalized outputs checked](docs/benchmarks.md) |
| [Ergo direct mode](https://rudycelekli.github.io/pagemoe/#direct) | Run original 4-bit rows without converting the expert files | [899 → 129 ms for 40 routed calls on warm files, with zero mappings retained between calls](research/direct.md) |
| Range-backed decoding | Fetch checkpoint slices on demand under a payload cap | [Six matching tokens on tiny random Ergo](results/range.json) |

**Full-size Ergo generation is unverified.** The practical chat examples use dense models. The browser model is a story generator. The Ergo experiments investigate which weights can stay on disk.

## Quick start

Try the [browser demo](https://rudycelekli.github.io/pagemoe/) without installation. For native inference, use Python 3.12 and a C compiler. On macOS the extension uses Apple's system dispatch library. Linux uses the serial kernel by default. For parallel reads on Linux with GCC, use `PAGEMOE_OPENMP=1 python -m pip install -e '.[text]'` at the install step in a fresh checkout.

```sh
git clone https://github.com/rudycelekli/pagemoe.git
cd pagemoe
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[text]'
python -c "from pagemoe import _cpu"
pagemoe models
pagemoe chat smol --cache .cache
```

Enter `/quit` to exit the interactive prompt. Choose `smol` for a 147 MB download or `qwen3` for a 347 MB general assistant. Run `pagemoe chat coder --cache .cache` for code. All nine run in the native CLI. The web comparison shows recorded results. The live browser model is TinyStories.

### Check what fits before downloading

```sh
pagemoe fit
pagemoe fit qwen3-14b --cache .cache --json
pagemoe chat qwen3-8b --cache .cache --auto --stats
```

The first two commands are offline. The third downloads the selected checkpoint into a verified local cache if needed. The new `--auto` option chooses the weight buffer and prompt width using available RAM. It also adjusts the reader count using actual layer timings. Use `--directory .cache/qwen3-8b` in place of `--cache .cache` to forbid network access.

| Model key | Download including tokenizer | Weight files |
| --- | ---: | ---: |
| `qwen3-8b` | 4.62 GB | 1 |
| `qwen3-14b` | 8.32 GB | 2 |
| `qwen3-32b` | 18.44 GB | 4 |

For a second drive, add `--spill /path/to/existing/cache` alongside `--cache`. The planner places whole files across the two drives. If disk is scarce but RAM is plentiful, `pagemoe chat qwen3-8b --fetch --stats` downloads into RAM for one session. This mode needs the full checkpoint in memory and downloads it again next time. Our M4 Pro with 24 GiB RAM decoded a 16-token 8B writing sample at roughly 3 tokens/s. Larger models can be much slower, especially when a full checkpoint cannot stay in the filesystem cache.

[Explore the hardware planner](https://rudycelekli.github.io/pagemoe/#scale) · [Read the reproduction guide](research/scale.md)

### Try verified drafts on Qwen3

Use a small local Qwen3 to guess tokens. The selected target still verifies every emitted ID. Start without a residency cache if RAM is tight. Check the combined storage requirement before downloading either model.

```sh
pagemoe fit qwen3-8b --cache .cache
pagemoe ask qwen3 "Hello" --tokens 1 --cache .cache
pagemoe chat qwen3-8b --auto --cache .cache --draft .cache/qwen3 --stats
```

Add `--resident-mib 1024` to let the engine keep up to 1 GiB of packed target blocks as available memory changes. This ceiling excludes the draft, KV state, file cache, and other process allocations. Drafting can cost more than it saves. Use `--fixed-draft` to compare against the confidence and timing rule. [Methods and reproduction](research/duel.md)

### Adapt while generating

```sh
pagemoe chat qwen3-4b --cache .cache --adaptive --reuse-mib 32 --tokens 32 --stats
```

Try two questions with the same opening text. The first use downloads about 2.28 GB. For a 147 MB test, substitute `smol`. The controller measures real layers, compares standard and parallel reads, and checks again when layers slow down. It defaults to an 8 MiB packed-weight buffer. Specify `--window-mib 1` to try a smaller buffer. On builds without parallel readers, adaptive mode keeps standard reads.

`--reuse-mib 32` separately allows one chat session to keep up to 32 MiB of attention state in memory for an exact matching prefix. Use `/clear` to drop it or omit the flag to keep reuse off. Longer requests bypass reuse and can require more working memory. These budgets cover two parts of the process. They do not cap total RAM or the OS file cache.

In a two-round Qwen3 4B experiment the final question reused 34 of 49 positions. With adaptive reads, its mean first token fell from 4.04 to 1.32 seconds. Fixed eight readers plus reuse narrowly won overall on this model. [Explore all six settings](https://rudycelekli.github.io/pagemoe/#adaptive) · [Methods and limitations](research/adaptive.md)

### Find the faster setting on your machine

Start with a small model already in your cache. The tuner runs two public prompts twice per mode offline. It checks for identical outputs and prints a chat command. No settings change automatically.

```sh
pagemoe tune smol --cache .cache
pagemoe chat qwen3-4b --cache .cache --window-mib 8 --stats
```

The second command downloads about 2.28 GB on first use. Add `--readers 8` to try parallel reads on macOS or Linux with OpenMP. The 8 MiB cap covers packed matrix rows only. Model files live in `.cache/MODEL` and your prompts stay local. Use `--directory .cache/qwen3-4b` in place of `--cache .cache` to require existing files.

On an M4 Pro, Qwen3 0.6B went from 15.48 to 28.40 decode tokens/s. Qwen3 4B went from 3.05 to 3.73, but its median first token took 0.56 seconds longer. [Replay each response](https://rudycelekli.github.io/pagemoe/#readers) · [Read the protocol and counterexample](research/readers.md)

### Speed up repeated text in one reply

```sh
pagemoe ask qwen3 --cache .cache --window-mib 8 --lookup --verify --tokens 32 "Repeat exactly: An orange kite floated above the empty railway station."
```

`--lookup` proposes continuations from this request and uses the same model to verify up to seven token guesses at once. Try it on extraction, quotation and small edits. It can slow down original writing. It works with `chat`, `ask` or `qwen`, one lane and tile widths 2–8. Omit `--verify` to skip the separate baseline run. The model still checks each guess.

On an M4 Pro, six short Qwen3 tasks took 9.27 seconds with an 8 MiB weight buffer, 7.27 seconds with lookup added and 7.14 seconds with whole-file mapping. All modes produced the same tokens. Three of six answers met the exact requirements. [Inspect each answer, including the three failures](https://rudycelekli.github.io/pagemoe/#lookup) · [Method and prior work](research/lookup.md)

### Trade speed for lower peak memory

```sh
pagemoe chat deepseek --cache .cache --window-mib 8 --stats
```

This downloads the 1.5B Qwen-based DeepSeek R1 distillation once (about 1 GB). The engine reads packed matrix rows through an 8 MiB buffer. On an M4 Pro, median peak process memory fell from 1,127 to 175 MiB in two short trials per mode. Decode slowed from 6.9 to 4.5 tokens/s. The OS may still cache the file. The buffer limit excludes the tokenizer, attention state and other allocations. Keep local files unchanged while running.

Omit `--window-mib` for whole-file mapping. Use `--stats` in chat to see first-token time and decode speed after each reply, plus peak process RSS on macOS and Linux. [Compare the original five models](https://rudycelekli.github.io/pagemoe/#memory) · [Reproduce both experiments](research/memory.md)

For several prompts, use `--lanes` to let multiple answers share the same weight read. Each lane needs a separate attention cache. The default is one. The maximum is eight or your selected prompt tile width, whichever is smaller.

```sh
pagemoe ask qwen3 --cache .cache --window-mib 8 --lanes 3 --tokens 16 --verify "What is 2+2?" "What is 3+3?" "What is 4+4?"
```

### Ask several questions about one document

```sh
printf 'Use only the note. Answer with one word.\nNote: Mira takes the blue train to Paris on Monday. She carries a red bag.' > note.txt
pagemoe ask qwen3 --cache .cache --document note.txt --verify --tokens 8 "Where is Mira going?" "What color is her bag?" "Which day does she travel?"
```

In our earlier prefix study on an M4 Pro, Qwen3 answered Paris, red and Monday. One KV buffer let it skip 68 of 147 prompt steps. Across five adapters, shared prefixes gave **1.27× to 2.79× batch speedups** in two runs per mode on one busy Mac. DeepSeek began reasoning and ran out of tokens. [See every answer and timing](research/batching.md).

`--verify` repeats the work independently with the original kernel and compares token IDs. Omit it for everyday use. The first run saves verified weights under `.cache/MODEL`. To run offline, use `--directory .cache/qwen3` instead of `--cache .cache`. Set a longer output limit for reasoning. The CLI uses at most 1,024 tokens per request including the chat template. Models can make mistakes.

### Original Qwen3 command

Each prompt starts fresh and the weights stay loaded. Enter `/quit` to exit. The first command below saves verified files for reuse. The second works offline with those files.

```sh
pagemoe qwen --cache .cache/qwen 'What is the capital of France?'
pagemoe qwen --directory .cache/qwen --interactive
```

The model uses greedy, non-thinking decoding with a 1,024-token combined limit. It can make factual errors. Qwen uses a separate affine kernel because SiLU does not guarantee useful exact zeros. [Model and license](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit)

## How fast is the first token?

[Replay the same response side by side](https://rudycelekli.github.io/pagemoe/#speed). PageMoE now processes up to eight prompt positions per pass over the packed weights. On one M4 Pro, median first-token speedups ranged from **2.66× to 4.66×** across five CPU models. Qwen3 went from 1,888 to 526 ms. All 240 generated token IDs matched the original kernel.

Two prompts, two rounds, twelve tokens each. Model load is excluded. Two Coder runs had slower decoding after the first token. [Methods and every result](research/prefill.md)

```sh
python -m pagemoe.prefill smol --resume .cache/pilot > speed.json
```

This reads the model saved in the quick start and resumes completed comparisons offline. Use `--tile 0` with `chat` or `ask` to run the original kernel.

### Earlier Qwen3 serial vs parallel study

One Apple M4 Pro, 24 GiB. Same Qwen weights, three prompts, three rounds, 24 tokens per response. Medians exclude initial fetch and load. Every serial/parallel pair produced identical IDs.

| Qwen3-0.6B | First token | Decode | 24-token response |
| --- | ---: | ---: | ---: |
| Single-thread kernel | 3.07 s | 5.2 tok/s | 7.57 s |
| Parallel row dispatch | 0.93 s | 19.8 tok/s | 2.06 s |

Peak process RSS was 526 MiB. Fetch and load took 24.86 s once. Compare with [your own hardware](docs/benchmarks.md) using the command below. [Every timestamp](docs/response.json) is available. This compares two PageMoE kernels on one Mac. We have no ranking against optimized third-party runtimes or measurements on low-end hardware yet.

```sh
python -m pagemoe.bench --fetch > speed.json
```

## Can the CPU skip work without rewriting the checkpoint?

With local MXFP4 files, try `pagemoe run /models/Ergo --ids 2 42 123 --tokens 1 --direct`. This maps the two expert matrices on demand, computes the exact active channels and releases each mapping after use. Keep the files unchanged during execution. The [reproduction kit](research/direct.md) only needs selected slices for the experiment.

On one M4 Pro, a replay of five final prompt positions through their eight selected experts per position ran **6.99× faster** than PageMoE’s original buffered C path. All 40 normalized outputs matched. Retaining 34 or 272 MiB of mappings made this replay slower. [Explore every call and cache setting](https://rudycelekli.github.io/pagemoe/#direct). This measures part of one layer on warm files. Whole-model throughput remains unknown.

## How much of a selected expert can stay on disk?

Ergo selects eight experts per sparse layer. Inside those experts, squared ReLU leaves exact zeros. PageMoE transposes packed MXFP4 codes into 4 KiB channel records, keeps the original exponent groups, and reads only the active channel and scale rows. The down projection needs no threshold, predictor or requantization.

```text
5 final prompt positions · layer 1        Warm logical reads
Original down matrices     ████████████████████████    680.00 MiB
Selected channels + scales ██                           41.23 MiB
```

That is **93.9% fewer requested down-projection bytes**, or **47.0% fewer across both routed projections**. The median warm down calculation fell from 9.84 to 1.40 ms per expert versus our dense C implementation. Reads rose from 80 to 5,679. Cold admissions write 17 MiB per expert. Actual SSD traffic and full-model latency depend on storage, cache reuse and all the work outside this operation.

[Research and negative results](research/README.md) · [Original comparison of four inference engines](docs/research.md) · [Methods and data](docs/benchmarks.md)

## Experiment without a server

```sh
pagemoe plan --context 4096
python -m research.replay --kib 16
python -m unittest discover -s tests -v
```

These three commands work offline. For tiny architecture smoke tests use the following commands. The first downloads about 50 MB. The second reads selected ranges from the public tiny checkpoint into RAM.

```sh
pagemoe tiny
pagemoe stream tiny --fetch --limit-mib 64 --ids 2 42 123 --tokens 6
```

Expect `[192220, 159733, 157013, 39768, 4986, 160121]`. This random checkpoint produces meaningless text. **Use public test inputs only with range streaming.** Requested offsets can reveal token IDs and routing. The cap counts requested response payloads including retries, excluding transport overhead.

### Real Ergo weights

Read the [Amazon terms](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md) first. The five-prompt experiment reads about 3 GB of ranges plus retries. Use a fresh journal path.

```sh
VECLIB_MAXIMUM_THREADS=4 python -m pagemoe.suite --fetch --journal trials.jsonl > run.json
```

For a trusted local checkpoint use `pagemoe run /models/Ergo --ids 2 42 123 --tokens 1 --native`. This experimental path reads Amazon-format shards, tiles dense weights, and supports raw continuation. Add `--page-mib 512` to try temporary disk paging. Each entry is 17 MiB, so this example holds 30 entries and may see few hits. Writes stop after two cache fills. The remote full-size path can require about 60 GB of transfer per uncached token. [Read the limitations](docs/benchmarks.md) before considering it.

For an existing local Ollama installation, `pagemoe ollama qwen3:4b-instruct-2507-q4_K_M 'What is 19 times 23?'` uses the local daemon. Native Qwen MoE, GLM, full DeepSeek MoE and Kimi remain research targets. The supported R1 distillation is a dense Qwen model.

## Build on it

[Contribute](CONTRIBUTING.md) · [Offline trace replay](research/replay.py) · [C kernels](pagemoe/cpu.c) · [Scale calibration experiments](research/README.md)

A [Gradia Labs](https://gradiahq.com) research project. [MIT](LICENSE) covers our code. Model files are downloaded separately under their respective terms. No model weights are included. Independent of Amazon and the model providers.
