# Gradia Labs · PageMoE research

[Gradia Labs](https://gradiahq.com) · [Live experiments](https://rudycelekli.github.io/pagemoe/) · [Runtime](../pagemoe)

We study sparse language models when RAM, flash bandwidth or network capacity is scarce. The goal is useful responses on modest devices, with independently checked answers.

## Public agent and reasoning pilots

[Terminal-Bench-Science and MMLU-Pro results](public-pilots.md) · [Harbor protocol](science-plan.md) · [Reasoning protocol](pro-plan.md)

## Can several sources teach one offline task?

[398 KB news classifier](votes.md) · [Comparison design](vote-plan.md) · [Open the reader](https://rudycelekli.github.io/pagemoe/votes.html)

## Can Ergo borrow Kimi experts?

[The cross-model translator and the 32-block parity study](online.md) · [Interactive results](https://rudycelekli.github.io/pagemoe/online.html) · [Translation protocols](bridge-plan.md) · [Exact prefill protocol](online-plan.md)

## Can we remove both sides of a neuron?

[Sixteen consecutive blocks and live native demand](union.md) · [Interactive router](https://rudycelekli.github.io/pagemoe/union.html) · [Fixed prefix](union-plan.md) · [Fresh inputs](live-union-plan.md) · [Admission](demand-plan.md)

## When do grouped reads and calibration help?

[Five- and eight-block experiments](adaptive-ergo.md) · [Try the controller](https://rudycelekli.github.io/pagemoe/adaptive.html) · [Pilot](adaptive-plan.md) · [Profile transfer](transfer-plan.md)

## Can one workspace run three consecutive Ergo blocks?

[Browser and local comparison](chain.md) · [Run the experiment](https://rudycelekli.github.io/pagemoe/chain.html) · [Pilot](chain-plan.md) · [SIMD follow-up](chain-followup.md)

## How can routed experts share one memory limit?

[Shared bank and queue results](fleet.md) · [Run several experts in Chrome](https://rudycelekli.github.io/pagemoe/fleet.html) · [Initial comparison](fleet-plan.md) · [Queue follow-up](queue-plan.md)

## How little memory can an expert use?

[Verified storage windows](window.md) · [Try 3 to 24 MiB](https://rudycelekli.github.io/pagemoe/window.html) · [Frozen comparison](window-plan.md)

## Can we skip work without changing an expert output?

[Paired MXFP4 decoding](compact.md) · [Compare kernels on your device](https://rudycelekli.github.io/pagemoe/compact.html) · [Original protocol](compact-plan.md) · [Fresh panel](paired-plan.md)

## How much can routed experts share?

[Cross-expert compression and precision](expert.md) · [Run an Ergo expert](https://rudycelekli.github.io/pagemoe/expert.html) · [Initial protocol](expert-plan.md) · [Exact reads](select-plan.md) · [Table bank](bank-plan.md)

## Can smaller weights preserve the answer?

[Scale switches](codec.md) · [Frozen tile test](codec-plan.md) · [Run the browser experiment](https://rudycelekli.github.io/pagemoe/codec.html)

## What else does Ergo read besides routed experts?

[Common weights](ergo-common.md) · [Interactive comparison](https://rudycelekli.github.io/pagemoe/common.html) · [Initial plan](ergo-residency-plan.md) · [Transfer test](ergo-attention-plan.md) · [Follow-up](ergo-followup-plan.md)

We measured bounded row reads and lossless BF16 cache entries on the first shared expert, then tested bit restoration on samples across five attention layers and the output head. Including cache fill changed which strategy won.

## Can we move draft work past the first token?

[Relay study](relay.md) · [First 16 tokens](https://rudycelekli.github.io/pagemoe/relay.html) · [Method](relay-method.md) · [Progress rubric and evidence](readiness.md)

Relay measures the cost of decoding on the current machine and schedules draft prefill between committed tokens. Inspect where pauses occur, when outputs diverge and how often all the unmodified controls even agree. The new CPU panel failed its strict test. We keep the mechanism experiment and a follow-up on changed answers separate.

## How long does it take to start and finish an answer?

[Study and reproduction](start.md) · [Fresh launches](https://rudycelekli.github.io/pagemoe/start.html) · [Two loaded engines](https://rudycelekli.github.io/pagemoe/start.html?view=warm&pair=second) · [First plan](start-plan.md) · [Session plan](session-plan.md)

Follow the first token through to the final answer. Separate file verification, server setup, prompt processing and generation across 48 replies on six Linux VMs. These prompts and builds are separate from the earlier AVX2 comparison.

## Can exact CPU prompt processing reduce first-token latency?

[Stripe study](stripe.md) · [Native controls](https://rudycelekli.github.io/pagemoe/stripe.html) · [Restricted AVX2 follow-up](https://rudycelekli.github.io/pagemoe/stripe.html?study=panel) · [First plan](stripe-plan.md) · [Follow-up plan](panel-plan.md)

Compare the wait for a token ID, visible text and completion. Inspect the original traces and the experimental kernels, including the 16-bit accumulation bound for existing Q2_K and Q4_K weights.

## What can a decoder learn from skipped guesses?

[Two-CPU study](ledger.md) · [Decision replay](https://rudycelekli.github.io/pagemoe/ledger.html) · [Cost model and path bounds](ledger-method.md) · [Original plan](ledger-plan.md) · [Secondary plan](ledger-bound-plan.md)

Observing 167 skipped guesses reduced the summed width of the optimal hit count intervals by 51.2% under a fixed-transcript assumption. It did not establish a speed benefit from learning. Compare the simpler Always policy against both one-token drafting and the fastest stock control, including the wait for text and every stop from token 128.

## Can two positions share a weight read?

[Two-column verification](pair.md) · [108 replies and stopping times](https://rudycelekli.github.io/pagemoe/pair.html) · [Pilot design](pair-plan.md) · [Prefix replay](pair-transfer-plan.md)

The matched one-token schedule improved on every trial. Only one task met the full comparison against the fastest of five controls. The selected repeat missed. Check identical IDs, draft counts, quality and first-token delays separately.

## Can the CPU learn which guesses to check?

[Device dashboard](https://rudycelekli.github.io/pagemoe/device.html) · [Study](device.md) · [Plan](device-plan.md) · [Laptop instructions](../integrations/llama/README.md#learn-device-costs)

Profile five or seven verification costs and learn from all committed prefixes. Explore 250 replies and the [inconclusive feedback test](device.md#does-learning-from-skipped-positions-help) across 1,789 Java corrections. Compare exact ID checks with request times, measure the cost of mistakes, and inspect an offline scheduler with perfect foresight.

## When does drafting pay on a CPU?

[Compare 14B and 32B](https://rudycelekli.github.io/pagemoe/pulse.html) · [Study](pulse.md) · [Frozen plan](pulse-plan.md) · [C++ controller](../integrations/llama/pulse.h)

The draft model can fall behind when a CPU skips a guess. Pulse measures the cost of restoring those inputs alongside verification and agreement. Inspect the exact decisions on coding and writing tasks, including where plain decoding wins.

## How much work can a wrong guess cost?

[Study and proof](metered.md) · [Replay individual replies](https://rudycelekli.github.io/pagemoe/metered.html) · [Run on your laptop](../integrations/llama/README.md#compare-on-your-own-computer)

We limit work relative to plain decoding after every verification step. Compare token arrivals on CPU, inspect the quality failures, then vary the cost of each call across 6,004 simulated corrections. The proof covers a work score on a fixed output. Timing still needs to be measured.

## Can a decoder learn from the last correction?

[Full CPU replies](sustained.md) · [Inspect each run](https://rudycelekli.github.io/pagemoe/sustained.html) · [The guard and its assumptions](guard.md)

The comparison spans complete edits, open-ended work, both CPU backends and an external Java replay. Repeated substitutions helped in the edit pilot and failed to generalize. Replaying lookup on committed tokens gives us a way to bound calls and extra positions on a fixed transcript.

## When is an extra guess worth a scan?

[Qwen3 32B, residency and llama.cpp](duel.md) · [Compare individual token arrivals](https://rudycelekli.github.io/pagemoe/duel.html)

On one counting task, drafting did most of the work. A 4 GiB cache cut a further 9.72 seconds from an eight-token generation. Speculative llama.cpp won the separate same-runner comparison. We also derive exact break-even bounds under a simplified cost model and test a prediction made using only the small draft.

## Can a checkpoint exceed the machine’s RAM?

[Qwen3 8B, 14B and 32B](scale.md) · [Inspect the hardware, outputs and measured timings](https://rudycelekli.github.io/pagemoe/#scale)

On a Linux CPU runner with 16.76 GB of memory, Qwen3 32B returned Paris from an 18.43 GB checkpoint. Processing the prompt in one pass instead of three reduced time to the first token from 75.58 to 56.37 seconds in one paired trial. Longer generation remains slow.

## Can the decoder change reader settings during an answer?

[Adaptive inference and prompt reuse](adaptive.md) · [Compare all 72 replies](https://rudycelekli.github.io/pagemoe/#adaptive)

On Qwen3 4B, adaptive reads cut total time by 7.4% against standard reads across six replies. Adding exact prefix reuse saved more, and fixed eight readers with reuse finished fastest overall. DeepSeek ran out of output tokens before answering either factual question.

## Can a CPU read and compute at the same time?

[Parallel reads and local tuning](readers.md) · [Replay six models](https://rudycelekli.github.io/pagemoe/#readers)

With an 8 MiB buffer and prompt lookup disabled, eight readers finished sooner in 23 of 24 paired trials. A busy repeat reversed the outcome for SmolLM2. Use `pagemoe tune` on a cached model to test both settings on your own machine.

## Can a single response use fewer weight scans?

[Verified prompt lookup](lookup.md) · [Step through every proposal](https://rudycelekli.github.io/pagemoe/#lookup)

The CPU can verify a repeated phrase in one pass. We compared five models on extraction and storytelling, then checked the actual answers on six additional Qwen3 tasks. Token agreement and answer quality are reported separately.

## Can we lower peak memory without changing the tokens?

[Weight streaming and shared decoding](memory.md) · [Interactive measurements](https://rudycelekli.github.io/pagemoe/#memory)

An 8 MiB buffer lowered peak process RSS across five dense models. The cost was slower generation and repeated reads. We tested how much of that traffic four answers can share while keeping their attention histories independent.

## Can we skip zeros without a converted checkpoint?

[Direct MXFP4 study](direct.md) · [Explore the 40 calls](https://rudycelekli.github.io/pagemoe/#direct)

We measured a CPU kernel on Amazon Ergo’s packed rows, isolated the effect of skipping zeros and replayed the same routes under four mapping budgets. Keeping a small cache slowed this trace down. Direct mode therefore starts with no retained mappings.

## How much sooner can the CPU produce the first token?

[Packed prompt processing, paired trials and replay](prefill.md) · [Interactive results](https://rudycelekli.github.io/pagemoe/#speed)

## 01 · Can storage follow activation rather than expert boundaries?

**Supported for logical traffic on one layer.** Compute squared ReLU and form the union of nonzero channels for tokens using an expert. Transpose MXFP4 codes into 4 KiB records. Each 8 KiB exponent row covers 32 channels. Gather the exact union of required scale rows. No weights change precision. On five prompts the reader requested 41.23 MiB instead of 680 MiB for 40 down projections, with 5,679 reads instead of 80. [Method and caveats](../docs/benchmarks.md) · [Channel traces](../docs/suite.json)

## 02 · Can a statistical model compress the remaining scales?

**Hypothesis.** E8M0 exponents may be predictable enough to retain scales for more experts in a small RAM budget. We need independent access because decoding an entire checkpoint for one token is impractical.

**Implementation.** Fit a categorical distribution with one reserved count per symbol and largest-remainder rounding. Encode each row of 8,192 exponents independently with byte-oriented range asymmetric numeral systems (rANS) at 14-bit precision. Fall back to raw rows on expansion. Charge the 512-byte table and 32-bit offsets per tensor. Compare against independent zlib level 6 streams with offsets. The [statistical model](../pagemoe/scale_codec.py) and [C coder](../pagemoe/ans.h) are experimental. Use trusted buffers and verify digests separately.

**Study A.** Fit on eight compiler-prompt experts from layer 1. Freeze the model. Evaluate on 27 other experts in layer 1 and five fixed expert IDs at each of layers 16, 32, 48 and 63. Collect only scale tensors from pinned Amazon files. [Full record](../results/scales.json)

| Split | Raw MiB | zlib MiB | Frozen rANS MiB |
| --- | ---: | ---: | ---: |
| Fit | 8 | 1.700 | 1.361 |
| Other layer-1 experts | 27 | 5.732 | 4.856 |
| Other layers | 20 | 3.052 | 4.227 |

**Reject the single-table assumption.** The first-layer distribution transferred poorly. For the 40 earlier routes the aggregate scale request size would drop from 22.70 MiB to 4.00 MiB with this encoding. This is trace replay. Channel codes add 18.53 MiB either way. Physical storage traffic remains unmeasured.

**Study B.** Change the estimator after observing Study A. Freeze a new panel of 20 experts, IDs 7, 53, 109, 179 and 233 at layers 8, 24, 40 and 56. Fit the first eight scale rows of each tensor and test on the other 120. Exclude calibration rows from all scored payloads. [Full record](../results/transfer.json)

| Code | Scored MiB | Median decode per 120 rows |
| --- | ---: | ---: |
| Uncompressed | 18.750 | Untimed |
| zlib | 2.510 | 0.93 ms |
| Frozen rANS | 3.517 | 5.83 ms |
| Locally fitted rANS | 1.749 | 5.77 ms |

Local calibration beat zlib on bytes for 20/20 tensors. Decoding cost about 6.2× more time on this Mac. The implementation reconstructs the lookup per row. Times are medians of expert medians, three trials after a warm-up. Every byte was checked. Deeper samples test **scale compression only**. We measured no hidden states, routes or generated answers at those depths.

**Decision.** Keep this codec out of the default runtime. Next test amortizing the lookup across rows, calibrate cost per device and measure a cache with a fixed RAM budget.

## Reproduce and extend

Install with the CPU extension. Check [Amazon's terms](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md). The two explicit downloads below request about 85 MiB plus retries in total. Choose a new directory for scales and keep it private.

```sh
python -m research.replay --kib 16
python -m research.collect --fetch .cache/scales
python -m research.evaluate .cache/scales > study-a.json
python -m research.transfer --fetch > study-b.json
```

Replay works offline. Study B reads the published frozen table from results/scales.json. Compare hashes, bytes, round trips and time distributions separately. For new baselines account for all tables, metadata and stored exceptions.

## Where the contribution sits

[LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language) studies flash-aware loading. [PowerInfer](https://arxiv.org/abs/2312.12456) exploits activation locality. [Practical activation sparsity for quantized LLMs](https://arxiv.org/abs/2511.04477) already investigates layout choices for quantized sparse computation. [ZipNN](https://arxiv.org/abs/2411.05239) studies lossless weight compression. Entropy coding and zero skipping are established techniques.

Our contribution is the executable design for Amazon's packed experts, joint channel and exponent access traces, and a falsifiable comparison of calibration across expert depth. We have not established first invention or a frontier-model speed record.

**Open experiment.** Can a policy fitted on earlier traces choose among compressed scale caching, raw reads and contiguous gathers? Compare against LRU, zlib and a device-calibrated threshold. Freeze unrelated prompts and machines before selection. Report cold starts, read amplification, median and p95 response latency, peak RSS and token parity. Keep prompts and routing logs private unless contributors explicitly choose to share them.

## How much work can independent questions share?

[Five dense decoders, batched Ergo and a compact exponent table](batching.md) · [Explore the recorded answers](https://rudycelekli.github.io/pagemoe/#models)
