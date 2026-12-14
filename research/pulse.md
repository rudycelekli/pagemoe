# When does a CPU benefit from drafting?

[Inspect the answers](https://rudycelekli.github.io/pagemoe/pulse.html) · [Frozen plan](pulse-plan.md) · [Raw records](../docs/pulse.json) · [Implementation](../integrations/llama/pulse.h) · [Reproduce](../integrations/llama/README.md)

Pulse is a per-request controller in a pinned CPU build of llama.cpp. A smaller model proposes tokens and the larger one checks them. Some CPUs spend more time proposing and checking guesses than they save. A Pulse step can therefore issue zero guesses, even with a draft model loaded.

**Pulse did not beat all the upstream controls on any of the four model and task pairs.** On the 14B email it matched every token and beat both fixed drafts twice, while plain decoding finished first. Start with plain for open-ended requests.

A second policy, [Screen](https://rudycelekli.github.io/pagemoe/pulse.html?size=follow&task=writing), reduced reply time by **3.4% and 2.9%** against plain on the 14B email, with all 145 content IDs unchanged. A separate VM repeat on the same prompt did not pass the full check. We publish all 70 runs, including failed answers. The two prompts are development examples on server CPUs.

## The experiment

We used [Qwen3 14B Q4_K_M](https://huggingface.co/Qwen/Qwen3-14B-GGUF/tree/530227a7d994db8eca5ab5ced2fb692b614357fd) and [Qwen3 32B Q2_K](https://huggingface.co/unsloth/Qwen3-32B-GGUF/tree/931c84066f88693a02ab8de820cfcd066d913241) for two new generation tasks. One asks for a Python interval-merging function with examples. The other asks for a customer email about an outage. The 32B quantization reduces storage and can affect quality. Do not compare model sizes on these different hosts and quantizations. The [previous 32B editing result](sustained.md) used Q4_K_M.

The [public workflow](https://github.com/rudycelekli/pagemoe/actions/runs/49341986470) used a separate Linux VM per model and task. Each Docker run had a quota of four CPUs, no network during inference, zero swap, and a memory ceiling of 10 GiB for 14B or 14 GiB for 32B. These are server CPUs. The limits do not simulate a specific laptop, laptop memory bandwidth, power or cooling. Staging and compilation happened outside the ceiling. We requested eviction of the staged files with POSIX_FADV_DONTNEED, then verified all files inside the container before timing. This is a hint to the kernel. RSS, cgroup usage and bytes on disk are different quantities.

We built unmodified [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa) first and applied the adapter for the second binary. Plain, draft 2 and draft 5 ran on the clean binary. The previous adaptive controller and Pulse ran on the patched one. All neural methods used the same Qwen3 0.6B Q8_0 checkpoint. Each request used a new process, a single slot, greedy decoding, 1,536 context positions, up to 512 generated IDs, no warmup, no repacking and no prompt cache. The operating system file cache was uncontrolled. We reversed mode order on the second trial. Two repetitions do not measure population variability.

The [14B follow-up](https://github.com/rudycelekli/pagemoe/actions/runs/49346362660) reused both prompts after we saw the first email result. Screen computes a single draft candidate on every step, even if it will withhold that guess from the target. It observes separate smoothed times for issuing and withholding, with weight 1/8. If both are known, the minimum confidence is the ratio of these times minus one plus 0.08, clipped to [0.55, 0.96]. The initial threshold is 0.73. The signal is a probability normalized over the draft shortlist. It is not a calibrated acceptance probability. These fresh VMs ran Screen, Pulse, plain and fixed widths one and two. The follow-up is exploratory.

The [success rule](pulse-plan.md) requires the candidate, plain and fastest upstream speculative method to agree on every token, reach EOS with 128–512 content tokens and pass the task checks in both orders. The candidate must also return the same text across orders and beat every upstream control on total time twice.

### Total request seconds, forward / reverse

| Model and task | Plain | Draft 2 | Draft 5 | Prior adaptive | Pulse |
| --- |  ---: | ---: | ---: | ---: | ---: |
| [14B Python](https://github.com/rudycelekli/pagemoe/actions/runs/49341986470/job/151839539342) | 105.46 / 106.88 | 101.02 / 101.12 | 114.80 / 115.86 | 112.84 / 111.97 | 96.95 / 106.64 |
| [14B email](https://github.com/rudycelekli/pagemoe/actions/runs/49341986470/job/151839539546) | 41.94 / 41.74 | 44.28 / 44.72 | 56.05 / 56.18 | 55.92 / 54.85 | 42.99 / 42.32 |
| [32B-Q2 Python](https://github.com/rudycelekli/pagemoe/actions/runs/49341986470/job/151839538947) | 121.74 / 123.07 | 135.08 / 128.47 | 149.86 / 145.74 | 130.25 / 132.99 | 132.00 / 124.66 |
| [32B-Q2 email](https://github.com/rudycelekli/pagemoe/actions/runs/49341986470/job/151839539619) | 105.95 / 105.72 | 133.41 / 133.02 | 186.72 / 187.11 | 219.47 / 216.84 | 110.15 / 110.10 |

**Exploratory follow-up and a fresh VM repeat of the email**

| Model and task | Plain | Draft 1 | Draft 2 | Pulse | Screen |
| --- |  ---: | ---: | ---: | ---: | ---: |
| [14B Python](https://github.com/rudycelekli/pagemoe/actions/runs/49346362660/job/151855191590) | 103.72 / 104.22 | 103.32 / 103.08 | 102.31 / 102.05 | 102.18 / 106.44 | 98.69 / 98.54 |
| [14B email](https://github.com/rudycelekli/pagemoe/actions/runs/49346362660/job/151855192142) | 70.34 / 70.71 | 72.20 / 72.27 | 72.55 / 72.91 | 72.11 / 70.96 | 67.95 / 68.66 |
| [14B email repeat](https://github.com/rudycelekli/pagemoe/actions/runs/49351777428/job/151874730913) | 40.50 / 39.98 | 46.19 / 45.13 | 47.31 / 45.01 | 43.49 / 42.98 | 43.07 / 40.90 |

Times start with the request, include prefill and end after termination. Setup and checkpoint verification are excluded. The dashboard also adds server setup on demand. First-token and gap timings use ID arrivals at the client, including the end marker for gap statistics. Differences are descriptive whenever answer checks, length or token parity fail.

### What the answers revealed

- **14B Python** produced a counterexample to relying on example outputs alone. The examples list (1, 3) and (4, 6) as disjoint, yet the code merges when the next start is at most the previous end plus one. That condition would join the two. Both examples also omit unsorted inputs and shared endpoints. Pulse finished first in one order and changed output in the other. Neither qualifies.
- **32B Python** returned the same 231 content IDs with Pulse, plain and draft two in both orders. The algorithm looks sound by inspection. Both literal examples have the correct expected outputs, but only the second contains unsorted overlap and only that same example contains touching endpoints. We interpreted “one … and one” as separate examples. Even if both cases in one example were accepted, plain still finished sooner twice.
- **14B writing** passed the email checks. Pulse took 2.9% and 5.4% less time than the fastest tested speculative control, and 2.5% and 1.4% more time than plain. Pulse's first ID arrived in 4.56 and 4.51 seconds. Its longest gaps were 0.56 and 0.55 seconds. The identical replies include a placeholder company sign-off.
- **32B writing** returned the same 140 content IDs with Pulse, plain and both speculative controls. Pulse cut roughly 23 seconds from the faster speculative baseline in each order. Plain still saved another four seconds. All four methods wrote just 97 words and assumed the email was being sent the day after the outage. The older adaptive method wrote 115 words but made the same unsupported assumption. These are timings for failed answers.

### Does the Screen result repeat?

On Python, Screen took 98.69 and 98.54 seconds. Its outputs differed from plain and still contained the interval error. On the email, Screen took 5.9% and 5.0% less time than the fastest speculative baseline, draft one. There was a cost to starting the reply. Its first tokens took 9.19 and 9.06 seconds versus 7.99 and 8.37 for plain. Its 95th percentile gaps were 0.76 seconds versus 0.47 for plain in both orders. Peak server RSS was about 9.54 GiB versus 8.73 GiB.

After observing that result we [repeated the same comparison](https://github.com/rudycelekli/pagemoe/actions/runs/49351777428) on a new VM (AMD EPYC 9V45 96-Core Processor). Screen took **43.07 / 40.90 seconds** versus **40.50 / 39.98 seconds** for plain. This repeat did not pass the gate. Screen took 6.3% and 2.3% longer than plain. It still reduced time by 6.7% and 9.1% versus the fastest fixed draft in each order, with identical tokens. Across the two VMs, Screen beat the faster of draft one and draft two on four of four email runs and plain on two of four. The same email cannot establish generalization. Compare within each job. Differences in CPU, scheduling and thermal state make cross-job speed comparisons unreliable.

The report distinguishes accepted draft counts from IDs shown to a user. In one 14B Python run the final block included one extra prediction after the accepted end marker. The [pinned server](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/tools/server/server-context.cpp#L4987-L5043) records block acceptance before processing tokens individually. The audit permits an unreported suffix only within that final accepted block and only with an observed terminal EOS. It never counts that suffix toward the answer length.

## A controller that pays for catching up

A draft model maintains keys and values for previous tokens. With the existing [deferred replay patch](../integrations/llama/install.py), its cache can lag behind the target. A step that skips the draft avoids immediate work but adds pending inputs. Those inputs must be replayed if drafting resumes. This makes the price of restarting depend on the controller’s own history.

1. Start with three target-only steps and two width-two probes. Measure elapsed time between consecutive decisions. This includes server work and the previous verification.
2. Update the cost of a target-only step **S** from observed plain steps. Estimate replay cost per input **R** by dividing draft time by draft width plus pending inputs. Estimate marginal cost **M** per proposed token from the remainder after subtracting S and estimated replay time from the observed interval. Clip M to [0, 2S]. After initialization, use exponential updates with weights 0.25 for S and M, and 0.2 for R.
3. Track agreement at each position only through the first rejection. A later draft token has no observed label if an earlier guess failed. Decay observed hit and trial counts by 0.9 before updating each observed position. Use a prior of 2.1 hits in three trials. For width k, estimate progress **G(k)** as one plus the sum of the first k cumulative products of conditional hit probabilities.
4. With d pending inputs, predict **C(k) = S + kM + dR** for k from one to four. Minimize C(k) / G(k). Require at least a 2% predicted saving (strict inequality) and C(k) ≤ 2.8S. Otherwise take a plain step. Refresh S after 16 consecutive speculative steps. After 20 plain steps, a single probe may override the comparison when dR < 0.8S and M < S.

Only the target commits predictions. Different verification batch shapes can change floating-point decisions even at temperature zero. The exact ID check is essential.

### How much replay can be justified?

For a fixed decision state, an ordinary speculative choice needs both

```
dR < 0.98 S G(k) − S − kM
dR ≤ 2.8 S − S − kM
```

Take the smaller right side for each width and then the largest across widths. This gives the **break-even replay budget**, subject to the strict boundary above. If it is negative, even a fully synchronized draft cannot meet both requirements under the estimated prices. If it is positive but less than dR, catch-up alone vetoes every width. The dashboard identifies these decisions separately from forced probes and refreshes. It holds the observed state fixed. It does not simulate the tokens, future cache state or time of an alternate run.

### Why a controller can get stuck

While the draft is idle, every plain step increases d. The estimates R and M and the conditional acceptance counts do not change. Suppose future plain-step estimates are bounded above by B and R is positive. Once **dR > 1.8B**, even the cheapest nonzero choice exceeds 2.8S because M ≥ 0 and S ≤ B. The retry rule also fails. Inductively the next decision has larger debt and the same R. After calibration, under this bound, the controller cannot spontaneously resume. It could resume if the timing regime changed enough to break the bound.

This mattered on the 14B email. In both orders the controller skipped 141 of 143 calls. Holding each measured state fixed, the replay charge alone vetoed drafting on 107 and 99 decisions. Halving that charge would have changed **zero** of these decisions. At 5% of the estimated charge, eight and five would have switched. The slider reruns the inequalities at each recorded step separately. New decisions would have changed later states, so these counts cannot be read as saved time.

On the 14B Python task the controller skipped 9 of 112 steps in one order and 252 of 261 in the other. Agreement and timing feedback can amplify small changes. An experiment with synthetic clocks and perfect agreement in [the tests](../tests/pulse.cpp) isolates price sensitivity. A high marginal cost produces 46 plain decisions in 48 steps. The cheaper clock produces more than 30 width-four decisions. These are mechanism checks.

On 32B Python, Pulse skipped 175 of 202 and 210 of 220 calls. On 32B writing it skipped 126 of 134 twice. In the first writing run, the replay charge alone vetoed **zero** decisions. The estimated price of drafting and verifying guesses was already too high. Lowering replay cost alone cannot explain or fix every loss.

The cost model is a heuristic. The thresholds are design choices. Replay and verification need not scale linearly, estimates can lag, and a long pause in drafting can leave the model too far behind to resume. A target-only step with a draft loaded still pays memory and prefill costs. There is no speed guarantee. The [previous edit policy’s bound](metered.md) concerns a different work score.

## Research position

Adaptive lookahead is established in [Dynamic Speculation Lookahead](https://arxiv.org/abs/2405.04304) and [SpecDec++](https://arxiv.org/abs/2405.19715). [SpecSearch](https://arxiv.org/abs/2611.22296) explores hardware-aware configuration across GPUs, workloads and precisions. [When to Speculate, When to Learn](https://arxiv.org/abs/2612.00081) studies online speculation and training decisions under load.

The narrower question for PageMoE is whether the cost of rejoining a deferred CPU draft cache should directly determine when to stop or restart drafting. These tests do not establish priority or isolate the effect of the replay term. A stronger study would randomize replay scheduling, compare immediate synchronization and debt-blind policies, measure energy and memory traffic, and protect an unseen suite of real programming and writing tasks on physical laptops. Exact parity must be checked independently of performance.

## Reproduction and limits

For laptop runs, use the [offline comparison and HTML report](../integrations/llama/README.md#repeat-the-coding-and-writing-experiment). An [installed CLI check](https://github.com/rudycelekli/pagemoe/actions/runs/49345208844) used the same cached 4B and 0.6B models with a two-CPU quota. Auto used plain at 3.75 GiB and Pulse at 6 GiB. Both reached the 128-token cap in roughly 26 seconds. These were admission checks with incomplete answers.

Use the [workflow](../.github/workflows/pulse.yml) and [runner](pulse.py) to regenerate completions. The [audit](pulse_audit.py) reconstructs the policy from scalar times and committed offsets. The [report](pulse_report.py) checks request IDs, decoded text, order, telemetry, and recorded conclusions. Replay cannot authenticate hardware or elapsed time. The manually reviewed answers are keyed by SHA-256 of their exact UTF-8 text. No model code is executed. Static inspection and parsing examples provide weaker assurance than isolated functional tests.

```sh
python -m pip install -e '.[text]'
python -m unittest discover -s tests -q
python -m research.pulse_report .cache/gguf/tokenizer.json docs/pulse.json
```

The last check requires a local copy of the pinned Qwen3 tokenizer. No model weights are needed for replay.
