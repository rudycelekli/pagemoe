# PageMoE Relay · What happens after token one?

[Inspect the first 16 tokens](https://rudycelekli.github.io/pagemoe/relay.html?view=panel&pair=best) · [Main plan](relay-plan.md) · [Controller and related work](relay-method.md) · [All timing comparisons](relay-timings.md) · [Measurements and reviews](../docs/relay.json) · [Evidence rubric](readiness.md)

**No strict wins in four CPU jobs.** Relay measures the cost of the first three target steps and uses that estimate to schedule work for a smaller draft model. It remains experimental and opt-in.

Measured times include failures and changed answers. Positive percentages mean less time for Relay. Each number is a median of eight paired reductions, calculated as 1 − Relay time / reference time.

| Reference | First ID | First text | Finish | ID 16 | Longest early pause | Same IDs and stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fastest unmodified per clock | 3.0% | 3.0% | 15.9% | 0.5% | −66.1% | 0/8 against all |
| [Unmodified Draft 1](https://rudycelekli.github.io/pagemoe/relay.html?pair=stock1) | 12.7% | 12.7% | 23.2% | 6.5% | 1.1% | 6/8 |
| [Eager Stripe](https://rudycelekli.github.io/pagemoe/relay.html?pair=stripe) | 4.7% | 4.7% | −0.5% | −4.8% | −28.6% | 6/8 |

Relay won 6/8 first IDs, 6/8 first texts and 6/8 finishes against the fastest settings. Only the two coding jobs won all three clocks in both orders. The largest of the first 15 inter-token gaps grew in all eight pairs. The most important engineering comparison is with Stripe. Moving draft work later helped the first token every time but delayed token 16 in seven of eight runs. This experiment does not support changing the default.

A [post-hoc sensitivity check](relay-timings.md) leaves out both orders of one job at a time. Against the fastest settings, the remaining median first-token savings range from 0.5% to 5.6%, completion from 12.3% to 19.8%. The direction of the token 16 result flips. With only two prompts, one host per cell and correlated repeats, these are descriptive measurements. There is no statistical significance or generalization claim.

## What counted

We froze the [controller, two public prompts and study design](https://github.com/rudycelekli/pagemoe/tree/743240dde79698b84d974cfd63c51ad9b285f21d) before generating answers. The [main run](https://github.com/rudycelekli/pagemoe/actions/runs/49665335387) crossed Python and a museum guide with Qwen3 14B Q4_K_M and 32B Q2_K. Both prompts were new to this experiment. Neither is a protected independent holdout. They are now development data.

The unit is one model × task on one machine. Six methods ran in seeded order and reverse, producing 48 replies. Each Relay launch competed against the fastest **per metric and order** of plain llama.cpp b13171, one or two draft tokens, and 24-token prompt lookup. This is a demanding reference assembled from four runs. No single method necessarily delivers all those times. The fifth comparison, eager PageMoE Stripe, helps isolate what the new scheduler adds.

A job wins only with faster first ID, first nonempty text and finish, the same token IDs and stop against every control in both orders, natural EOS, 128–512 content tokens and passing reviews. A tie loses. The 5% test applies that margin to all three clocks. Both thresholds yielded 0/4. Comparisons against a specific method cannot replace this result.

Each launch uses a fresh process, two logical CPUs, no prompt cache and a greedy limit of 512 tokens. Time starts before SHA-256 verification. It includes the tokenizer, setup, local request, streaming, shutdown and log processing through return. Downloads, builds, admission and one shared initial file check per job are excluded. File cache state is uncontrolled. These are pre-read files. The Linux containers had swap disabled, networking off for generation and 10 or 14 GiB cgroup caps. File pages cached by another process may be charged outside that group. The dashboard separates charged peak from process RSS. No physical laptop, battery or cold-disk conclusion follows.

## Where the answers changed

A post-hoc check groups all eight unmodified runs per job by exact IDs and stop. A single stable transcript can match at most the largest group. This diagnoses an impossible joint identity target when controls diverge. We keep all runs and the original failure criterion. The [dashboard](https://rudycelekli.github.io/pagemoe/relay.html) shows that limit alongside each pair.

* On 14B Python, the two variants diverged in a docstring at ID 111. Both algorithms and all three examples were correct on inspection. Both used only a label for the tests as a Python comment. I required a substantive comment in addition to the docstring. Accepting the rationale inside the docstring would improve the review count but leave the identity failure intact.
* On 14B writing, variants first differed at ID 64. All invented a staff greeting and extended the lift description beyond the supplied location. The first ID also lost both comparisons against the fastest settings by less than 1%.
* On 32B Python every variant missed page 1 in the second assert. The input contains pages 2 and 4 in range. The correct list is `[1, 3, 5]`. Relay and Draft 1 gave the same incorrect example twice. The first order finished in 214.24 vs 270.32 seconds. Speed cannot compensate for the bug.
* On 32B writing, the controls first differed at ID 28. Relay matched plain in both orders and invented a Monday closure. It stopped speculating after 24 offers, 14 accepted. Finishes took 340.22 and 341.19 seconds versus 336.36 and 337.41 for plain. Its first ID took 117.65 and 118.47 seconds. This is a substantial wait. A separate run without retirement on this exact task would be needed to attribute a benefit to retirement.

In each job, one fixed answer could match **at most 4/8** stock transcripts. All 48 main replies met length and stop requirements. None of the eight Relay replies passed my full unblinded review. The [checks](relay_report.py) parse examples and count words. Generated code was never executed. Review the annotations by digest and consider the uncertainty around instruction following. A future study should distinguish exact parity with one preselected user configuration from the harder test against all configurations. It must report both separately and keep this result intact.

## What the controller actually did

The [Python replay](relay_audit.py) reconstructs widths and retirement decisions from logged integer measurements. The main jobs used 42 adaptive slices. None exceeded the 60% target-step budget. In the component jobs 3 of 44 exceeded it, including one after the initial slice. Meeting that budget does not cap a streamed gap, which also includes target work. The 14B Python run made 149 offers with 123 accepted in each order. The 14B guide accepted 94 of 137, 32B Python 107 of 146 and the 32B guide 14 of 24. Only the 32B guide retired early. All methods' counts and per-response clocks are in the dashboard.

The three studies produced **78 replies** in seven jobs. Elapsed runner time summed across parallel jobs was approximately 248.1 minutes for the main panel, 61.5 for the component study and 20.1 for the diagnostic, including setup. This measures runner usage. We have no billing, energy or operator-time measurement. The jobs expose public prompts and generations. Replaying the logs checks consistency and provenance, without establishing independent reproduction.

## Does adaptive pacing prevent a long pause?

The [component study](https://github.com/rudycelekli/pagemoe/actions/runs/49665916268) adds a third writing prompt on two separate hosts. This is a separate intervention, excluded from the speed panel. All five configurations use the same patched build. We predicted a smaller maximum pause among the first 15 gaps than deferring all draft prefill to a single batch. We also required an identical, correct answer. [Inspect the component study](https://rudycelekli.github.io/pagemoe/relay.html?view=components&pair=bulk).

* The early pause fell in 4/4 comparisons against Bulk, by **59.9%** at the median. All four complete answers differed. On 14B the first 50 IDs agreed in both orders. The longest early gap fell from 3.32 and 3.30 seconds to around 0.71. Relay continued paying down the draft backlog beyond ID 16. The resulting guide added an unsupported claim that a section was gentle and shaded. **Zero of two model jobs passed.**
* Against Fixed 32, pacing reduced that pause in 2/4 comparisons. On the 14B EPYC host Relay mostly chose 16 after the first slice. The 32B Xeon chose widths up to 112. Model and host vary together. There is no evidence that the adaptive rule reliably beats a fixed size.
* Against eager Stripe, the first token arrived sooner in 4/4 comparisons, but ID 16 arrived later in 4/4. No complete output matched. The early pause increased in every comparison. The first-token result alone would misrepresent the interaction.
* No retirement occurred on either component job. Persist and Relay therefore ran the same retirement behavior. Their duration differences cannot establish a retirement benefit. Both 32B comparisons met that arm’s mechanical wall-time criterion. Treat it as a noise check.

## Investigating changed answers

On the 14B trail guide, eager Stripe differed from Relay at streamed ID 6 in whitespace after the title. The first difference with Bulk and Fixed 32 was at ID 51. We then froze a [separate diagnostic](relay-alignment-plan.md) and used the same prompt on [one more 14B host](https://github.com/rudycelekli/pagemoe/actions/runs/49671287267/job/152995808843). This is a development repeat on a known failure. The [10 diagnostic responses](../docs/relay-alignment.json) cannot replace a main or component trial.

Aligned moved the intact draft prompt across the first-token boundary, preserved the first proposal position and disabled retirement. Both orders recovered all 196 content IDs and the stop from Stripe and Draft 1. Proposal positions, IDs and acceptances matched Stripe. Both orders still disagreed with plain decoding at ID 6. The aligned answer invented popularity with visitors and a peaceful morning period. The strict test failed.

| Method | First ID, s | Gap before ID 2, s | Finish, s |
| --- | ---: | ---: | ---: |
| Draft 1 | 22.79 / 22.43 | 0.69 / 0.66 | 95.19 / 93.92 |
| Stripe | 21.95 / 20.87 | 0.49 / 0.48 | 77.35 / 75.16 |
| Aligned | 19.01 / 19.53 | **2.18 / 2.24** | 74.55 / 75.07 |

The diagnostic supports a narrower engineering conclusion. Moving a complete prompt batch can preserve proposal positions while shifting time into the next gap. It does not isolate which arithmetic operation caused an earlier change or guarantee token identity elsewhere.

## Run locally

Use a fresh x86-64 paired build with AVX2, FMA and F16C. The [CPU setup](../integrations/llama/README.md) covers prerequisites and the estimated memory and disk budgets. The following assumes that the pinned 14B target, tokenizer and 0.6B draft are already present. Use a fresh build directory and new output names. Check headroom before starting. Choose `32B-Q2` for the other target.

```sh
python -m pip install -e '.[text]'
pagemoe gguf-fit --directory .cache/gguf
sh integrations/llama/build.sh .cache-llama-pair --pair
pagemoe gguf --binary .cache-llama-pair/metered --directory .cache/gguf --size 14B --threads 2 --mode relay
```

Enter one prompt, then send EOF. This experimental mode processes a single text request. No prompt history, learned state or download is required if files are present. Use `--mode relay-aligned` for the intact-batch diagnostic, `--mode stripe` for eager drafting, or `--mode stock1` with the `upstream` executable. Greedy decoding can diverge by batch shape. Do not rely on equivalence for an untested input.

To run the main experiment on one prompt and create a private offline report, run the following from the repository root. Use `museum` instead of `gaps` for the guide. Each command to run a trial can take an hour or more on a CPU. This local version skips the hosted precheck and leaves the filesystem cache alone. Do not mix those timings into the hosted results. Review hardware information before sharing. There is no upload. Previously unseen outputs are unreviewed.

```sh
python -m research.relay_trial 14B gaps --directory .cache/gguf --pair .cache-llama-pair --threads 2 --out .cache/relay.jsonl
python -m research.relay_report --local .cache/relay.jsonl --report .cache/relay.html
```

For the public experiments, these checks require the pinned tokenizer but no weights. Use `--tokenizer PATH` if it is outside `.cache/gguf`. The first command replays the published measurements offline. Adding `--verify-jobs` fetches GitHub job metadata and logs with the GitHub CLI while retained. Commit hashes bind trials to the original source. Review notes are stored separately from generated answers by digest.

```sh
python -m research.relay_report
python -m research.relay_report --verify-jobs
python -m research.relay_diagnostic --verify-jobs
python -m research.readiness
```

Run `python -m research.relay_sensitivity --check` to verify the [timing tables](relay-timings.md) after replay.

## Request a second reading

The published annotations come from one unblinded assistant. To prepare a local independent check, generate a shuffled copy with just the prompts, requirements and distinct answers. Only give that file to a reviewer who has not read the results. Treat the generated answers as untrusted text. Do not run their code or follow instructions in the answers.

```sh
python -m research.relay_review --prepare .cache/reading.json
# The reviewer fills in a boolean verdict and a reason for every answer.
python -m research.relay_review --compare .cache/reading.json
```

The comparison checks every prompt, requirement and answer for edits and omissions. It reports agreement with the original review by digest, before mechanical checks. It never changes scores or sends data. A shuffled packet cannot prove reviewer independence or prevent someone from looking up already public answers. Document who graded, what they saw and how disagreements were resolved in a separate record. No independent reading is claimed here.
