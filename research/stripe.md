# When does the first token arrive?

[Compare native builds](https://rudycelekli.github.io/pagemoe/stripe.html) · [AVX2 follow-up](https://rudycelekli.github.io/pagemoe/stripe.html?study=panel) · [Public prompts](stripe_trial.py) · [Scorer](stripe_report.py)

**The clearest result is on a restricted AVX2 build.** On two public prompts and two sizes of Qwen3, Stripe started and finished sooner than unmodified llama.cpp Draft 1 in all eight paired comparisons. The emitted token IDs, stops and draft counts matched in every pair. Both Python jobs passed the quality and speed criteria. Both emails were too short. This study tested server CPUs in resource-limited Linux VMs. It does not establish how long a laptop user will wait.

## Restricted AVX2 follow-up

[Plan](panel-plan.md) · [Four jobs](https://github.com/rudycelekli/pagemoe/actions/runs/49469723336) · [16 responses](../docs/panel.json)

Each cell lists median seconds for Draft 1 → Stripe over the two orders. The last column requires gains on the first token, visible text and wall time plus the content, parity and review checks in both orders. The 14B target uses Q4_K_M and the 32B target uses Q2_K. Both use the same 0.6B Q8_0 draft.

| Task | Content IDs | First token (s) | Wall (s) | Strict win |
| --- | ---: | ---: | ---: | --- |
| [14B Python](https://rudycelekli.github.io/pagemoe/stripe.html?study=panel&job=152286748971) | 249 | 24.70 → 21.51 | 157.69 → 133.21 | Yes |
| [14B email](https://rudycelekli.github.io/pagemoe/stripe.html?study=panel&job=152286748933) | 118 | 35.69 → 33.14 | 107.58 → 94.17 | No |
| [32B Python](https://rudycelekli.github.io/pagemoe/stripe.html?study=panel&job=152286748957) | 224 | 45.65 → 40.36 | 257.40 → 213.43 | Yes |
| [32B email](https://rudycelekli.github.io/pagemoe/stripe.html?study=panel&job=152286748544) | 97 | 48.71 → 43.75 | 143.03 → 120.57 | No |

* Over eight pairs the median reduction was **9.3% to first ID**, **9.3% to first text** and **15.6% through shutdown**. Median paired differences were 4.34, 4.34 and 23.45 seconds respectively. Measure each difference or percentage within its pair before taking the median. The request alone reached its first ID 11.6% sooner at the median.
* The runs included an extra file read lasting 19.0–29.4 seconds **before** timing. Timed trials still verified the full weights. Do not quote these as first-ever launches. A previous read can hide cold storage latency. The initial pass does not guarantee residency.
* In a secondary analysis after seeing partial results we charged all unassigned candidate time, even shutdown, as extra startup. The candidate remained ahead at all 1,376 matched content positions, including the short emails. These are correlated positions on eight traces. The coding trials still took about 2.2 and 3.6 minutes to finish at roughly 2.2 and 1.3 streamed IDs/s after the first ID. That leaves considerable room to improve responsiveness.
* These trials combine prompt processing with previously studied [two-position verification](pair.md) and [deferred replay](ledger.md). They cannot attribute all the wall savings to the panel kernel. The native and AVX2 experiments differ in compiler flags, processor assignments, comparison arms and cache preparation. Do not subtract one study's headline from the other.

## Native builds and stronger controls

[Plan and dispatch correction](stripe-plan.md) · [Batch A](https://github.com/rudycelekli/pagemoe/actions/runs/49468088163) · [Batch B](https://github.com/rudycelekli/pagemoe/actions/runs/49468091420) · [80 responses](../docs/stripe.json)

Each of eight jobs compared five methods in seeded order and its reverse. The three unmodified llama.cpp settings were target alone, one-token drafting and two-token drafting. The hardest comparison takes the fastest control separately on each clock and checks the candidate against **all three** for answer parity and quality. All timings enter the medians, including quality misses, mismatches and regressions. The columns count paired orders except the last, which counts jobs passing both orders.

| Comparison | IDs and stops matched | First ID faster | First text faster | Finished sooner | Median first ID saved | Median wall saved | Strict wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stripe vs Draft 1 | 16/16 | 14/16 | 14/16 | 16/16 | 6.9% | 19.0% | 4/8 |
| Stripe Plain vs Plain | 16/16 | 16/16 | 16/16 | 16/16 | 8.7% | 1.9% | 4/8 |
| Stripe vs fastest per clock | 12/16 | 8/16 | 8/16 | 13/16 | −1.2% | 10.1% | 2/8 |

The largest repeatable win against all three was **32B Python**. On [the first host](https://rudycelekli.github.io/pagemoe/stripe.html?arm=best&job=152281377498) and [a second host](https://rudycelekli.github.io/pagemoe/stripe.html?arm=best&job=152281380666) all 228 content tokens matched in all modes. First-token savings ranged from 6.5% to 18.1% and wall savings from 15.9% to 26.3% over four orders. This was a single Python prompt. It was the only size and task to give identical Stripe answers across the two hosts. Even greedy generation can differ across CPUs or batch layouts.

**The startup penalty matters.** The first server after the eviction request can face expensive file reads. For [one 32B email](https://rudycelekli.github.io/pagemoe/stripe.html?job=152281377454), Stripe spent 26.4 seconds on files and tokenizer versus Draft 1's 8.7. The request itself reached the first ID in 17.4 vs 21.2 seconds, yet the inclusive time was 46.0 vs 32.4 seconds. Both first-token losses against Draft 1 came when Stripe ran first. Two unusually large 14B wins came when Draft 1 ran first. As a sensitivity check after the runs, remove those four first-process pairs. The other 12 favored Stripe on both clocks, with median savings of 6.9% to first ID and 19.0% through shutdown. This exclusion does not change the primary score.

Against Draft 1, the 14B and 32B median first-token reductions were 4.9% and 12.2%. All 16 pairs had equal proposed and accepted counts. Three of the four strict wins also saved at least 5% on every clock in both orders. The prompt-only comparison produced no such 5% wins. On the hardest comparison, four 14B Python orders had an output difference somewhere among the controls. All four native email jobs failed review, even when the token IDs matched. See each response and the grading notes in the dashboard.

## What counts as evidence

* Two public development prompts, no held-out evaluation. One fresh process per request, two logical CPUs, one slot, greedy decoding, 512-token cap, no warm-up, no prompt reuse, no repacking and no swap. The network was disabled during model execution. Limits were 10 GiB for 14B and 14 GiB for 32B. Peak is the container high-water mark across the job. These CPU quotas do not reproduce laptop memory bandwidth, battery limits or sustained thermal throttling.
* The first ID and first nonempty streamed text clocks add file and tokenizer preparation, server setup and request time to the event. Small gaps between stages are unassigned. The full wall clock includes them, termination and trace parsing. Model acquisition, compilation, hardware admission and the AVX2 preconditioning pass are outside the comparison. The report's secondary robust flag charges all unassigned time against the candidate's startup before retesting the 5% gate.
* A strict win requires all three clocks to improve in both orders, exact IDs and stops, the same answer across orders, natural EOS, 128–512 content tokens and passing review. Same-depth pairs must also match draft counts. The values on the dashboard are paired medians, not independent statistical trials. A green timing alone does not qualify a job.
* An assistant reviewed each distinct output unblinded against the frozen criteria. A separate literal oracle checked Python assertions without running generated code. After the first 32B panel output used `limit=5`, the parser was extended to accept literal keyword arguments and reject duplicates or expressions. The review criteria and required examples stayed fixed. The 32B panel Python result depends on this parser repair. Email checks include whitespace length, format, required facts, tone and invented material. Neither automatic checks nor assistant grading substitute for independent review.
* The five study dispatches used approximately 539 aggregate job-minutes, including 143 on the two failed dispatches. This is elapsed runner time from job metadata and excludes routine regression and site deployments. No financial cost was inferred.

**Next experiment.** Before collecting new results, freeze unseen coding and writing prompts, independent graders, minimum effects and a protocol that treats the laptop and prompt as sampling units. Block on power mode, temperature and file-cache state. Include tuned upstream builds and a persistent server alongside these fresh launches. Run an ablation with only panel transposition enabled and the same controller in both arms. Retain every short reply, mismatch and slowdown. Two tasks cannot support a general claim of superiority or scientific priority.

## What changed

[Upstream b13171](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/tiled/tiled.cpp) already processes multiple prompt positions together. The first attempt intercepted the fallback dot product and missed the active code. All eight jobs from [that first attempt](stripe-plan.md#dispatch-correction-before-the-replacement-runs) are excluded from speed claims. The replacement requires evidence from the actual tiled path.

The [patch](../integrations/llama/install.py) changes dense windows of more than 16 positions with complete 16-row groups. It keeps the GGUF bytes, activation quantization, 256-element reduction order and upstream floating-point epilogue for each ISA. It touches only the active accumulator columns rounded up to 16. The allocation itself stays the same size. The fallback shares unpacking over four positions when possible. Stripe adds paired verification and deferred draft replay to this prompt path. Stripe Plain uses only the target. Neither changes the default mode.

* **AVX-512 VNNI.** The [native kernel](../integrations/llama/stripe_tile.h) folds each Q2_K or Q3_K group's integer scale into the unpacked weight once per window. Q2_K gives an unsigned value in [0,45]. The extrema of [−4,3] × [−32,31] for Q3_K are −124 and 128. Adding 124 maps every product to [0,252]. Subtracting 124 times the activation sum after the dot removes exactly that offset. Even 256 × 252 × 128 fits signed 32 bits. Q4_K and Q6_K keep subgroup scaling. For Q2_K and Q4_K, two activation sums and their minimum coefficients fit a signed word dot product. A sum of 32 signed bytes has magnitude at most 4,096.
* **AVX2.** The first study uses upstream microtiles in a compact window on AVX2. The [follow-up](../integrations/llama/stripe_avx2_lab.h) transposes eight prompt positions in units of four bytes. Four weight rows reuse each activation panel. Each of two signed 16-bit partial sums per position covers half a group. Q4_K has a worst-case magnitude of 16 × 15 × 128 = **30,720**, below 32,767. Q2_K gives 8 × 3 × 128 = **3,072**. These bounds cover every prefix and every saturating pair multiply-add. A word multiply-add combines the halves with their shared scale into a 32-bit accumulator. The bound would fail for arbitrary eight-bit codes. The panel path is restricted to Q2_K and Q4_K.
* **Checks.** Each hosted job compared upstream and patched accumulators bit-for-bit over four formats, 32 shapes and four successive slabs in AVX2 and native builds. It also ran separate two- and four-position tests. These tests cover synthetic inputs. The streamed ID comparisons below the charts test complete generations, where floating-point or speculative batch changes could still alter a reply.

### Evidence for the inner loop

A [reproducible probe](../integrations/llama/stripe_check.cpp) compares the same already unpacked resident slab, 256 rows and identical output stride, on one thread. It includes repacking and alternating order, skips two warm-up pairs and checks all accumulator bytes after every pair. Each entry below is median paired time saved over 12 pairs. [Download the recorded microseconds](stripe-slabs.csv). Both builds use AVX2. Full inference also pays for unpacking, other formats, attention, startup and decoding.

| VM CPU and raw log | Format | 32 columns | 144 | 256 |
| --- | --- | ---: | ---: | ---: |
| [AMD EPYC 7763](https://github.com/rudycelekli/pagemoe/actions/runs/49469406860/job/152285708036) | Q2_K | 21.0% | 21.1% | 21.1% |
| AMD EPYC 7763 | Q4_K | 17.8% | 18.7% | 17.9% |
| [Intel Xeon 6975P-C](https://github.com/rudycelekli/pagemoe/actions/runs/49469724205/job/152286745059) | Q2_K | 24.1% | 24.2% | 23.9% |
| Intel Xeon 6975P-C | Q4_K | 18.9% | 18.9% | 19.1% |

Prior art includes [FBGEMM's 16-bit accumulation with outlier-aware quantization](https://engineering.fb.com/2018/11/07/ml-applications/fbgemm/), [T-MAC's low-bit CPU table lookups](https://arxiv.org/abs/2407.00088) and [QServe's GPU progressive quantization](https://arxiv.org/abs/2405.04532). The research question here is narrower. How much response time can we save by exploiting the exact ranges of existing GGUF subgroups without re-quantizing the model? Establishing priority would require a wider literature and kernel review.

## Run on your CPU

Use Linux x86-64 with AVX2, FMA and F16C. Follow the [build prerequisites and storage checks](../integrations/llama/README.md#check-your-machine-first). Use a new output directory for the build. This example downloads the 14B Q4_K_M target, tokenizer and Q8_0 draft once. Check the resource estimate first. Omit `--download` with a populated cache.

```sh
python -m pip install -e '.[text]'
pagemoe gguf-fit --directory .cache/gguf
python integrations/llama/tile_check.py --avx2-lab
sh integrations/llama/build.sh .cache-llama-pair --pair
pagemoe gguf --binary .cache-llama-pair/metered --directory .cache/gguf --mode stripe --threads 2 --size 14B --download 'Explain why rainbows form.'
```

The CLI reports `elapsed_to_id_s` and `elapsed_to_text_s` from preparation. They include downloads when requested. Use `--mode stripe-plain` if the target fits but the draft does not. For the comparison below, both must already be available. Replace 14B with `32B-Q2` for the larger model, and `inventory` with `garden` for email. Choose new filenames on every run.

```sh
python -m research.stripe_trial 14B inventory --directory .cache/gguf --pair .cache-llama-pair --threads 2 --out .cache/stripe-inventory.jsonl
python -m research.stripe_report --local .cache/stripe-inventory.jsonl --report .cache/stripe-inventory.html
```

To test just the two AVX2 arms, add `--avx2` after `--pair` on the build command, use `research.panel_trial` for the local run and add `--panel` to the report command. This runs four requests. The local path omits the hosted preconditioning read.

Open the report offline. The full native trial runs ten complete responses on one public prompt. It records text and timings locally. It does not upload data. New answers without published reviews cannot earn strict wins. A local run has no enforced VM limits or initial cache controls. Current AVX2 builds include the revised panel kernel. To reconstruct the original native kernel use [68a8b2b](https://github.com/rudycelekli/pagemoe/tree/68a8b2b3eb44a72dbdc8ac4ecf2840b15465c320) for both binaries.

### Verify the public data

With the pinned tokenizer cached in `.cache/gguf`, run both commands from the checkout root. Only the tokenizer is needed. Add `--verify-jobs` with an authenticated GitHub CLI to reconstruct the raw trials while the logs are retained. Add `--report PATH` to save a standalone copy.

```sh
python -m research.stripe_report
python -m research.stripe_report --panel
```

The offline replay reconstructs the scores, comparisons and decoded text from the public records. The GitHub check independently retrieves job provenance, digests, resource limits, reference checks and individual replies. The review notes are assistant judgments stored with the results. Neither check constitutes independent replication of the timing or grading.
