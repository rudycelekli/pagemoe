# Can a small translator borrow useful computations from another model?

[Interactive results](https://rudycelekli.github.io/pagemoe/online.html) · [Translation plan](bridge-plan.md) · [Exact prefill plan](online-plan.md) · [Evidence checker](online_report.py)

These are separate experiments. One deliberately changes the features to build a small classifier. The other preserves outputs while changing how Ergo weights are prepared.

## Borrowing an expert

A number at position 12 of an Ergo hidden vector need not mean the same thing at position 12 in Kimi. We start with the same snippets in the two tokenizers, reset causal attention at every boundary, and pair the mean hidden vectors before the first routed feed-forward layer, excluding BOS. Each model can use a different number of tokens. We fit on 256 examples from the training split of [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), 64 per topic. Each example contains up to four words, limited to 48 characters and 12 ordinary tokens in each model. The four classes are world, sports, business and science/technology. This is a small, balanced classification study. These prefixes can be ambiguous.

The training sources are [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26) and [Kimi K2 Instruct](https://huggingface.co/moonshotai/Kimi-K2-Instruct/tree/fd1984e2b7a3350dbf7305fe73a4ede25c14de50). The [Kimi reader](foreign.py) decodes E4M3 weights and 128 × 128 scale blocks into FP32. It uses a NumPy implementation of MLA, rotary attention and the initial dense block. This is a mathematical probe with different arithmetic from native dynamic FP8 inference. No official implementation parity is implied. Prefixes and router scores use pooled representations for the probe, so these choices differ from ordinary per-token top-eight routing.

1. Whiten 64 principal components of the 8,192-dimensional Ergo states. Add one intercept coordinate. For each family, fit ridge maps A from these coordinates into native inputs and B from native states back to 64 coordinates. Kimi uses 7,168-dimensional inputs. Its held-out states are used for diagnostics and its own baseline only.
2. Count top-eight appearances on training examples. Keep four experts per family, and project each restricted router into the shared space. Select one winner per family per requested example.
3. For native up and down matrices U and D, store A Uᵀ and Dᵀ B. Project the Kimi gate the same way as U. Preserve the squared ReLU or gated SiLU between them. Absorb Ergo’s output scale into B and unit-normalize feature rows. This cancels a scalar RMS denominator on nonzero rows. Retain the nonlinear neurons, remove the need to materialize a full foreign state at inference, and store row-scaled int8 matrices. Dispatch expands selected weights to FP32 for computation.
4. Classify using train-centered unit features and ridge readouts. The shared coordinate mapping is lossy. Folding can agree numerically with an explicit translated path even if that path represents the donor poorly. A useful donor must help on held-out labels.

The eight original expert slices, including associated scales, totaled **318,941,184 bytes**. The compressed expert weights, scales, restricted routers and encoder totaled **5,936,500 bytes**. The second study’s archive with readouts and metadata used **6,116,502 bytes** and reproduced the saved classifier's scores exactly on reload. Its size excludes the host prefix, temporary dequantized arrays, activations and fitting data. Building the bank read about 7.5 GB just for the two prefixes in the first experiment. No derived weights are published.

### What failed and what transferred

[First run](https://github.com/rudycelekli/pagemoe/actions/runs/49900890747) · [decisions](../results/hybrid-bridge.json) · [Second run](https://github.com/rudycelekli/pagemoe/actions/runs/49902889335) · [decisions](../results/bank-portable.json)

| Correct on first 128 examples | Count |
|---|---:|
| Kimi early features / Ergo early features | 62 / 61 |
| Shared coordinates alone | 54 |
| Projected Ergo alone / translated Kimi alone | 56 / 45 |
| Gated / equal mixture | 53 / 53 |
| Shuffled Kimi training correspondence | 51 |
| Int8 mixture with refitted head | 52 |

The centered cosine between predicted and measured Kimi inputs was 0.363 versus −0.007 after shuffling training pairs. Maximum per-expert normalized squared error from folding was below 4 × 10⁻¹³ on the evaluated rows. These are separate metrics. The aligned mixture won 16 and lost 14 against the shuffled mixture on discordant examples. Evidence for a label benefit is weak. Expert 50 won every translated Kimi call and 127 of 128 restricted Kimi calls with actual Kimi input.

For the next 256 disjoint examples, the Kimi router subtracts each candidate’s average training score. Kimi experts 50, 131, 84 and 154 received 85, 89, 59 and 23 calls. With these offsets, translated and restricted native routes agreed 159 times. Higher utilization alone cannot establish specialization.

| Correct on next 256 examples | Count |
|---|---:|
| Ergo early features / Kimi early features | 135 / 122 |
| Packed Ergo / packed Kimi | 104 / 114 |
| Equal score mixture with host | 135 |
| Fitted score mixture with host | 133 |

The fitted mixture gave 60% to the host, 30% to packed Ergo and 10% to packed Kimi. It corrected six host errors and introduced eight. The Kimi branch by itself solved 33 host misses but missed 54 host successes. Sixteen cases were correct only on the translated Kimi branch among those three paths. A selector with access to the labels could have reached 190/256. That is a diagnostic ceiling, never an inference result.

### Conditional calls

[Third run](https://github.com/rudycelekli/pagemoe/actions/runs/49903968954) · [decisions and timings](../results/calls-margin.json)

On 512 further snippets the host requested help on 246. The training-only median top-two gap was 0.2228. The conditional scorer matched the corresponding full or bypassed decision on every example.

| Approach | Correct out of 512 | Median time for 512 after host prefix |
|---|---:|---:|
| Original Ergo features | 229 | 4.12 ms |
| Original Kimi features | 260 | — |
| Packed Ergo alone / Kimi alone | 202 / 177 | — |
| Always average three scores | 233 | 39.98 ms |
| Fitted weights | 245 | — |
| Random calls with same count | 236 | — |
| Conditional, remove Kimi | 249 | — |
| Conditional, both branches | 238 | 24.68 ms |

Conditional calls saved 38.3% of median post-prefix batch time versus always averaging and were faster in all 12 warm repetitions on one AMD EPYC 9V74. The bank was loaded already. Neither disk latency nor the host prefix is included. Relative to the host, the policy fixed 39 cases and broke 30 (paired p = 0.336). Against removing Kimi it won 19 and lost 30 (p = 0.152). **The joint gate failed.** The study supports skipping work. It does not establish that an extra family improves accuracy. A next test should predict which donor can fix a particular host error and let the host abstain from borrowing. Include a same-size host-only control and freeze on new data.

The panels use the same training examples and distinct test prefixes selected in dataset order. Later hypotheses were informed by earlier experiments. The reports include two-sided exact binomial tests on discordant counts. These are descriptive, without multiplicity correction or an assumption that adjacent news items are independent. Evaluate on independently collected, deduplicated contexts before generalizing. Full text generation, deeper-layer transfer, a causal effect of specific expertise, and improvement over either complete checkpoint remain untested.

[MergeME](https://aclanthology.org/2025.naacl-long.117/) and [BTS](https://aclanthology.org/2025.emnlp-main.347/) are related work on heterogeneous merging and combining specialist models. The question here is narrower. Can we compile a cross-family expert into a tiny, conditionally executed path and recover enough extra correct answers to justify its cost? A priority claim would require much broader comparisons, including matching the parameter budget with trained random features, other alignment methods and additional seeds.

## Exact Ergo prefill

[Hosted trials](https://github.com/rudycelekli/pagemoe/actions/runs/49899536868) · [English](../results/online-deep.json) · [Code](../results/online-code.json) · [French](../results/online-french.json)

The CPU reader takes prompt tokens directly. It computes routes and active channel sets as it goes. The baseline and candidate share one source read and independently advance their states from identical embeddings. Both use the same PageMoE attention, quantization math and ordered accumulation. There were **228 matching FP32 output rows** across 42 blocks and **1,632 matching ordered router slots** across the routed blocks. The 32-block case is one four-token input, including BOS, halfway through Ergo. The three public inputs are engineering checks. This does not establish equivalence to an external implementation or guarantee equality for every input.

| Input | Blocks × tokens | Ordered down | Adaptive down | Paired wall | Range payload reserved | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Glass sings. | 32 × 4 | 6.369 s | 6.888 s | 1,122.4 s | 47.78 GB | 803.8 MiB |
| Python | 5 × 12 | 1.721 s | 2.004 s | 289.5 s | 13.35 GB | 719.7 MiB |
| French | 5 × 8 | 1.746 s | 1.601 s | 177.3 s | 10.00 GB | 726.6 MiB |

The ordered and adaptive columns time only shared and routed down operations, including conversion. Each trial is one paired pass on a different hosted CPU (AMD EPYC 7763, AMD EPYC 9V74, Intel Xeon Platinum 8573C respectively). The paired wall column includes remote reads and both paths. The payload allowance includes retries, with tokenizer metadata outside the trial counter. The 64 MiB cap covers retained transformed weights. Process peaks come from GNU time.

Shared BF16 selective expansion took less time on all three inputs. The routed MXFP4 conversion lost on all three. On the long run, 148 builds and 652 bypasses produced zero cache hits. Just 315,514 of 3,276,800 routed channels were active across expert groups, but discovering them still required reading original weights. **The joint speed target failed.** The one-shot command therefore defaults to ordered routed experts and selective shared expansion. This combination needs a separate timed trial. Use 64 MiB to reproduce the adaptive policy measured here. There is no end-to-end or weak-laptop speed claim.

## Reproduce

From a checkout with a C compiler and Python 3.12, run the checks offline after installing dependencies.

```sh
python -m pip install -e '.[text]'
python -m unittest discover -s tests
python -m research.online_report
printf 'Glass sings.' | python -m pagemoe.online --root /path/to/Ergo --stdin --depth 32 --cache-mib 64 --verify
```

The reader expects a canonical MXFP4 snapshot with tokenizer, index, config and the relevant consecutive shards. Supply 1–512 token IDs with `--ids` instead of `--stdin` for an exact token sequence. The output is a block-state digest. To request remote weights, replace `--root /path/to/Ergo` with `--fetch --limit-gib 96`. This authorizes up to 96 GiB of payload including retries and reserves 64 MiB for a remote tokenizer when needed. Use public inputs only. Byte ranges can reveal token IDs and expert choices.

The following opt-in research commands read several GB per run from Hugging Face. They use public datasets and model slices and have no overall network cap. Use trusted snapshots and review each provider’s terms before reusing derived models. The 512-case experiment builds a local file, runs all baselines and records a margin for reuse.

```sh
python -m pip install pyarrow tiktoken
python -m research.bridge_trial --fetch --record first.json
python -m research.portable_trial --fetch --bank second.npz --record second.json
python -m research.portable_trial --selective --fetch --bank expert.npz --record margin.json
gap=$(python -c 'import json; print(json.load(open("margin.json"))["policy"]["threshold"])')
printf 'Markets rebound after slump' | python -m pagemoe.portable --bank expert.npz --root /path/to/Ergo --margin "$gap"
```

Only load your own trusted archives. This last command is offline and requires the first three canonical Ergo shards, index, config and pinned tokenizer. It reads at most the first four words as in training. It returns one news category, uncalibrated scores and requested expert IDs. The hosted trial verifies the bank on pooled states. The complete offline command still needs a full local snapshot test.
