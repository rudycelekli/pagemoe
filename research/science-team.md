# Can two small models solve a science task together?

[Interactive results](https://rudycelekli.github.io/pagemoe/team.html) · [Original protocol](science-team-plan.md) · [Results directory](../results/science-team) · [Earlier experiments](public-pilots.md)

## Eight official grades

On two new tasks, the team solved **0/2**, Qwen3 solved **0/2**, Qwen2.5 solved **0/2** and a fixed tool control solved **0/2**. All eight [Harbor trials](https://github.com/rudycelekli/pagemoe/actions/runs/49914960517) completed with valid binary grades. GitHub marks the run successful when grade collection works. The earlier symbolic regression failure is separate.

We deliberately selected two tasks in [Terminal-Bench-Science v0.1.0](https://github.com/harbor-framework/terminal-bench-science/tree/f81afac4f11048e77a15dfc8fb1dbfb897fea0ce). We read their public instructions and built specialized tools. Development tables were used to test the statistics tool. Neither reference solutions nor hidden cases were used to develop or rank strategies. The public task descriptions were known to us. This is a test of choosing search methods under hidden verification, too small and too specialized to estimate scientific coding ability.

| Arm | Spin strategy IDs | Sum of energies ↓ | Agent seconds | Table strategy IDs | Agent seconds |
| --- | --- | ---: | ---: | --- | ---: |
| Qwen3 0.6B | 2, 5 | −126,538 | 130.9 | 5, 2 | 175.8 |
| Qwen2.5 0.5B | 4, 3 | −126,450 | 114.3 | 3, 4 | 165.9 |
| Team | 2, 4 | −126,218 | 237.3 | 5, 3 | 300.8 |
| No model | 1, 2 | −126,722 | 43.9 | 1, 2 | 0.3 |

Here strategy IDs are one-based. Code and traces start at zero. Both models use 4-bit weights, an 8 MiB window, and two orderings of six options. The agent averages log scores after reversing the second order. The team takes Qwen3’s favorite then Qwen2.5’s highest remaining choice. The fixed arm always takes the first two. Equal numbers of strategies do not guarantee equal computation. Agent time includes ranking, execution in the terminal and upload checks. It excludes downloads, environment setup, and the separate verifier. In particular the table solver executes during grading. Agent times on separate runners are descriptive only.

The [physics tool](science_spin.py) tries to certify a solution from local cube bounds and then runs the selected searches. No instance was certified before search. Every one of six instances needed a true minimum. The fixed arm achieved the lowest sum of energies and still failed. For [linked tables](science_tables.py), all four submitted programs were distinct. The official grade does not isolate whether budget, coverage, time, or a different condition caused rejection. We did not tune on failed cases.

## Memory and scoring

The first team worker peaked at 281 MiB on the physics task and 408 MiB on the tables task. This misses the 256 MiB target. We then implemented a separate [scoring algorithm](../pagemoe/branch.py) and evaluated it on exactly the same instructions. It does not change the original grades.

1. Tokenize each ordering with the appropriate model. Share only complete identical tiles and preserve at least one private tile per branch.
2. Process one transformer layer across those tiles and both continuations. Store the hidden vectors for the next layer. Keep one layer of attention keys and values and overwrite each branch’s private suffix. Causal attention prevents an earlier answer from seeing a later one.
3. Reuse up to 12 MiB of packed projections within a layer. Release the blocks on every layer transition. Score just the six letter rows of the tied output head.
4. Exit the inference worker before loading the next model. Pass the rankings to the selection rule. This path gives final-position scores only. It discards the cache needed to keep generating text.

| Scoring replay on one AMD EPYC 7763 host | Peak worker RSS | Worker seconds | Counted weight reads |
| --- | ---: | ---: | ---: |
| Qwen3 mapped alone | 731.6 MiB | 237.9 | Unmetered |
| Qwen2.5 mapped alone | 417.5 MiB | 170.7 | Unmetered |
| Both mapped simultaneously | 1,012.1 MiB | 412.3 | Unmetered |
| Stream one model at a time | 411.3 MiB | 414.2 | 29.304 GB |
| One layer at a time, sequential workers | **169.7 MiB** | **239.5** | **0.900 GB** |

The replay used **83.2% less peak worker RAM** and scored **1.72× as fast** as the run with both models loaded together. Against sequential streaming the peak fell by 58.7%, scoring was 1.73× as fast and counted reads fell by a factor of 32.5. The eight six-option probability vectors were identical to the mapped reference. All four model-by-task rankings matched across both official model arms, the Mac replay and the Linux replay. Only the optimized replay passed the memory criterion. This is a follow-up after the original miss.

Single-model rows perform half the rankings. The two-model optimized run was still slightly slower than mapped Qwen3 alone and clearly slower than mapped Qwen2.5 alone. The original Harbor executions did not use the new scoring implementation.

The [matched Linux replay](https://github.com/rudycelekli/pagemoe/actions/runs/49915880556) ran the new method first, both mapped together next, then each model mapped and streamed alone in fresh processes. All paths used the same inputs and token tile width 64. Original Markdown can differ from the text Harbor sends. We stopped the first unmatched memory runs and checked both normalized SHA-256 values against the actual trial records before measuring. Peak RSS includes tokenizer and worker runtime. It excludes the parent, Docker, solver, grader, and operating system file cache. Streaming counts bytes requested through PageMoE’s window after initial verification. These counts include embedding and output rows. They do not measure hardware traffic or cold disk I/O. The speed comparison is one ordered pass without randomization or uncertainty estimates.

On the separate 24 GiB M4 Pro replay, peak worker RSS fell from **929.2 to 208.6 MiB** (77.5%). All eight probability vectors matched. With both models mapped the workers took 413.3 seconds. Ordinary streaming took 250.3 seconds at 473.8 MiB. The one-layer method took 375.2 seconds. It was slower than ordinary streaming on this run. The local baseline was collected later under different contention, so the timing comparison is uncontrolled. This is a memory feasibility check. A physical low-memory laptop remains untested. Both models still need 613,515,504 bytes of weights on disk plus tokenizers. There is no claim of general chat speedup, model-file compression or a comparison with llama.cpp here.

Prior work includes [SGLang](https://arxiv.org/abs/2312.07104) on prefix reuse and [FlexGen](https://arxiv.org/abs/2303.06865) on scheduling tensor access. Our engineering contribution here is a reproducible CPU implementation combining shared prefix tiles, a single-layer attention buffer, and selected output rows for bounded option scoring. The experiment measures the combination. Separate ablations are needed to isolate each benefit. No priority claim.

## Can advice survive when the donor is removed?

We sampled six questions per subject across 14 subjects from [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) by stable hash after excluding every question from the earlier pilot. The original 70 examples supplied per-letter calibration from the other 13 subjects only. Public pretraining exposure is unknown. This is our custom zero-shot forced-letter test.

| Method | Correct out of 84 |
| --- | ---: |
| Qwen3 alone | 20 |
| Qwen2.5 alone | 17 |
| Qwen3 after calibration | 18 |
| Qwen2.5 after calibration | 16 |
| Both with one byte per choice | 18 |
| Both with full-precision advice | 20 |
| Rotated advice | 16 |
| Receiver plus distilled correction | 19 |
| Receiver plus scrambled-teacher correction | 16 |

The one-byte team fixed six mistakes and introduced six compared with calibrated Qwen3. The secondary donor-free method fixed two and introduced one (paired p = 1.0). Its comparison against the scrambled teacher gave p = 0.629. The transfer criterion failed. Raw Qwen3 matched the full-precision team. The original two-model scoring trace on the Mac took 1,141.1 worker seconds and peaked at 448.4 MiB with ordinary streaming. No speed or memory claim for this test.

The [live rule](science_advice.py) sends the receiver a signed byte per option for the donor’s typical-letter-adjusted log score. This describes the size of the signal in the combiner. We retain both full traces to check the result. Both models are needed to produce those signals. The [secondary screen](transfer-screen.md) instead fits a 14-byte correction per subject from donor preferences on 65 earlier questions outside that subject. Another 14 bytes hold the scrambled control. Fitting never uses correct answers. Both predictors use the same Qwen3 scores and text features at test time. The donor also ran for the separate live comparison. We have no isolated timing of the distilled predictor.

### Post-hoc precision experiment

Four decisions changed under one-byte rounding and two of those changes lost correct answers. We added [adaptive refinement](../pagemoe/advice.py). Each quantized entry describes a range. The receiver adds its own scores to those ranges and discards any option whose best possible score is strictly below another option's worst possible score. It requests exact donor values for any remaining contenders when there is more than one. Ties retain their original order, with unbounded intervals at the clipping limits.

On [replay](advice_replay.py), **9 of 84** questions needed more detail. The method preserved **84/84** full-precision decisions and recovered 20/84 correct. The payload included 798 initial bytes, 160 bytes of reply masks and 144 bytes of refinements. That totals **1,102 bytes** versus 6,384 bytes in float64. The stronger simple control, float16, also preserved all 84 choices in 1,596 bytes with no return trip. Adaptive exchange saved 31% relative to that control. This is a protocol accounting experiment on the same scores. No network latency was measured. Retain the original donor scores at the sender until the mask arrives. A real transport adds framing and may favor the one-way control.

## What if the searches shared partial answers?

After the official physics failure we used only independently generated grids. We reused the fixed strategy IDs from the trial. No language model read a generated grid. Each search had two starts of 160 sweeps each. We know the achieved energies, not the optima.

* [Whole components](spin-merge-plan.md) improved over the better parent on **0/64** mixed-strategy cases. The method selects the lower-energy orientation of each disconnected region of disagreement, related to [multi-qubit correction](https://arxiv.org/abs/2010.00115). The same operation improved 19 of 64 pairs of Qwen2.5-selected starts. This is an exploratory subgroup finding.
* [Local repair](spin-repair-plan.md) sent one bit per site on **64 new grids**. Prioritizing disagreements won 11, tied 40 and lost 13 against a shuffled mask (exact paired sign p = 0.839). Mean energy was −2394.73 against −2394.83 for shuffled hints. Selecting low-stability sites reached −2397.17. Lower is better. The mixed pair lost on average to the Qwen3-only pair with the same repair budget (−2406.92).

These controls favor incorporating objective measurements before allocating more solver time. The next experiment should compare a controller using early progress against a method using only model scores, at the same total wall time on fresh problems. Reserve the next official tasks for a general agent with no hand-authored task adapters.

## Try it locally

Use a source checkout with the text dependencies installed and verified PageMoE checkpoints in .cache/qwen3 and .cache/qwen25. The ranker reads one JSON object on standard input. It does not download weights, execute suggestions or send prompts to a service.

```sh
python -m research.team_rank <<'JSON'
{"question":"Which techniques are most appropriate for fitting a straight line to observations with severe outliers?","options":["Ordinary least squares","Huber regression","Random guessing","K-means clustering","RANSAC","Nearest neighbor classification"]}
JSON
```

On our Mac the choices were 4 and 1 (RANSAC and Huber regression), with 204.5 MiB peak worker RSS. This is a demonstration. Qwen3 alone picked the same pair.

## Reproduce the measurements

* Run `python -m research.science_audit` in the checkout to verify trace checksums, grades, selected policies, regenerated table submission hashes, scoring comparisons, paired counts and the dashboard. The checksum list detects accidental changes and does not authenticate the authors. It cannot independently verify hidden answers.
* [Harbor workflow](../.github/workflows/science-team.yml) at cdd4a53 used Harbor 0.25.0, Linux and Docker. The later optional branch engine is for future trials. The published grades used stream. [Memory workflow](../.github/workflows/science-memory.yml) at c122fd4 used the same prompt digests on one hosted CPU runner. No commercial inference API was used. Electricity, hardware use and provider charges were not metered.
* For a new local memory run, use the two instruction files normalized as in the memory workflow and named by task slug with extension .md. Run `python -m research.science_branch .cache INPUT_DIR new-branch.json` and `python -m research.science_team INPUT_DIR .cache new-control.json`.
* With PyArrow and the pinned parquet, run `python -m research.science_advice DATA.parquet .cache new-advice.json` and `python -m research.transfer_screen DATA.parquet new-advice.json new-transfer.json`. The second command also checks question IDs, subjects, lengths and answer keys. This step requires the original dataset because we do not distribute questions or option text.
* With a C++17 compiler run `python -m research.spin_merge new-merge.json` and `python -m research.spin_repair new-repair.json`. The second uses the original strategy choices in the checked-in record. Different C++ libraries can change random shuffles.
