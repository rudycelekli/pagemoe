# Can small models help each other on public tasks?

We tested two separate systems. The [398 KB news classifier](votes.md) cannot do either job. It uses precomputed word scores. These pilots need real language models at inference time.

## Terminal-Bench-Science

[Fixed design](science-plan.md) · [Agent](science_agent.py) · [Public task release](https://github.com/harbor-framework/terminal-bench-science/tree/f81afac4f11048e77a15dfc8fb1dbfb897fea0ce) · [Harbor job](https://github.com/rudycelekli/pagemoe/actions/runs/49911579515)

**Graded failure, reward 0.** [Run record](../results/harbor-science.json) · [Training-only diagnostic](../results/science-control.json). Harbor 0.25.0 reported one trial and zero exceptions. Both models produced three different proposals with no overlap. The best of the six was boosted trees with a pooled training cross-validation macro F1 of 0.5415. This is not the hidden score. Agent time including downloads was 90.8 seconds. The separate official grader did not accept the program. The pipeline templates moved to [science_tools.py](science_tools.py) after evaluation. The recorded submission digest still matches the selected template.

This pilot uses a constrained statistics agent for one public symbolic regression task. The agent profiles the training data inside the task terminal. It asks Qwen3 0.6B and Qwen2.5 Coder 0.5B to rank ten predefined statistical methods by their first answer-letter logits. Each proposes three candidates. The agent runs the resulting shortlist in the supplied environment and selects the highest five-fold training macro F1. It writes a Python implementation from a fixed template, checks its digest and submits to a separate grader. The model never writes arbitrary shell commands. The submission has no access to an online model service.

The solution directory is excluded from checkout. The agent sees the instruction and permitted training inputs. Neither reference answers nor verifier contents are passed to the models. No user files, benchmark text, submitted program, model weights or hidden examples are in the result JSON. This measures a tool-assisted workflow. It cannot show that the model picks better methods than a search over the same ten choices. The measurement is one task, with no leaderboard or suite-level claim.

### Did searching the menu produce a meaningful training signal?

We replayed all ten pipelines on the public training rows. The shortlist contained the local winner (macro F1 0.5486). Differences from the hosted 0.5415 are small but real. The replay used scikit-learn 1.6.1 on a Mac instead of the task’s 1.5.0 Linux image. Then we held the six proposals fixed and shuffled the labels 19 times. Five shuffled shortlists matched or beat 0.5486. Their median best score was 0.5333. This is a post-hoc diagnostic, not evidence of a useful predictive signal. It does not account for model-based proposal selection, nor does it use hidden cases. See the [control data](../results/science-control.json) and [procedure](science_control.py).

We also explored marginal distributions and products of features on the public training rows. Restricting standard estimators to four unusual feature distributions gave poor cross-validation results. No alternative was submitted. These explorations are not preregistered tests. A next experiment should let the agent propose new mathematical transformations on training data and test the search on independent generated problems, including cases with random labels. Keep the next official grade on an untouched task.

To reproduce on an isolated Linux host with Docker and Python 3.12, use the [manual workflow](../.github/workflows/science-pilot.yml). It checks out only the selected instruction, task metadata, training environment and verifier from v0.1.0. Both small models are downloaded from pinned snapshots and verified. To repeat the diagnostic separately with scikit-learn 1.6.1 use the original public environment training file and run `python -m research.science_control /path/to/training_data.npz new-control.json`. Use `python -m research.science_report` to audit the recorded run. The runner needs several gigabytes free. No commercial model API is required.

## MMLU-Pro

[Fixed design](pro-plan.md) · [Dataset](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) · [Trial](pro_trial.py) · [Per-question records](../results/pro-pilot.json) · [Scorer](pro_report.py)

We selected five questions by stable ID hash from each of 14 subjects. This is 70 of 12,032 questions and a custom zero-shot letter scoring procedure. It differs from the [official evaluation](https://github.com/TIGER-AI-Lab/MMLU-Pro). No worked examples or explanations were used. Every model reads the question and all options. We score the permitted single-token capital letters at the first output position in its own chat template.

| Method | Correct | Summed model scoring time |
|---|---:|---:|
| Qwen3 0.6B, 4 bit | 12/70 | 276.67 s |
| Qwen2.5 0.5B Instruct, 4 bit | 9/70 | 205.08 s |
| SmolLM2 135M Instruct, 8 bit | 10/70 | 108.10 s |
| Majority with early exit | 12/70 | 580.10 s |
| All three, same voting rule | 12/70 | 589.86 s |
| All three, average probabilities, diagnostic | 13/70 | 589.86 s |

The first two models agreed seven times, which fixes the majority. Otherwise we used the third vote. On a three-way tie we used the highest sum of the three probability vectors normalized over the choices. We ran the seven omitted calls after the trial as a control. All 70 majority decisions matched. **There was no quality win.** Against Qwen3 alone this fixed five errors and introduced five. The expected number correct for random uniform guessing was 7.67 given the varying option counts. This is a small, public pilot with no contamination guarantee.

The models had strong positional preferences. SmolLM2 chose A on 44 of 70 examples and Qwen2.5 chose C on 28. This may reflect the forced-letter format. Option permutations and a separately calibrated control should be part of a new experiment before interpreting subject-level accuracy.

Timing sums measured calls from the same trace. They include prompt formatting, tokenization, prefill and scoring. The all-three total includes the seven later calls and is not a separate end-to-end race. The 24 GiB Apple M4 Pro spent 594.08 seconds wall time including loading, data setup and controls. Peak RSS was 1,291,321,344 bytes as reported by macOS time. This machine is not weak-laptop evidence.

### Reproduce the local reasoning pilot

Install the project with text dependencies and pyarrow. Populate your verified model cache with the listed snapshots through PageMoE. Leave the cache unchanged during evaluation. Each chat command may download a model. Exit each with `/quit`.

```sh
python -m pip install -e '.[text]' pyarrow
pagemoe chat qwen3 --cache .cache
pagemoe chat qwen25 --cache .cache
pagemoe chat smol --cache .cache
python -m research.pro_trial --cache .cache --fetch --record new-pilot.json
python -m research.pro_report
```

The trial can use `--dataset PATH` instead of fetching the pinned test parquet file. The last command audits the checked-in result, including all recorded letter votes and the early exit condition. It runs without model files.
