# Five sources, one offline news classifier

[Open the reader and comparisons](https://rudycelekli.github.io/pagemoe/votes.html) · [Frozen design](vote-plan.md) · [Hosted job](https://github.com/rudycelekli/pagemoe/actions/runs/49906759862) · [Five-source record](../results/votes-hosted.json) · [Mac record](../results/votes-mac.json) · [Additional controls](../results/votes-replication.json)

Can several AI models teach a single task to a much smaller file? We used their input embeddings, which assign numbers to words or parts of words, to learn four topic scores per word. At deployment the browser can discard all five checkpoints and tokenizers. A **398,023-byte** table holds 32,768 word spellings and four signed bytes per word. That number excludes browser code and runtime memory.

This is a new classifier for [AG News](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4), not a compressed general-purpose language model. It ignores word order and cannot generate text. It has a different input length, label budget, method and evaluation split from the [earlier four-word experiment](online.md). Their scores are not directly comparable.

## Recorded accuracy

| Correct on 2,048 held-out items | Hosted CPU | Mac |
|---|---:|---:|
| Word counts alone | 1,754 | 1,754 |
| Best individual embedding classifier including calibration | 1,778 (Kimi) | 1,758 (Qwen3) |
| Equal mixture including word counts | 1,791 | 1,780 |
| One shared set of weights | 1,796 | 1,785 |
| Separate weights for seen and unseen words | 1,803 | 1,786 |
| Final int8 file | **1,803 (88.04%)** | **1,786 (87.21%)** |
| Decisions identical to the float mixture | 2,048 | 2,045 |
| Abstentions counted as errors | 0 | 1 |

Both passed the frozen engineering criteria. The five-source table corrected 48 errors and introduced 23 relative to the best individual classifier. The Mac file corrected 67 and introduced 39. The largest Holm-adjusted two-sided exact paired p-values across raw and calibrated individual comparisons within each panel were 0.0041 and 0.0268. Related news stories may violate independence. Both panels share examples and are not independent replications.

The evidence is weaker for the proposed weighting rule. The difference against global weighting on the hosted panel was 12 wins and five losses (unadjusted p = 0.143). Omitting SmolLM2 tied the hosted result. Dropping Qwen2.5 and refitting the remaining Mac mixture gained five cases. These are diagnostics, not a new winner selected on test data. No evidence yet that every source is needed.

On a new 1,024-item remainder, the unchanged Mac file got **888** correct. Two linear support-vector classifiers trained on all 3,072 labeled examples got **876** using word features and **869** using character features. Paired wins/losses were 48/36 and 52/33 (unadjusted p = 0.230 and 0.0503). These gaps are inconclusive. On the original 2,048, those comparators got 1,775 and 1,771. The remainder comes from the same dataset.

## How the smaller file works

1. Use the first 32 alphabetic runs of length 2–24 from the first 4,096 characters, lowercase and deduplicate. Construct a frequency-ranked vocabulary using training text only. A tie in the final score, including no recognized words, abstains.
2. Fit 2,048 examples, calibrate on 1,024 disjoint examples and evaluate a balanced 2,048. Skip the first 4,096 test records before sampling. The trial reads labels to balance the splits. Fitting uses no test labels. Seeded order, exact sequence deduplication and sample digests are in the [compiler](vote_trial.py). The fit split contains 9,706 vocabulary words. “Unseen” means absent from the supervised fit, not unknown to the training corpus.
3. For each source independently, take the mean of its embedding rows for each space-prefixed word, center across the vocabulary, normalize, and scale by inverse document frequency. Fit a ridge classifier on normalized sums. Matrix multiplication distributes over addition, so compute the projected score for each word once. At inference add the word scores. Discarding a positive document norm preserves a single classifier's argmax. The mixture is explicitly calibrated on the unnormalized sums.
4. Learn two sets of nonnegative weights for combining sources, depending on word presence in the fit split. Add a log-frequency baseline as a separate input. Bake the weighted sum into the final four scores before global int8 rounding. This eliminates model calls at runtime. There is no dynamic neural expert in this path.

The hosted run used Amazon Ergo, Kimi K2 Instruct, Qwen3 0.6B, DeepSeek R1 Distill Qwen 1.5B and SmolLM2 135M. The 24 GiB M4 Pro used cached Qwen3 0.6B, Qwen2.5 0.5B Instruct, Qwen2.5 Coder 0.5B Instruct and SmolLM2 135M. [Revisions and digests](../pagemoe/adapters.py) identify the small checkpoints. DeepSeek here is a Qwen-based distillation. The models are not five fully independent families.

| Timing | Hosted Xeon 8370C | Mac M4 Pro |
|---|---:|---:|
| Build including reads | 124.4 s remote | 9.7 s cached |
| Load the local file in Python | 77.2 ms | 44.2 ms |
| Python scoring, median of 7 warm batches of 2,048 | 47.2 ms | 26.7 ms |
| Node scoring, one warm-table batch of 2,048 | 49.0 ms | 20.7 ms |

Build timing includes training and predictions for the controls. Node timing excludes parsing the file. In both cases Node and standalone Python matched the integer reference for every decision. In Chrome on the Mac, all 2,048 decisions from the offline HTML also matched. A 360-pixel layout check is not a phone benchmark. The public reader ships without the fitted files. It runs only a user-selected bank. The example data and trained files stay outside Git.

[FastText](https://aclanthology.org/E17-2068/) and [fastText.zip](https://arxiv.org/abs/1612.03651) establish important prior work on efficient and compressed text classification. The question here is whether projecting several frozen sources into one small score table and weighting familiar and unfamiliar words differently pays for itself. The first test supports the combined classifier on these examples. The incremental value of separate weights and novelty relative to existing compression methods remain open. A matched fastText comparison and a separate corpus are needed.

## Build your own

Use Python 3.12, a C compiler and Node 22 or later. The following opt-in command reads multiple gigabytes of public model and dataset data and has no total network cap. For large checkpoints it requests embedding ranges. It downloads complete small checkpoints. Use trusted sources and review applicable model and dataset terms before distributing a fitted table.

```sh
python -m pip install -e '.[text]' pyarrow tiktoken
python -m research.vote_trial --fetch --bank news.pmv --record news.json
printf 'Markets close higher after earnings' | python -m pagemoe.votes news.pmv
python -m research.vote_html news.pmv offline.html
```

Open the HTML directly in a current browser or load the .pmv in the public reader. Neither scoring path requires network access. The offline file includes compressed bank data, styles, prediction code and recorded results. To avoid model downloads, use the four existing PageMoE cache directories and the pinned train and test parquet files renamed train.parquet and test.parquet in a local folder.

```sh
python -m research.vote_trial --dataset /path/to/news --cache .cache --names qwen3 qwen25 coder smol --bank mac.pmv --record mac.json
python -m research.vote_report
node tests/check_votes.mjs
```

The [additional comparison](vote_replication.py) uses scikit-learn 1.6.1 and requires the original Mac bank digest. Different linear algebra libraries may produce different floating-point scores. The offline checker verifies published records independently of bank availability.
