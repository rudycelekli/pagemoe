# A standalone four-topic classifier

Freeze before looking at outcomes. Can we use information from five frozen embedding tables while removing every source checkpoint and tokenizer from the deployed path? This intentionally trades away context, generation and generality. No contextual expert routing is measured here.

Use the pinned AG News revision. Use up to 32 ASCII words (2–24 letters, unique after truncation) in the first 4096 characters. Build a vocabulary of at most 32,768 words by document frequency from training text only. Deduplicate normalized sequences in dataset order across splits. Shuffle training candidates with NumPy seed 724. Balance 2,048 fit rows and 1,024 separate calibration rows by class. Exclude the first 4,096 test records to avoid the earlier short-prefix panels. Shuffle remaining candidates with seed 725 and balance 2,048 held-out rows. This is a new task length. Keep prior results separate.

Read only input embeddings for the mathematical experiment. For each word use a space-prefixed lower-case spelling and mean over each tokenizer's pieces. Center the vocabulary, normalize word vectors, weight by inverse document frequency and learn a four-column ridge projection on normalized summed document vectors. A positive document scale does not affect the highest scoring class for one source. Fix score scale on calibration examples. Include a purely lexical smoothed log-count path.

Fit nonnegative score weights on calibration rows with separate coefficients for words present versus absent from the supervised fit split. Fold these contributions into a single four-score row per word. Use global signed int8 rounding. Also test shared weights, equal weights, each original and calibrated source separately, and refitted leave-one-out controls. Report all arms. An exact score tie abstains and counts as incorrect.

Success requires a serialized bank below 512 KiB, exact standalone Python and JS decisions on all test cases, at least 99% decision agreement with the floating mixture, and more correct classifications than every raw and calibrated single source including the word baseline. Compare the two-group gate separately against shared weighting. Disclose paired disagreements and simultaneous uncertainty before claiming a general benefit. No source weights, trained bank or dataset text in the public record. Build and warm inference measured separately. The hosted study uses Ergo, Kimi K2, Qwen3 0.6B, DeepSeek R1 Distill Qwen 1.5B and SmolLM2 135M. A separate Mac study uses cached small models on the same examples, without tuning between panels.

## Extra held-out check after the first results

Keep the existing Mac bank unchanged. Use the next 256 per class from the
same seeded, deduplicated test remainder. Compare word TF-IDF and character
3–5 gram TF-IDF linear SVMs, C=1, trained on all 3,072 labeled fit and calibration
items, using the same normalized input text. Also report their scores on the
original 2,048 for context. No grid search. Publish the new 1,024 decisions
and a paired comparison with each baseline, counting ties as wrong.
