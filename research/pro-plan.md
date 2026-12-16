# MMLU-Pro CPU pilot

Separate from news classification. Freeze before scoring. Use all 14 subjects,
five test items per subject with the lowest SHA-256 of PageMoE-pro-v1/ followed
by the decimal question ID. No length filtering, no use of rationales, validation
examples or labels in prompts. Zero-shot native chat templates, choose the highest
first-token logit restricted to the single letters for the presented options.
This is a pilot, not the official full benchmark protocol.

Use the pinned four-bit Qwen3 0.6B and Qwen2.5 0.5B Instruct decoders. If both
pick the same letter, stop. Otherwise add an eight-bit SmolLM2 135M Instruct vote.
Use a majority when present. For three different answers, maximize the sum of
probabilities normalized separately over the available letters. Break ties by
option order. Evaluate missing votes only after the conditional run for an exact
all-three control and single model comparisons. Count every question.

The policy must give identical decisions to the all-three rule. Report calls
omitted, observed model scoring time separately from load time, per-model and
per-subject counts and paired disagreements. A quality win requires more correct
answers than the strongest individual model. This does not evaluate the standalone
word table, a complete Ergo or Kimi model, or category-wide generalization.
