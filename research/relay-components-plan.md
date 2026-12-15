# Relay component test

Freeze this additional intervention before seeing outputs of the [main study](relay-plan.md). One new public guide per model, two orders, five patched arms. Do not pool these trials with the main study. The hardware, precheck, clocks, identity, lengths, reporting and execution rules are the same. No change to the main policy. All arms in this experiment use the same compiled executable. They answer mechanism questions only.

1. Stripe processes the whole draft prompt eagerly.
2. Bulk defers all draft prompt work until after the three measured target-only intervals and processes the backlog at once.
3. Fixed defers and processes up to 32 positions per round.
4. Persist uses adaptive slices and never turns off paired verification once started.
5. Relay uses adaptive slices and can stop proposing.

**Primary prediction.** Versus Bulk, pacing reduces the **maximum of the first 15 inter-ID gaps** on both models, in both orders, with the same IDs and stop, natural EOS, 128–512 content tokens and a passing review. This is an intervention on scheduling, not a claim of faster completion. Report time to ID 16, first ID, first text, wall time and maximum and p95 pauses over the full response even if they regress. A tie fails. If catch-up extends past ID 16, disclose it.

**Secondary comparisons.** Repeat that same test against Fixed to check whether adaptive sizing improves over a simple constant. Compare first ID against Stripe to test deferral. Compare full duration against Persist to test retirement. Without actual retirement we cannot attribute a gain to that switch. Record widths and prompt positions for every mode. A mechanism win against Bulk does not establish an advantage over Fixed or eager Stripe.

Grade the [guide](relay_components.py) unblinded per unique digest. Require a short title, four body paragraphs covering the specified facts and directions in order, exact email, 125–205 whitespace words including title, welcoming style and no prohibited or invented details. No answer changes or replacement tasks after the run.
