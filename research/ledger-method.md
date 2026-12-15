# When a skipped guess still teaches the decoder

[Protocol](ledger-plan.md) · [Bound protocol](ledger-bound-plan.md) · [C++](../integrations/llama/ledger.h) · [Independent replay](ledger_audit.py) · [Experiments](ledger.md)

## What is observed

Consider a greedy, single-request decoder with a one-token draft. Once the draft has proposed token x, the controller chooses whether to check two positions together or process one position. In either case the committed next token y supplies an agreement label. If we skipped verification, x = y measures agreement with the single-position path. We never need to execute an extra target call to obtain it. **Two target shapes can yield different tokens.** This is an observed label for one execution, with a fixed-transcript assumption needed for the alternative.

If the guess is checked and accepted, the target can also provide a bonus token. The draft never visits the intervening prefix to make a decision. That missing label is different from a skipped guess and must stay unknown. Our last observation is right-censored. We omit the final decision and measure only the advances between consecutive decisions.

## Selecting the action

Let V₀ and V₁ denote verification and other nondraft work for a single and paired step. D₀ is the first draft time. D₁ and D₂ are the draft costs after advancing one and two positions respectively, including deferred replay. This distinction matters because today's hit can make tomorrow's draft more expensive.

Let N be the number of positions covered, A the number of offers, M the number of accepted offers and h the indicator of a final accepted offer in the measured prefix. There are N − M rounds. Of the rounds after the first, M − h replay two positions. Under constant costs the total C therefore satisfies

    C = (N−M)V₀ + A(V₁−V₀) + D₀ + (N−M−1)D₁ + (M−h)(D₂−D₁)
    C − D₀ + D₁ + h(D₂−D₁) = N(V₀+D₁) + A(V₁−V₀) − M(V₀+2D₁−D₂)

The left side replaces initial and final costs with steady-state costs. For a fixed token budget the right side gives a local price E = V₁−V₀ and a hit value H = V₀+2D₁−D₂. Comparing pH with E gives a **myopic** rule. It ignores the opportunity cost of consuming a future decision point. This identity has exact boundary corrections for the stated model. The policy is a heuristic under variable prices. These terms concern the post-draft choice. They do not value switching off the draft entirely.

[Ledger](../integrations/llama/ledger.h) estimates all prices on the current CPU with integer microsecond averages. After initialization it clips new samples to half through twice the current mean and incorporates one eighth of the difference. We time a draft up to the decision and charge remaining work through the next decision start to verification. We floor H at one microsecond and clip the cutoff into 0–1,000,001 millionths, including a sentinel above one. With q the current confidence, b its eighth of the unit interval, and s and n the previous hits and observations for that bin, the score is

    p = (4q + s_b) / (4 + n_b)

This is shrinkage toward the current confidence. The four initial actions alternate offer and skip. Every 32 steps one pair of probes refreshes both prices. Other actions offer when the score reaches the cutoff. All state resets with the request. Confidence uses the logits available from the draft sampler. It is a feature, with no guarantee of correct calibration.

Censored receives no update after skips. Always offers at every step. These variants use the same implementation and costs, including delayed draft replay. All three emit numeric traces during the public study. Ordinary CLI calls omit candidate IDs. Prefix decisions can change which future positions appear. Rescoring on a fixed sequence of observed positions isolates changes in the rule, while the live Censored experiment measures performance with a potentially different path.

## Sharp bounds with missing labels

Assume for this analysis only that the token sequence and one-token draft guess at a given prefix are fixed across schedules. Put the N positions on a path. An edge from i to i+1 is available if the candidate at i matches. A hit uses both positions. A feasible set of hits must consist of disjoint edges. Conversely, any such set can be realized by offering on its left endpoints and skipping elsewhere. This models unconstrained action sequences, with no mandatory probes. It does not permit a pair to cross the end of the measured prefix.

For a fully labeled path, let K be the maximum matching size. Take the earliest available edge. Some maximum matching contains it, because we can replace the next conflicting edge with this one or add it if both endpoints are free. Removing both endpoints gives the same problem on a shorter path. Induction gives a linear greedy algorithm using constant auxiliary space.

With unknown labels, K is monotone in edge availability. Setting every missing label to zero and then to one gives the exact minimum L and maximum U under arbitrary completions of those labels. Both assignments are feasible in this abstract model. They need not be attainable by a particular neural network. Revealing skipped outcomes only removes completions, so L cannot fall and U cannot rise. This can identify the optimal hit count even with unvisited positions. For example the four-position path [hit, unknown, hit] always has K = 2. The path [unknown, hit, unknown] has K between one and two.

For H > 0 and E ≥ 0 normalize a successful hit to one unit and let c = E/H. An informed scheduler needs no rejected offers. Its best corrected saving over always declining after draft is max(0,1−c)K. An observed path earns M−cA. The possible gap to that informed scheduler is therefore

    [max(0,1−c)L − M + cA, max(0,1−c)U − M + cA]

This curve is a sensitivity analysis in model units. The dashboard never substitutes it for actual seconds. The proof does not cover sampling, multi-token drafts, memory paging, changing target outputs or nonstationary costs.

[Tests](../tests/test_ledger.py) enumerate all 1,093 ternary paths of zero through six edges, all completions and feasible matchings. They check all 729 six-round skip, miss and hit schedules for the corrected cost identity. A synthetic C++ intervention changes verification cost with fixed confidence generation, then Python replays its decisions and rejects corrupted fields.

## Position relative to existing work

[BanditSpec](https://arxiv.org/abs/2505.15141) already studies adaptive speculative configurations. [Learning to Draft](https://arxiv.org/abs/2603.01639) addresses adaptive cost-aware decisions. [The Limits of Speculation](https://arxiv.org/abs/2609.22156) examines counterfactual oracles and marginal cost in MoE. [SubTernary](https://arxiv.org/abs/2610.28671) studies CPU speculative execution and SIMD.

The research question here is narrower. Can price correction for deferred replay and feedback from skipped one-token proposals improve a CPU decoder, and how much uncertainty in an offline schedule remains after observing that feedback? The path matching lemma uses elementary combinatorics. Its application, falsifiable assumptions, measured feedback intervention and replayable implementation form a candidate contribution. Priority, transfer across independent corpora and superiority over alternative methods remain open.
