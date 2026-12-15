# Secondary analysis of missing agreement labels

Proposed after dispatch and before seeing any new replies. This does not change the [primary gates](ledger-plan.md). Freeze the following additional diagnostic.

Treat each observed agreement with the next token as a possible two-position step, under the explicit assumption that the transcript and one-step candidate at a given position stay fixed under alternative schedules. Exclude the terminal decision. Let the observed prefix end at the last decision position. Each possible pair is an edge on that path. A scheduled hit occupies two positions, so feasible sets of hits are matchings.

Measure the smallest and largest possible offline maximum matching sizes by treating all unobserved edges as failures or successes. Bound the effect of label availability **on the observed path**, once hiding all declined outcomes and once revealing them. Report width and number of point-identified paths over the 16 original Ledger replies. An accepted pair still hides its second position. Test interval endpoints exhaustively on short paths. Report fixed-price sensitivity, never convert a simulated oracle to measured latency. Also compare prequential Brier scores of all-feedback and offered-only predictions at identical visited positions. Live actions and prices remain fixed for that replay.

Expected failure cases include numerical token drift under different batch shapes, confidence drift, nonstationary price and warm-cache effects. The observed next ID after a decline tells us agreement with a one-position target step. It cannot guarantee the same ID on a different verification path. Check this assumption separately where the same prefix is visited with the same candidate but the other action.
