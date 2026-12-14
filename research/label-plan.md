# Does a skipped opportunity teach us anything useful?

Freeze before opening the CodeXGLUE medium **validation** source or reference text for this experiment. Previous PageMoE studies used the test splits. Use the [pinned tree](https://github.com/microsoft/CodeXGLUE/tree/ac74a62802a0dd159b3258c78a2df8ad36cdf2b9/Code-Code/code-refinement/data/medium). Require valid.buggy-fixed.buggy Git blob 63920804021599530a0985dfc80b91bc030855b9 and valid.buggy-fixed.fixed Git blob 5f9520c8c2e2e0e138579fe054560aa53d580467. Exclude exact input lines already in the small or medium test sources, then keep only the first instance of each input. Use the same Java prompt and Qwen tokenizer as corpus.py. Include 128 through 511 reference tokens followed by one terminal marker within the context limit. Count all exclusions. Publish line numbers and scores without code. Public validation examples are not a protected holdout.

Use the eight measured five-width profiles from [the original trial](https://github.com/rudycelekli/pagemoe/actions/runs/49370008514). For each reference sequence, hold the prompt and committed IDs fixed. Each verification step costs that profile’s median at the chosen width. No live timing changes. Charge all rejected positions as part of the call. Omit prefill and setup. Compare four ways to collect evidence with the same proposals, priors, credit limit and cost decision.

1. Update all feasible horizons at every prefix, including skipped positions.
2. Update all feasible horizons at decision positions only.
3. Update just the guesses that were actually issued.
4. Freeze the priors and ignore all evidence.

**Primary contrast** is the paired percentage saving of all-prefix learning against issued-only learning, computed per input and profile, then averaged over profiles within each input, then over inputs. Resample inputs jointly across settings 2,000 times with NumPy default_rng seed 1432. Report the percentile 95% interval. Call a positive result only when the lower endpoint exceeds zero. Report the same result by profile and the count of inputs helped, tied and hurt. Conditional uncertainty only. Shared code structure, public data and selecting these particular VMs restrict interpretation.

Secondary comparisons include the other feedback choices, plain decoding, the best single fixed width per profile by aggregate cost in hindsight (0, 1, 2, 4 or 8 guesses, using the largest available width up to that cap) and an unrestricted shortest-path oracle with the same proposals. Report the cases that get worse. This is a simulation on reference text with measured cost tables. It cannot establish CPU acceleration, correctness of a model, generalization across machines or research priority.
