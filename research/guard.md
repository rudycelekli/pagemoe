# Can a speculative policy guarantee a bound on calls?

[Implementation](../pagemoe/guard.py) · [Independent checks](../tests/test_guard.py) · [Replay driver](guarded.py)

Unrestricted transfer regressed on the medium Java split. That result motivated the following guard. The challenge is that a new proposal can leave us partway through a block the baseline would have verified in one call. Merely returning to the baseline at the new position can lose a call.

## A bound for a fixed transcript

Fix a target transcript including its terminal event and a deterministic prefix-only baseline with maximum verification width W. The target checks a linear draft left to right. Each call commits the longest correct prefix plus the correcting token or a bonus on full acceptance, unless terminated first. Both policies start with the same first token and remaining length budget. Baseline replay must reproduce its original proposal function, truncation and context limits.

Run a virtual baseline over the tokens actually committed. A virtual call finishes when we see the first mismatch or the bonus token. Keep the remaining guesses of the current unfinished call. Let B be the number of complete virtual calls and A the number of completed real calls, excluding prefill.

- When A is below B, the next proposal may be arbitrary.
- When A equals B, the next proposal must begin with every remaining guess of the current virtual call. The challenger may append more guesses within the width limit. If no guesses remain, the next verified token will itself finish the virtual call.

**Claim.** At every completed real call, A ≤ B, counting termination as completing the final virtual call. Both counts begin at zero. With a lead, A increases by one and B never decreases. At equality, the retained guesses force verification through at least the next baseline mismatch, bonus or termination. Thus B increases by at least one too. The residual fits because the already matched guesses have consumed the same number of available positions. Induction gives the bound. The special case of termination during prefill costs zero for both.

This proof permits a challenger that is wrong every time. It concerns the number of verifier calls for one transcript. It does not bound total positions, prefix replay cost, memory, energy, user-visible latency or the consequences of changing greedy IDs through floating-point batching. It excludes stochastic sampling, beam search, tree verification, changing widths and an oracle that switches baselines after seeing the answer. A black-box drafter whose counterfactual state cannot be reconstructed cheaply may erase the benefit.

## Prospective test

Freeze before evaluating on the [CodeXGLUE small test split](https://github.com/microsoft/CodeXGLUE/tree/ac74a62802a0dd159b3258c78a2df8ad36cdf2b9/Code-Code/code-refinement/data/small). Keep the earlier Java refinement prompt and width 32. Run every pair. Check the invariant on each transcript and report strict wins, ties, losses and total positions against original PageMoE lookup. One extra call on any row refutes the implementation. Zero violations with no strict wins is safe but unhelpful. Rerun medium only as development evidence. This is a separate split of the same corpus, with possible source overlap. Neither split measures model speed.

## Bounding the work inside calls

The first guard increased total positions on both splits. Add a second constraint after inspecting those outcomes. Permit eight additional verified positions over the entire answer. Both splits are now development evidence for this extension.

Let V count all positions in completed virtual calls, including rejected guesses. Let m count guesses matched in the current incomplete virtual call. Let U be the positions spent by real calls. Maintain U ≤ V + m + 8. For a proposed draft with a shared prefix of length L with the residual, allow at most L + (V + m + 8 − U) guesses. At equality in the call constraint we still require the whole residual. Falling back to it is always feasible.

A call increases V + m by at least L + 1. Either the first mismatch or termination completes the virtual call, paying for all its remaining guesses and bonus, or at least L + 1 additional positions match or complete it. The real call costs one plus its draft length. Thus the same inequality holds after the call. At termination m is zero. This bounds issued verifier positions in the stated linear model. It excludes prefill, backend padding and speculative state reconstruction. The two limits protect different resources.

## Prospective guarded llama.cpp pilot

On a separate 6 GiB, two CPU, no-swap runner, compare the revised guard against upstream lookup 48, lookup 24 with neural fallback, plain decoding and unrestricted transfer. The guard's virtual baseline calls the pinned upstream lookup 48 directly. Test a new long visitor document and reuse the meeting notes for regression. Run both orders with a two-place rotation by task. Apply the same eligibility, exact-answer and parity requirements as the earlier edit study. Require both repetitions to beat both speculative controls for a timing win. Keep every failure. Check the guard inequalities by independent replay on each actual guarded transcript and separately compare measured token IDs. A change in greedy IDs invalidates a direct speed claim.

Run the same long visitor task once per order on the Mac native verifier, against its own original lookup and unrestricted transfer, with the earlier native reader settings. Use the same eligibility rule and test whether it beats native lookup both times. Keep this comparison separate from the hosted GGUF trial.
