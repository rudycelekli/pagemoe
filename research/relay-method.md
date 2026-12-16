# Relay · scheduling draft prompt work on a single CPU

[Experiment](relay.md) · [Protocol](relay-plan.md) · [Interventions](relay-components-plan.md) · [Controller](../integrations/llama/relay.h) · [Independent replay](relay_audit.py)

## Question and prior work

Can a single greedy decoder improve time to first output while limiting the interruption caused by preparing its own draft context? The obvious change is to postpone the whole draft prefill. That can move one large delay into the stream. We test whether pacing this work against measured target steps reduces that delay and whether a fixed slice works as well.

Several ingredients have precedents.

| Related work | Connection | Difference under study |
| --- | --- | --- |
| [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) | Breaks prefill into chunks and schedules work alongside decoding. | Relay alternates work within one request. The draft must catch up with a growing committed prefix on the same CPU. |
| [BanditSpec](https://arxiv.org/abs/2505.15141) | Online selection of speculative decoding configurations. | Relay controls prefill progress before a draft proposal exists and uses one-way retirement after catch-up. |
| [MemSpec](https://arxiv.org/abs/2608.10362) | Considers the cost and availability of draft models under edge memory constraints. | Both sets of weights are already open here. The unavailable resource is the draft model's state for the current prefix. |
| [D3D](https://arxiv.org/abs/2611.06425) | Decouples draft work from verification using a trained diffusion drafter. | Relay schedules ordinary autoregressive draft work serially with the target, without a separate accelerator or training. |
| [PageMoE Stripe](stripe.md) | Shares quantized weight unpacking and defers replay during paired verification. | Relay changes when the first draft context is built and whether the decoder keeps proposing. The CPU kernels are shared. |

This comparison identifies a candidate contribution. The literature search is limited and establishes no priority claim. The primary test compares to pinned llama.cpp configurations. These other systems were not benchmarked.

## State and decisions

The target alone processes the prompt. The first output still pays for loading and verifying both sets of weights. Relay measures the first three target-only intervals between draft callbacks and takes their median S in microseconds. These samples are useful work on the actual request. They can also be noisy. There is no auxiliary calibration run.

Let p be the next target input position and k the number of prior positions present in the draft cache. Before the first offer, a backlog d = p − k must be processed in order. Relay reads only committed token IDs from the current prefix. It starts with at most 32 positions. After paying C microseconds for w positions, its next cap is

    16 × clamp(floor(3 S w / (5 C × 16)), 1, 8).

The actual slice never exceeds the current backlog. The factor 3/5 is a frozen heuristic. It assumes the next per-position cost resembles the last one. Tile rounding, fixed costs and paging can break the prediction. A 16-position slice can itself be too expensive. We report observed overruns. No hard pause bound follows from this rule.

When the draft context is ready, propose one token and use the target to verify as in Stripe. Rewind uncommitted KV positions. After each twelve completed paired rounds compare the time spent with S times the number of committed positions. A single block above 120% or two consecutive blocks above 105% retire the drafter. Only the forward decision excludes the already incurred last slice. Verification, prefill and all earlier costs remain in the user's measurement. The policy cannot restore a decision after retirement. The three initial observations may be a poor counterfactual later in the response.

## A finite scheduling problem

A nonterminal slice w reduces d by **w − 1**. The target commits one additional token while the draft is catching up. Starting with a P-position prompt, after three ordinary intervals, d = P + 3. With k slices through the first proposal, the sum of their widths must be P + 3 + k − 1. The extra positions have real cost. The minimum nonterminal width is 16, so a continuing stream must reach the first proposal within at most 1 + floor((P + 2) / 15) slices. If EOS arrives sooner, the request can pay for unfinished work and receive no speculative benefit.

For an offline diagnostic, assume a stationary nonnegative table of positive slice costs c(w), a single-step cost S, a first paired-step cost B and a maximum allowed **step** cost G. Let F(d) be the least cost to complete catch-up and the first paired step. An absent price means that action is unavailable.

    finish = c(d) + B                           if d ≤ 128 and c(d) + B ≤ G
    advance(w) = c(w) + S + F(d − w + 1)       if 16 ≤ w < d, w divisible by 16,
                                                w ≤ 128 and c(w) + S ≤ G
    F(d) = minimum of feasible finish and advance actions, or infinity

Every feasible schedule either closes the backlog now or takes a nonterminal step. Each nonterminal action leaves a strictly smaller positive backlog. Induction over d proves the recurrence, including infeasibility. Evaluating the value needs at most nine choices per backlog. The [reference implementation](relay_bound.py) retains the full chosen schedule for inspection. [Tests](../tests/test_relay.py) compare it against exhaustive enumeration on small inputs, including uneven price tables and infeasible cases.

This is an optimum under the stated model. The online policy uses no future price table. A model step can emit multiple tokens, hide bytes, or end the response. Step budgets and observed gaps need separate measurement. We do not infer the time of an unobserved alternative from these traces.

## Reproducibility and limitations

The [patch](../integrations/llama/install.py) intercepts only the experimental draft path. The [replay](relay_audit.py) reconstructs integer prices, widths, cursor advances, activation, retirement, counts, proposal outcomes and the last incomplete interval. The Python implementation uses recorded scalar observations and does not call the C++ decision function. Synthetic timing interventions exercise both width limits, the strict retirement thresholds, fixed and bulk schedules and persistence. Matching this replay establishes consistency with the recorded inputs. It does not prove a wall-clock reading correct.

Token identity must be tested. Prefill chunk boundaries can change draft arithmetic and proposal paths. Different target batch shapes can also change greedy tokens. We promise no general exactness for new prompts. The server accepts independent text requests only in other modes. Relay v1 is limited to one text request per server and one slot.
