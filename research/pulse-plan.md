# CPU study · open-ended generation

Decide before seeing any completions. Test whether pricing neural speculation with recent device timings, prefix acceptance and pending draft KV replay helps for new code and customer writing. Use the two prompts in [pulse.py](pulse.py) on Qwen3 14B Q4_K_M and Qwen3 32B Q2_K. Different precision prevents a quality or speed comparison between models. The earlier 32B Q4_K_M edit is separate. Four-vCPU Linux containers, 10 and 14 GiB respectively, zero swap, request eviction of staged checkpoint pages before a full verification read inside the limit, inference offline. Compare within the same job only. The CPU quota and memory ceiling are proxies.

## Frozen gate

One new process per request. Match target, tokenizer, prompt IDs, greedy settings, four threads and CPU build. Unmodified upstream b13171 plain greedy and neural drafts of two and five tokens compete with the earlier PageMoE adaptive and new Pulse. Reverse the order in the second repetition. The two speculative controls use the same Qwen3 0.6B draft weights as PageMoE. No prompt cache or repacking. Include prefill in request time and report setup separately. The file cache is uncontrolled.

A strict speed win requires a complete 128–512 visible token answer, EOS, correct content, exact ID agreement with plain and the faster upstream speculative arm, and less total request time than every upstream arm in both orders. Require identical Pulse outputs across orders. Report the older controller separately. Show speed versus speculation alone as descriptive only, flag different outputs, retain slow or failed cases and report first ID and longest gap. No inference from throughput alone.

Manually review every distinct answer. Code must meet the signature, return, complexity, immutability, two example and format requirements. Inspect syntax and check literal examples with a separate interval oracle. Do not run generated code. Writing must give the requested subject, day, times, impact, recovery, both action paths and address without fabricated details. Treat the requested length as 110–150 whitespace words including the subject. Neither prompt is an edit or a held-out public benchmark. Two orders do not establish generality.

Use model-free timing interventions to check whether the selected depths respond to the hardware. Reconstruct observed decisions and compare telemetry to committed IDs. A timing model is a heuristic, not a latency bound.

## Follow-up after observing the 14B email

Pulse used only two drafting probes on that email. Test the opposite decision order in a separate 14B experiment. Keep the small model current with deferred replay every step. Examine its first candidate, then decide whether to issue it to the verifier. Compare the observed cost ratio of issuing versus withholding one candidate against its top-ten normalized probability with an eight percentage point margin, clipped to [0.55, 0.96]. Start at 0.73. Use an exponential average with weight 1/8.

Reuse both prompts as development work. Use the same host constraints, reverse order, answer and speed gates. Compare screen against clean plain, stock one and stock two, plus Pulse separately. A win requires identical IDs with plain and the fastest stock draft, correct content and faster completion than all upstream arms in both orders. This is exploratory. Do not pool hosts or call it a fresh holdout. Report negative outcomes.
