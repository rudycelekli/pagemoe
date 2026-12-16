# Shared expert bank · queue follow-up

The [initial comparison](fleet-plan.md) passed the total-time test but lost on
first vector delivery. Grouped prediction missed the separate learning test.
Preserve those records. Use the same measurement boundaries, four slots, one
worker and 3 MiB Wasm limit, including checks against JavaScript and NumPy.

Freeze before testing two new sequences, using all positions including BOS and
the same tokenizer. “Write a Python function that returns the first repeated
character in a string, or None if every character is unique.” (repeat, 23).
“At dawn, the botanist opened a letter from her future self. It contained a
map and one small seed.” (seed, 24). No additional timing exclusions.

1. Repeat Token, Group and Predict on both prompts. Rotate starting order
   across prompts and reverse each order in pass two.
2. Queue buckets up to 24 **already routed prefill positions** by expert.
   Reassign the four lanes at each expert, splitting demand above four. One
   partial mixture per position lives in JS. This trades additional JS memory
   for fewer scans and waits until the whole batch has completed.
3. Eager sends just the first position, delivers it and queues the remainder.
   Guided uses the same split plus learned retention and prefetch, inviting a
   prediction only when the same expert has more jobs queued. It can still
   guess incorrectly. Do not apply known-prompt scheduling to unseen decode.
4. Primary comparison is Eager vs both grouped controls. Require all outputs
   exact and earlier first delivery, lower total time and fewer bytes than
   each on each new prompt. Also report Eager vs Token on both latencies,
   Queue throughput, and Guided vs Eager including every loss. Credit the
   learned variant only if it improves both total time and bytes over Eager
   on each prompt. No claim about generated text.
