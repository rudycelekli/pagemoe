# Depth transfer check · pre-run decisions

The two eight-token development answers are already known. [Draft-only replay](../docs/teacher.json) predicts two post-prefill target scans at cap five and one at cap six for each answer. Hypothesis A passes only if both transitions are observed and all emitted IDs match across depths. Timing is secondary and is reported even if slower.

The single unseen transfer prompt is “Name a drawback of storing model weights on a disk. Answer in one sentence.” Hypothesis B passes only if six guesses use fewer target scans **and** less total generation time than five on this new prompt, with eight identical emitted IDs. A tie fails. A crash or short answer is inconclusive. Do not replace the prompt. This test concerns an eight-token prefix, not the utility of the truncated answer.

Run the transfer pair first, six then five. Run Python five then six and counting six then five. Fresh process per mode. Use the same automatic reader policy, 4096 MiB residency cap, fixed drafts, no prefill proposals. No claim about a general speedup, statistical significance or the adaptive policy follows from this check. Once measured, transfer becomes development data.
