# CPU experiment · protect ordinary decoding

Freeze the controller, labels and evaluation before the runs. One new train notice, the prior long visitor guide and two previously weak prompts (memory explanation and Python). One public 4B Q4_K_M model, two threads, two CPU quota, 6 GiB, zero swap. Each order uses new greedy processes without prompt caching, warmup or repacking. Compare PageMoE metered and the earlier guarded lookup to clean upstream b13171 plain, ngram-simple 8, and either lookup plus neural fallback (edits) or neural draft 2 (open-ended). Compile the clean static CPU executable first, then patch and relink the same source tree. Emit both digests.

For each task require both orders to return 128–512 visible IDs, EOS and exact token parity between the candidate, plain and the fastest upstream speculative control for a timing win. Require the requested answer too. Check both exact edits after trimming outer whitespace, review prose including the 190-word constraint and statically review code including examples. Do not execute generated code. The primary comparison is total request time against the fastest upstream choice including plain on each repetition. Also report the best speculative comparison and guarded separately. Keep differing outputs and failed tasks. Examine first token, longest gap and work counters. Treat the VM as a CPU and RAM proxy only.

Use a single policy for every input. Require a unique source alignment scoring at least eight. Limit guesses to 16 and to remaining work credit. Charge one unit for each verifier call and two for each verifier position. Allow at most eight extra units over greedy on the same committed prefix at every block boundary, including termination. Report rejected guesses, calls and positions separately. No latency guarantee follows. Independently replay the decisions and refuse a certificate on missing or inconsistent evidence.

Use the untouched JFLEG test split (keisks/jfleg, ee06ff806a208aba815ac45313f4e750a48330a5) and all four references per source as a separate simulation. Feed only the source to the proposer and reveal reference IDs through verification. Compare work against greedy, native guarded lookup and the same alignment rule without a budget. Report all pairs including short examples, total costs, violations and abstentions. No performance claims from replay.

## Native pilot

Use the cached native Qwen3 4B on the M4 Pro with an 8 MiB weight window, 32-token tile and adaptive readers. Test the train notice with plain, metered and guarded, and Python with metered and plain. Reverse both sequences on round two. Require EOS, 128–512 visible tokens, exact parity with plain and a correct answer before counting a speed win in both orders. Reconstruct the native greedy transcript with a terminal prediction since this backend omits EOS. The Mac has no enforced CPU or RAM ceiling.

## Follow-up after observing JFLEG test results

Test is now development data. Clipping proposals at the first end marker reduced overrun. Among initial widths 1, 2 and 3 followed by doubling after a full block and resetting on rejection, width 1 had the lowest simulated cost. Freeze that rule as paced before opening the JFLEG dev texts. Use all dev sentences and four references under the same replay contract. Report whether total proxy work is lower than greedy on that separate split and count individual losses. Do not treat the four alternative references as independent samples.

Use a separate network-disabled container with one CPU quota, one thread, 4 GiB RAM and zero swap. Keep preparation outside that ceiling. Test the new river edit and the earlier Python request. Compare paced and original metered against clean upstream plain and lookup 8. Require the same EOS, length, parity, timing and correctness gates. Do not claim speed against neural drafts on this host. Include all failures.

## One CPU replication after the first river result

The original file cache may be charged outside the measured group. Write a fresh copy inside an offline container with the same 4 GiB ceiling. Rerun the river edit and add a new letter with three substitution pairs. Compare the unchanged paced policy against clean upstream lookup with 8, 24 and 48 token limits and plain. Require the same exact answer, EOS, 128–512 visible IDs, matching IDs with plain and the fastest speculative control and lowest full request time among those controls in both orders. Include all rows. No comparison across machines.

Also test paced with maximum width four. A secondary success requires the same correctness, parity and speed gates plus a longest gap under half a second and shorter than ordinary paced in both orders. Keep the first token separate. This is an exploratory latency target, with no theorem about wall time.

## Local benchmark command under 3 GiB

Repeat the train edit with the new local replication command in a network-disabled 3 GiB, single-CPU, zero-swap container, after writing fresh weights inside it. Use the same six modes, two orders and primary and secondary gates as the one CPU replication. This also checks the CLI's Unix socket path instead of TCP loopback. Do not compare request times across hosts.
