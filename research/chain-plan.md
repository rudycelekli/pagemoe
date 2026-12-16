# Three consecutive Ergo blocks · fixed pilot

Start at the pinned MXFP4 token embeddings. Run blocks 0 through 2 including
attention, dense, shared and routed feed-forward branches and residuals.
Use five-token prefixes of the public repeat and seed examples from Fleet.
These are development data. The second routed layer is new. Save no
checkpoint values or activations in the repository. Build the bank on demand
using independent NumPy routes. The runner must compute routes itself and
stop on an unavailable expert. Do not supply intermediate states to it.

Require identical per-layer FP32 hashes and top-eight IDs across all layouts,
orders and runtimes on the same bank, agreement with independent NumPy IDs
and relative squared error below 1e-7 per output row per layer. Require a
single Wasm instance under 3 MiB for an entire run. Separately report setup,
bank bytes, JS activation storage and host cost. This is a prefix test.

In Chrome and Node compare raw MXFP4 with one position per expert scan,
raw with queues of up to four, earlier compact with queues, new shared
scale palette with queues, and shared palette with compressed BF16. Dense
matrices always process four positions at a time or fewer, sharing each
read. Also time the final format with one position per expert scan.
Reverse order on pass two. Use arithmetic means of both times. Require
fewer requested bytes and less time on both prompts and hosts against
queued compact to promote for speed. Separately assess storage, including
metadata, and the cost of sharing a palette versus one per expert. Keep
negative results. No inference about generation, priority or weak laptops.
