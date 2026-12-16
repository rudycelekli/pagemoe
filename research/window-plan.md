# Exact expert execution from browser storage · protocol 1

Freeze before hosted collection. Development used layer 1 expert 40. Use the
[paired study](paired-plan.md) weight revision and reference. Skip any claim
of end-to-end generation or physical cold disk performance.

* Primary panel uses layers 4, 8, …, 60 and experts 27 and 154, totalling
  30 new expert pairs. Each worker runs four successive, different FP32 inputs
  drawn once with NumPy default_rng(58217), shape (4,8192), standard normal.
* Regression panel uses the same three [public prompts](compact-plan.md)
  through their first routed layer and runs all eight final-position experts
  independently. Reopen for each call. Record actual input hashes, including
  repeats. Report sensitivity excluding expert 40.
* Prepare both verified layouts in the same private origin filesystem per
  case. Record conversion and full preparation including hashes and writes.
  This offline preparation may hold full weights. Reopen those files directly
  from a new worker for each method. Source pages are likely in OS caches.
* Measure eight methods in cyclic order by case, then reverse. Raw and
  late-scale raw each read the full layout, rawSmall uses late-scale streaming.
  Paired reads the entire compact layout. Progressive loads it in four-group
  blocks and keeps them all. Serial uses one read slot. Windowed uses two to
  overlap SHA-256 and computation. Hybrid uses the same logic with more space.
  Set the Wasm limit to 40 MiB for full loads, 3 MiB for rawSmall, serial and
  windowed, and 16 MiB for hybrid. Reserve 768 KiB for module overhead in the
  planner. Keep as many leading blocks as fit alongside the two slots. Serial
  keeps the same prefix for a clean overlap comparison. Record allocated
  linear memory and actual bytes returned per call.
* Time worker creation through first output delivery, and through last output
  delivery, on the main thread. Include script and module startup, file open,
  integrity checks, reads, computation, and transfer. The last output includes
  closing the file. Exclude later reference checks and worker termination.
  Every coordinate must match the JS reference via Object.is on every pass.
* Primary gate on the fresh panel requires exact outputs and the windowed arm
  under its cap with lower first-output sum than **each** of the three raw
  arms. Use per-case medians of the two orders. Also report the prepacked
  paired control, wins, paired ratios, nearest-rank p95, four-call totals,
  preparation costs and losses. Compare progressive vs paired and windowed
  vs serial separately. Do not select a different primary after observing data.

### Implementation correction

[Run 49825028438](https://github.com/rudycelekli/pagemoe/actions/runs/49825028438)
aborted both jobs on the allocation check. No timing artifacts were returned.
Reproduced locally with fourteen 1,114,112-byte slots taking 16.125 MiB
under a 16 MiB cap. Reserve the allocator space in one growth before assigning
slots. Keep this protocol, including all cases and caps, unchanged for rerun.
