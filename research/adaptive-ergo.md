# Eight consecutive Ergo blocks with device calibration

Gradia Labs · PageMoE · Research note

[Interactive lab](https://rudycelekli.github.io/pagemoe/adaptive.html) · [Fixed pilot plan](adaptive-plan.md) · [Transfer plan](transfer-plan.md) · [Measurements](../docs/adaptive-ergo.json)

**Finding.** On a four-position story prefix, reading and verifying adjacent
weight tiles together reduced file calls by 68.3% while keeping the payload
constant. Five-block execution time fell 24.1% in Chrome and 10.8% in Node.
A timing policy picked the fastest fixed combination in both pilot tasks
but calibration usually cost more than it saved. The eight-block experiment
establishes execution and agreement on one input. None of these experiments
generates a response.

## What changed

The [three-block engine](chain.md) now supports 3 through 8 consecutive
blocks. It starts from the token embeddings for a fixed input. The CPU runs
dense block 0, then the shared expert, router and eight selected experts per
position in every routed block. The unquantized residual, attention and
normalization paths carry each computed state forward. Blocks 3 and 7 use
global causal attention without the rotary offsets used at the local blocks.
Each four-position matrix tile handles two output rows together. Both rows
reuse FP32 to FP64 input conversions, and each output keeps its original
column order.

Python reads the [pinned checkpoint](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26)
and computes a separate NumPy forward pass to identify the required experts.
The resulting file only covers that input. Node and Chrome recompute the
gates and route from the embeddings. A missing expert stops execution.
There are no intermediate reference activations or prescribed gates in the
file. This is a substantial restriction on use with arbitrary prompts.

## What the controller learns

[Device policy](../docs/controller.mjs) · [Execution](../docs/chain.mjs) · [Kernel](../integrations/live/adaptive.rs)

* **Dense format.** In block 0 run three disjoint groups of 16 slabs through
  plain and packed BF16, including file reads, hashing, expansion and math.
* **Expert queue.** At the first shared expert demand, use two real input
  positions. Compare two serial scans and a shared scan for each of three
  16-page samples. MXFP4 expert compression stays fixed across these arms.
* For each decision alternate pair order, reject unequal probe outputs,
  and take the median of the three ratios of lower-traffic to higher-traffic
  time. Use the lower-traffic arm unless this exceeds 1.03. The 3% tolerance
  favors lower I/O in close comparisons. Freeze decisions for the remaining
  work. Count the probes and the repeated production calculation in full.
* A timing profile stores the six pairs, runtime tag, schema and input length.
  It stores no activations or token IDs. The CLI checks runtime version,
  platform and architecture. Keep the file local because it cannot detect a
  different computer with the same software and architecture, changes to
  storage, thermal throttling or power mode. Recalibrate after changes.
  Browser profiles last only in the open page and use separate real and
  synthetic slots. Press **Forget timings** to clear the selected one.

The decisions apply to already available layouts. Calibration selects which
version to read. Preparing a dual file stores both dense layouts upfront.
Queueing acts on known prefill requests. No prediction of future decode
tokens or model training is involved.

## Pilot results

[Hosted run](https://github.com/rudycelekli/pagemoe/actions/runs/49882623630) · [Math](../results/adaptive-math.json) · [Spanish](../results/adaptive-spanish.json) · [Compiler](../results/adaptive-compiler.json)

The five-block inputs used four public token IDs apiece. The math job ran on
an AMD EPYC 7763 and the Spanish job on an AMD EPYC 9V74. Both used
Chrome and Node. Each entry is a mean in seconds over two passes with
reversed order. Use comparisons within a column. Prompt and CPU are
confounded across columns.

| Policy | Math Node | Math Chrome | Spanish Node | Spanish Chrome |
| --- | ---: | ---: | ---: | ---: |
| Earlier SIMD queue | 13.464 | 28.269 | 10.588 | 20.237 |
| Packed queue | 13.161 | 27.821 | 10.329 | 20.219 |
| Plain queue | 13.459 | 29.985 | 10.655 | 21.808 |
| Packed serial | 13.828 | 30.888 | 11.156 | 22.525 |
| Plain serial | 14.079 | 32.675 | 11.521 | 24.185 |
| Controller including probes | 13.100 | 28.479 | 10.691 | 20.903 |

**Reject the controller speed hypothesis.** In all eight timed controller
passes the decision was packed BF16 plus queued scans. It made the same
choice as the best fixed arm in each column, added 115–330 ms of probes,
and finished 0.46% earlier in one column and 2.37–3.51% later in the rest.
The small win can reflect run noise. No real switch to a different policy
was demonstrated on these machines. The kernel passed the directional
criterion, cutting mean time 0.09–2.45% against the earlier SIMD queue.
The smallest improvement was only 18 ms. Two repetitions cannot establish
a dependable improvement.

**Eight-block feasibility.** The Intel Xeon 6975P-C job processed four
compiler-prefix positions through two global attention boundaries. The
packed queue needed 197 scans for 224 expert contributions. One pass per
arm gave the following wall times. No speed gate was set for this input.

| Host | Earlier SIMD queue | New packed queue | Controller |
| --- | ---: | ---: | ---: |
| Node | 22.49 s | 21.68 s | 22.47 s |
| Chrome | 29.37 s | 27.76 s | 28.55 s |

## Follow-up on a different prefix

[Hosted transfer run](https://github.com/rudycelekli/pagemoe/actions/runs/49885096084) · [Both inputs and individual trials](../results/adaptive-transfer.json)

The original implementation called the file API and SHA-256 once for every
tile. Adjacent tiles of the same tensor can share one read and one digest.
The new index adds a digest for contiguous groups up to 1 MiB. The reader
checks bounds, ordering and digest before delivering slices to the same
Wasm slots. Individual digests remain available for the controls. The new
path permits a current group and one in flight in JS, plus any copies
made by the browser, crypto API and allocator.

On an AMD EPYC 7763 each runtime separately learned timings from a
three-block Python prefix. The Node profile crossed processes via a JSON
file. The browser harness carried the choices between contexts. On the
five-block story prefix we froze those measurements and ran each arm twice
in reverse order. All three arms requested **6,020,390,600 payload bytes**
per pass. There were no additional probes on the story input.

| Method | File calls | Node | Chrome |
| --- | ---: | ---: | ---: |
| Packed queue, individual verification | 22,279 | 13.38 s | 28.30 s |
| Same queue, grouped verification | 7,070 | 11.94 s | 21.48 s |
| Grouped verification, saved profile | 7,070 | 12.02 s | 21.44 s |

**Accept the grouped-read pilot. Reject an independent speed advantage
for the learned policy.** The combined change to file calls and hashing
reduced elapsed time on both hosts. We cannot separate I/O from hashing or
promise the same gain on cold storage. The saved profile made the same
choices as the grouped control. Its timings were 0.72% slower on Node and
0.15% faster on Chrome. The target differs from the calibration input but
shares weights and the beginning-of-sequence token. This is one public
regression case.

## Verification, cost and limits

The two studies contain **68 passes** across five input and depth combinations.
Each pass used one 2,818,048-byte Wasm allocation under a hard 3 MiB maximum.
The tests compared the ordered expert IDs and SHA-256 of every 8,192-value
FP32 output row after every block within each case. All matched. The largest
per-row relative squared error versus NumPy was below 3.19 × 10⁻¹³, with
matching router IDs. Node and Chrome share the arithmetic implementation.
NumPy is independently evaluated with a tolerance. No identical text,
upstream logits, full-model or physical weak-laptop claim follows.

| Bank | Preparation | Disk including index |
| --- | ---: | ---: |
| Math, 5 blocks | 109.10 s | 9.45 GB |
| Spanish, 5 blocks | 128.81 s | 9.40 GB |
| Compiler, 8 blocks | 217.59 s | 15.32 GB |
| Python calibration, 3 blocks | 178.97 s | 5.91 GB |
| Story target, 5 blocks | 152.87 s | 9.70 GB |

Calibration replay on Python took another 7.29 s in Node and 13.06 s in
Chrome. Standalone target timings omit this one-time work. Trial times
include Wasm instantiation, reads, checks and calculation from the prepared
bank. They exclude launch, module compilation and index loading. Cache state
was uncontrolled. Byte counts measure requested payload, not physical
storage traffic. The Wasm limit excludes JS arrays, temporary file buffers,
Python, browser overhead and OS caching. The two alternative dense layouts
have a significant disk cost.

## Reproduce from the repository root

Use Node 22+ and Python 3.9+. A synthetic self-test runs without weights.

```sh
node tools/chain.mjs --self-test four learn
```

For a real bank allow at least 12 GiB free for five blocks or 18 GiB for
eight, plus RAM for NumPy preparation. These commands download the selected
public checkpoint slices. Choose new filenames. Existing banks and timing
files are never overwritten.

```sh
python -m pip install -e .
python -m research.chain_pack --adaptive --depth 5 --study math --fetch --run math.pmx
node tools/chain.mjs math.pmx learn --save-profile .pagemoe-device.json
node tools/chain.mjs math.pmx reuse --profile .pagemoe-device.json
python -m research.chain_pack --adaptive --depth 8 --study compiler --fetch --run compiler.pmx
```

Use **Local Ergo file** in the [lab](https://rudycelekli.github.io/pagemoe/adaptive.html)
to test either file without uploading it. For a single stored layout omit
`--adaptive` and use the original CLI path. Exact study orders, inputs and
checks live in [chain_trial.py](chain_trial.py). Rebuild the report offline
with `python -m research.adaptive_report`. The pilot used commit
`cd95f74`, and the transfer run used `770c7b0`.

## Research positioning

[LLM in a flash](https://arxiv.org/abs/2312.11514) already bundles weights
to favor larger reads. [MoE-Infinity](https://arxiv.org/abs/2401.14361)
already uses access patterns for expert caching and prefetch. Our narrower
experiment separates verification size from compute tile size, checks
ordered routes through global attention, and measures the cost of learning
which schedule and format to use. We do not establish priority.

The next useful test is whether a device can choose verification size and
dense representation before building the bank. Include single-layout
storage cost and cheap fallback. Freeze a protected set of longer prompts
and run on physical low-memory devices. Compare cold and warm execution,
independent native implementations and actual decode. The current results
support a systems prototype and a negative result about calibration.
