# Which Ergo weights can we leave out?

Gradia Labs · PageMoE · CPU and browser systems research

[Interactive router](https://rudycelekli.github.io/pagemoe/union.html) · [Frozen study](union-plan.md) · [Results](../docs/union.json) · [Rebuild the report](union_report.py)

## Two different kinds of reuse

In the fixed-prefix study we prepare the weights for four known tokens.
The native study keeps the original weights available and decides what to
transform as activations arrive. Only the first study runs consecutive
blocks. Neither study generates an answer.

## Consecutive blocks

On the four-token compiler prefix, the specialized file used **8.98 GB
instead of 20.14 GB**. All 16 timed passes through blocks 0–15 agreed
on every route and post-block output bit. The first eight blocks also
matched the [earlier run](adaptive-ergo.md). A second eight-block Spanish
case passed all 16 comparisons and matched its previous five blocks.
The largest per-position relative squared error against NumPy was
4.83 × 10⁻¹³ or less across both cases.

[Hosted measurements](https://github.com/rudycelekli/pagemoe/actions/runs/49893603714) · [Compiler observations](../results/union-compiler.json) · [Spanish observations](../results/union-spanish.json)

| Case | Runtime | Packed reference | Union | Union + pipeline | Union + forecast |
| --- | --- | ---: | ---: | ---: | ---: |
| Compiler · 16 blocks | Chrome | 93.33 s | 29.58 s | **28.62 s** | 28.68 s |
| Compiler · 16 blocks | Node | 51.01 s | 19.97 s | **17.55 s** | 17.60 s |
| Spanish · 8 blocks | Chrome | 33.21 s | **15.52 s** | 15.78 s | 15.74 s |
| Spanish · 8 blocks | Node | 21.73 s | 12.28 s | 12.12 s | **12.05 s** |

**The layout passed. Forecasting failed the speed criterion.** On 16
blocks the new layout alone removed 88.4% of routed expert bytes
(12.61 to 1.46 GB), cutting replay time 68.3% in Chrome and 60.9% in Node.
It kept 152,953 of 1,573,022 connected expert neurons across 405 scans.
The eight-block file shrank from 9.53 to 4.65 GB. The early guess
appeared in the final queue 11/15 and 6/7 times respectively, but
forecasting beat the better nonpredictive alternative in only one of
four comparisons.

Means of two timed passes per arm, with order reversed. Node starts a
fresh process each time. Chrome uses one page. Each pass includes Wasm
instantiation, reading, verification and execution. Launch, compilation
and opening the file index are excluded. File cache state was uncontrolled.
The compiler run used AMD EPYC 9V74 and the Spanish run Intel Xeon 6973P-C.
Depth, input and hardware differ. Use comparisons within a row. Differences
of a few tenths of a percent here are too small to interpret.

Preparation and independent replay took 520.65 s and 224.34 s respectively,
including 24.47 and 11.90 GB of requested source tensors. Both temporary
files coexist during preparation. The Wasm allocation stayed at 2,818,048
bytes under a 3 MiB maximum, excluding JavaScript buffers, Python, OS
caches and runtime memory. Node peak RSS counters in the study mirror
the preparation process peak. Do not interpret them as isolated engine RAM.

### Why the smaller file works

For expert e, let C be the positions assigned to it by the router. For
neuron j the contribution is a column of the down matrix times the square
of the positive part of the up projection. If every position in C has a
nonpositive preactivation for j, the entire contribution is zero. A
single positive caller vetoes deletion. Therefore, for these particular
inputs we can remove the corresponding up row, up scales and down column
as a pair. Preserve the order of the remaining terms, their original
32-neuron scale groups and the original order of expert accumulation.

The [writer](chain_pack.py) uses an independent NumPy pass to propose a
mask. It retains uncertain values down to −0.0001. This threshold is a
heuristic. A second implementation evaluates the ordinary packed file,
including all connected neurons. The writer binds its ordered routes and
SHA-256 digests of the four FP32 rows at every block to the smaller file.
The CLI only publishes the file after a complete bitwise replay check.
The browser and Node check the reference again at every block and stop on
disagreement. An index checksum detects corruption. It cannot authenticate
a file from an untrusted author. Only open files you trust.

The sealed file contains embeddings, weights, scales, routing metadata and
digests. It contains no intermediate output vectors. The runtime recomputes
attention, gates and all selected projections. It does not read saved
routes to choose an expert. Block 0 is dense, every fourth block uses
global attention, and every routed block has eight experts per position
plus the shared branch. Node and Chrome share one Wasm implementation.
NumPy checks ordered routes and numerical agreement independently.
Identical hashes apply to post-block outputs, not every internal operation.

The exact input restriction matters. Preparing the sparse file already
entails full computations and more temporary storage. If the sole goal
is answering the exact same prompt again, caching outputs or prefix
states is an important alternative. These results are useful for replay,
inspection and testing the amount of dispensable data. They do not
establish lower latency on a first request or an advantage over KV reuse.

### What prediction buys

[Partial router](../docs/early-route.mjs) · [Execution](../docs/chain.mjs)

Each position votes for its highest scoring expert among the first 32
of 256 gate rows, including bias. The plurality winner with the lowest
ID wins a single speculative read slot. Only then is the bank consulted.
The scheduler can read at most the first verification group of one
expert ahead of the normal two-group stream. A group holds at most 1 MiB
outside Wasm. The ordinary pipeline starts the next expert's read only
after full routing. Actual computation always waits for the final queue
and verified data. A later hit can occupy the slot while earlier experts
wait. An absent expert costs no extra payload in these prompt-specific
files. This favors forecasting relative to a complete checkpoint.

## New activations on a native CPU

[Protocol](live-union-plan.md) · [Native reader](../pagemoe/union.h) · [Implementation](../pagemoe/pages.py)

Four new public prompts produced 32 expert assignments across 23 distinct
experts at their final positions in the first routed layer. The page
builder sees only weights. Each invocation takes the exact union of
nonzero channels across the current callers. The previous reader copied
those channels and scale rows into staging buffers. The mapped kernel
walks each participating group directly in a transposed file. It preserves
addition order and shares a scale row across lanes. The lookup alternative
precomputes the scaled values of 16 FP4 codes. These three versions agreed
bit for bit. Original direct projection uses a different reduction order,
so that comparison requires relative squared error below 1e-7.

| Host | Staged | Mapped | Mapped + lookup | Direct |
| --- | ---: | ---: | ---: | ---: |
| Xeon 6975P-C | 32.73 ms | 19.85 ms | 21.22 ms | 60.79 ms |
| Xeon Platinum 8573C | 44.34 ms | 27.15 ms | 25.57 ms | 70.69 ms |

Cells sum the 23 per-expert medians over four warm runs. The mapped
version beat staged on every expert in both studies. The table lookup
changed the winner between hosts. The active union covered 28.02 MB of
409.99 MB in stored down weights across experts. This is logical payload,
not physical disk traffic or peak memory.

**Setup reverses the conclusion.** The [first run](https://github.com/rudycelekli/pagemoe/actions/runs/49894435609)
spent 3.17 s building pages. Building and running mapped five times took
3.27 s versus 0.33 s direct. A [follow-up](https://github.com/rudycelekli/pagemoe/actions/runs/49894992211)
transposed nibbles in 32 × 128 tiles. The result matched every original
file byte. Conversion fell from 2.58 to 1.03 s on that host. Including
conversion and five passes, mapped took 1.16 s versus 2.81 s staged and
0.38 s direct. Both comparisons start with in-memory checkpoint arrays.
The file writes include flush without a forced physical sync.

### Converting only when the work can be reused

[Protocol](demand-plan.md) · [Controller](../pagemoe/demand.py)

The [first demand run](https://github.com/rudycelekli/pagemoe/actions/runs/49895993315)
built only the current live rows and their scale groups. A subset hit
reuses the rows with new activation values. Growth rebuilds the union.
Overflow replaces the union with the current set, bypassing retention
when even that set exceeds 4 MiB per expert. This cap excludes original
weights, transient buffers and indices. Experts were tested separately.
The experiment starts from the original arrays in RAM.

Including construction, five repeated final-position batches took
237.68 ms versus 409.19 ms direct. On a separate trace of 112 calls
using all actual positions routed to those 23 experts, only 11 reused
the cached rows. Rebuilding cost 714.56 ms in total versus 309.79 ms
direct. This motivated a controller that waits for a second matching
miss before admission. The fallback reads the original rows with the
same summation order as the mapped path.

[Admission follow-up on AMD EPYC 9V74](https://github.com/rudycelekli/pagemoe/actions/runs/49896869062).
Each time below includes construction, conversion and refills. The two
traces start empty. The 4 MiB cap applies per expert in this experiment.

| Single-threaded down path | Repeated, 115 calls | Changing, 112 calls |
| --- | ---: | ---: |
| Original direct | 457.49 ms | 343.25 ms |
| Tiled and mapped | 614.72 ms | 516.60 ms |
| Eager demand | **184.03 ms** | 604.16 ms |
| Original rows, mapped summation order | 215.93 ms | **169.82 ms** |
| Adaptive admission | 198.20 ms | 178.38 ms |

Admission bypassed conversion 23 times, built 23 times and reused
69 times on the repeated trace. On changing inputs the counts were 106,
2 and 4. Adaptive took 7.7% more time than eager on repeat and 5.0%
more than ordered on changing inputs. It did not win either column.
Ordered, adaptive, eager and mapped agreed bitwise on all 227 calls.
The original direct kernel uses different rounding. Compare it with the
numerical tolerance only. All five arms read in-memory source arrays or
files built from them. This comparison excludes fetching checkpoint shards.
The controller responds to observed channel sets, not benchmark labels.

Raw trials cover [initial mapping](../results/union-live.json),
[tiled preparation](../results/union-tile.json), [eager conversion](../results/union-demand.json)
and [adaptive admission](../results/union-admission.json).

All native results time down projections only, excluding extraction of
hidden states, routing, up projection and the rest of the model. Each
follow-up revisits the same data. No protected holdout, energy measurement,
weak-laptop experiment or statistical significance claim is implied.

## Reproduce

From a checkout with Node 22+, Python 3.9+ and a C compiler, run the
weight-free checks first. Use a new filename for every bank.

```sh
python -m pip install -e '.[text]'
node tests/check_union.mjs
python -m unittest discover -s tests -p '*union*.py'
python -m research.union_report
```

To fetch the public [pinned Ergo weights](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26)
review [Amazon’s license](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md).
Allow 51 GiB of temporary free space for the 16-block command, or 27 GiB
for eight. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1 to reproduce
the runner settings. The smaller file remains after verification.

```sh
python -m research.union_trial --study compiler --fetch --save compiler.pmx
node tools/chain.mjs compiler.pmx joined pipeline forecast
python -m research.union_trial --study spanish --fetch --save spanish.pmx
```

Open the file in the browser lab to compare two schedules locally.
The self-test runs synthetic data only. To reproduce full paired trials,
install Playwright and Chrome and use --record in place of --save with
a new JSON path. See [workflow](../.github/workflows/ergo-union.yml).
For a local MXFP4 checkpoint, try the opt-in mapped cache with
`pagemoe run /path/to/Ergo --native --page-mib 256 --mapped-pages --ids 2 42 123`.
The cache uses tiled construction and mapped reads on hits. The following options operate on original local MXFP4 tensors.

```sh
pagemoe run /path/to/Ergo --ordered-down --ids 2 42 123
pagemoe run /path/to/Ergo --demand-mib 64 --ids 2 42 123
```

Both use the same ordered reduction. Demand mode adds a shared LRU for
transformed rows with the requested total MiB limit, at most 4 MiB per
expert, and an independent history of up to 4,096 channel sets. Source
mappings, transient workspace, history and OS caching are extra. The
integration checks use a small synthetic checkpoint. Real measurements
above time isolated expert operations without model-wide LRU pressure.
The default generation path is unchanged.

## Research position

[LLM in a flash](https://arxiv.org/abs/2312.11514) studies reuse and
row-column bundling. [PowerInfer](https://arxiv.org/abs/2312.12456)
exploits activation locality. [SpecPrefetch](https://arxiv.org/abs/2607.24787)
already separates advisory prediction from authoritative expert routing.
We make no first-invention claim for sparse execution or prefetching.
The testable contribution here is how a union over actual callers can
control storage at two different times, with activation-dependent removal
checked by layer replay and a separate order-preserving execution path
for changing live sets. A strong next experiment would compare against
prefix caching, measure genuinely new input streams on constrained devices
and charge preparation, failed reads, model loading and generation.
