# Scale switches for browser inference

[Try the lab](https://rudycelekli.github.io/pagemoe/codec.html) · [Frozen tile test](codec-plan.md) · [Kernel](../integrations/codec/lib.rs) · [Browser decoder](../docs/codec-model.mjs)

**Decision.** Keep the 4-bit version as an opt-in experiment. Reject the
2-bit and 3-bit variants for usable SmolLM2 replies. Keep the existing
lossless Ergo path and the original models unchanged. These experiments do
not establish frontier inference in a browser or parity with llama.cpp.

## Spend the same two bytes differently

Eight groups of eight weights share a 16-bit metadata budget. Pair gives
two halves independently optimized 8-bit log scales. Switch gives all 64
weights one 8-bit anchor. The other byte holds eight independent decisions.
Each group can shrink the anchor by a factor of 2^(-9/12). For a fixed
anchor each decision minimizes that group's reconstruction error. Searching
19 nearby anchors needs just 28 group-cost evaluations per group because a
ring buffer recycles the costs from nine ticks earlier. The optimum is local
to the grid. The packed dot product reads each group in place.

The testable contribution is that particular allocation, search and direct
decoder under an equal byte budget. Small-group scaling has precedent in
[VS-Quant](https://arxiv.org/abs/2102.04503). [QTIP](https://arxiv.org/abs/2406.11235)
also studies efficient low-bit representations. Pair is our internal
ablation. We have no priority claim or benchmark against leading PTQ methods.

## Real Amazon Ergo weights

[Hosted run](https://github.com/rudycelekli/pagemoe/actions/runs/49724341325) ·
[Artifact with input hashes and both arms](../results/codec-ergo.json) ·
[Source model and license](https://huggingface.co/Amazon-FMR/Ergo)

| Matrix bits including metadata | Bytes per 64 | Tiles with lower NMSE | Median relative reduction | Conditional cold bytes per token |
| --- | --- | --- | --- | --- |
| 2.25 | 18 | 24/24 | 15.65% | 20.27 GB |
| 3.25 | 26 | 24/24 | 18.77% | 26.77 GB |
| 4.25 | 34 | 24/24 | 20.67% | 33.26 GB |

The 2.25-bit primary endpoint cleared its 20/24 threshold. Each comparison
uses the same inputs and same payload size. NMSE is squared error divided by
source energy. The table takes the median across tiles of one minus Switch
NMSE divided by Pair NMSE. These are the same 24 samples at three widths.
Expert samples are compared against decoded MXFP4, so a 4.25-bit replacement
would introduce error with **zero** storage gain on those tensors. Keep those
originals at that budget.

The last column scales the 59.87 GB [one-position calculation](../pagemoe/__main__.py).
Only attention and shared projections scale from 16 bits. Routed projections
scale from 4.25. The dense first FFN, vocabulary head, gates and miscellaneous
weights stay unchanged. The estimates assume identical routing and ignore
padding, runtime state, reuse and I/O amplification. They are neither RAM
measurements nor observed traffic. Even the smallest format would occupy
roughly 309 GB if applied uniformly to the model card's rounded 1.1 trillion
parameters. This needs more than weight compression.

## Browser fidelity and cost

[Teacher-forced trace](../results/codec-browser.json) · [Free replies](../results/codec-free.json) ·
[Pinned MLX source](https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-8bit/tree/0f0d9b8218915bc34d401e1a340b8c049d300d5e)

| SmolLM2 135M format | Payload MB | Matches / 58 | Reference loss in nats | Warm first ms | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 8-bit | 142.96 | 58 | 0.738 | 1627 | 7.83 |
| 4-bit Pair | 71.51 | 36 | 1.472 | 1393 | 9.19 |
| 4-bit Switch | 71.51 | 39 | 1.341 | 1395 | 9.17 |
| 3-bit Pair | 54.70 | 9 | 6.545 | 1419 | 9.01 |
| 3-bit Switch | 54.70 | 12 | 5.785 | 1430 | 8.93 |
| 2-bit Pair | 37.89 | 0 | 14.054 | 1392 | 9.16 |
| 2-bit Switch | 37.89 | 1 | 13.184 | 1419 | 9.03 |

Chrome 159.0.8154.107 on one Arm64 Mac. Single pass per configuration in
recorded order. Six prompts, up to ten predictions each including EOS.
Chrome's 8-bit greedy tokens and prompt IDs matched the Python decoder.
Each candidate received the 8-bit prefix at each position. Loss is the
mean negative log probability of the 8-bit greedy choice, not corpus
perplexity. The 22-token system prefix is reused after the first prompt.
Warm first prediction time is the median of five requests. Rate is the
median of six within-prompt rates after prediction one. Runs are short,
unrandomized and subject to machine load. Pair was slightly faster at 4 bits.

First request, no prefix reuse, excluding file reads and network, took about
3.79 s for original setup plus prediction and 11.42 s for 4-bit Switch.
The latter includes 8.34 s of verification and conversion. An initial
download transfers 146,553,057 bytes. The 4-bit archive takes 75,035,368
bytes including the tokenizer and eight header bytes. Loading a saved
archive bypasses conversion. Peak RAM was not measured. Source and packed
buffers coexist during conversion. No private prompts, weights or model
uploads are needed by the hosted benchmark. No paid inference API was used.

**Fresh free-response check.** We chose the 4-bit arms after the first
experiment and asked eight different questions with a 24-token cap. Switch
reproduced 3/8 reference token sequences, Pair 1/8. Literal target mentions
were 6/8 original, 5/8 Switch and 4/8 Pair. The regex accepts mentions in
wrong explanations and misses synonyms like warm for hot. Inspect the
actual replies. Switch named Portuguese correctly but failed to identify
Mars or count a triangle's sides. The reference also made mistakes. This
small follow-up is exploratory. It cannot establish general task accuracy.
We exclude follow-up timing from comparisons because other tests overlapped.

## A closer control changed the interpretation

Rouhani et al. described one-bit second-level exponents for pairs of elements
in [With Shared Microexponents, A Little Shifting Goes a Long Way](https://arxiv.org/abs/2302.08007).
That is close prior art. Using one switch bit is not itself a new idea.
To isolate the multiplier, we ran an additional **Half** arm with a
12-tick shift (0.5) instead of nine (about 0.595). All other design choices,
including eight weights per switch, remain ours. This is not a replication
of the paper. The deployed nine-tick Wasm remained byte-identical.

[Half predictions](../results/codec-half.json) · [Half replies](../results/codec-half-free.json)

On the same SmolLM2 prompts, 4-bit Half matched **42/58** choices at
1.225 nats, beating 39/58 for Switch at the same 71.51 MB. It recorded
1,427 ms warm first prediction and 8.86 tokens/s in a separate run.
Of eight independently generated answers, Half matched only one reference
sequence exactly but mentioned seven target terms. Its triangle answer
correctly used the numeral 3 where the original used the word three.
This is a reason to measure task quality separately from exact fidelity.
The examples have already been inspected, so this is neither a new holdout
nor evidence of improved general capability. Half was not run on Ergo.
No advantage for our particular nine-tick multiplier has been established.

## Reproduce

Use Node 22+, Python with the project's text dependencies, Playwright and
local Google Chrome. Fetch the pinned SmolLM2 files using the two links
inside the lab's local files panel. Save both under .cache/smol. The
commands below use the local files. The separate Ergo experiment requires
explicit range downloads as described in the [protocol](codec-plan.md).

```sh
python -m pip install -e '.[text]' playwright
node tests/check_codec.cjs
python -m research.codec_report
python -m research.codec_browser .cache/smol browser.json
python -m research.codec_browser .cache/smol free.json --free
python tools/check_codec.py
# Optional half-scale control with the Rust toolchain in the protocol
sh integrations/codec/build.sh half /tmp/pagemoe-half.wasm
python -m research.codec_browser .cache/smol half.json --alternative /tmp/pagemoe-half.wasm
python -m research.codec_browser .cache/smol half-free.json --free --alternative /tmp/pagemoe-half.wasm
python tools/check_codec.py --key 4-2
```

The browser uses a dedicated module worker, a fixed model layout, verified
source hashes, a bounded 192-token context and greedy decoding. A .pmq
archive contains PMQ1/ followed by the three-character format key, the
pinned tokenizer and the packed model. Both payloads must match known
digests. It contains no conversation. Keep model files local and observe
the source licenses. Serve docs from localhost or HTTPS.

The next comparison should spend a fixed total byte budget on higher
precision for layers whose quantization changes next-token probabilities
most on calibration text. Freeze the allocation before evaluating on a
separate corpus. Compare against strong existing quantizers with identical
storage accounting, peak memory, cold-start time and answer quality.
