# Inside an Ergo expert

Research snapshot, 13 December 2026 · Apple M4 Pro · 24 GiB unified memory

## Decision

Keep the original routing. Exploit measured zeros inside a selected expert. Use a bounded, removable layout so an experiment can start with a few matrices. Keep the dense path as the baseline and fallback. The narrow contribution is a CPU implementation and a reproducible **channel-level measurement on the original Amazon MXFP4 format**. We make no priority claim.

## What Amazon shipped

[Amazon](https://aws.amazon.com/products/ergo/) describes a text model for coding and long agent tasks. Its [model card](https://huggingface.co/Amazon-FMR/Ergo) lists roughly 1.1 trillion total parameters, 55 billion active, a million-token context, up to 128K output, fixed reasoning effort and three checkpoint sizes. MXFP4 is about 626 GB, MXFP8 1.17 TB, and BF16 2.22 TB. Amazon reports 74.2% on DeepSWE and over 400 output tokens/s on Bedrock. These are vendor measurements under other conditions. Check the [weights license and acceptable use terms](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md) separately, particularly for redistribution and model-as-a-service offerings.

The [pinned configuration](https://huggingface.co/Amazon-FMR/Ergo/blob/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/config.json), [Transformers model](https://huggingface.co/docs/transformers/model_doc/ergo) and [code](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/ergo/modeling_ergo.py) explain why a generic sparse loader is insufficient.

- There are 64 blocks. The first is dense. The other 63 each run a shared expert and 8 of 256 routed experts. Sigmoid scores plus correction bias choose the experts. The uncorrected scores set the mixture weights, renormalized and scaled by √8.
- Queries have 64 heads, keys and values have eight, each 128 wide. Every fourth layer uses full attention without positional rotation. Other layers rotate adjacent pairs and attend over a 512-token window. Q/K normalization, gated residuals and per-expert output RMSNorm affect parity.
- The [tensor index](https://huggingface.co/Amazon-FMR/Ergo/blob/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/model.safetensors.index.json) totals 625,993,710,592 bytes. Each routed matrix contains 8192 × 4096 codes at four bits plus one byte per 32 codes. That is 17 MiB per matrix, 34 MiB per pair. The 504 routed calls per position would read **16.73 GiB** for the pairs alone without reuse. At a hypothetical sustained 5 GiB/s this component would take 3.35 seconds per token before compute or other traffic.
- With ideal window eviction, FP32 KV payload is 704 MiB at 4,096 tokens and 128.1875 GiB at 1,048,576. BF16 halves it. The CLI estimates persistent tensor bytes only. Python allocations, old and new KV copies, prefill and scratch space increase peak usage. A checkpoint fitting on disk says little about usable context.

For serving today, see [vLLM's recipe](https://recipes.vllm.ai/Amazon-FMR/Ergo), [SGLang](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo) and the [merged llama.cpp implementation](https://github.com/ggml-org/llama.cpp/pull/33485). For a BF16 reference, use Transformers. The [NVIDIA guide](https://docs.nvidia.com/nemo/automodel/nightly/model-coverage/large-language-models/amazon/ergo) describes the packed expert format. PageMoE provides a small testable CPU path for studying traffic.

## Four reference projects

These are source observations at pinned revisions. We did not reproduce their performance claims.

| Project and inspected code | What to borrow conceptually | What to test here |
| --- | --- | --- |
| [kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c/blob/b26ee8231bfa4390545ef2aec3576fd834b92ba7/tools/sim_cache.py) | A portable C implementation and trace replay with LRU, pinned and offline-optimal policies | Measure the reuse ceiling before engineering a replacement policy. Its 8.24 GB headline refers to resident memory under a specific setup. Storage and time matter too. |
| [Colibri](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/expert_store.h) | Layer and expert keys separate compute from placement across GPU, host and storage | Add sub-expert reads behind the same logical identity. |
| [Magnitude](https://github.com/magnitudedev/magnitude/blob/c0470067a9e6e1588ce1629a2a4f7bb462fb3a7e/inference/engine/cost-model/src/expert_lines.rs) | Prices misses with measured CPU, link and transfer paths | Decide between contiguous reads and scattered rows with device measurements. |
| [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge/blob/9d245d5407ed73d8616636af795c7f61689d807a/core/include/bmoe/expert_layout.h) | Derives streamed expert layout from tensor metadata around llama.cpp | Require evidence of layout and activation semantics before enabling a shortcut. |

[LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language) already explores neuron-level flash access, bundling and reuse. [PowerInfer](https://arxiv.org/abs/2312.12456) exploits activation locality and predictors. [Turbo Sparse](https://arxiv.org/abs/2406.05955) studies training for sparse activations. [FLARE packages for Ergo](https://huggingface.co/ebfio/Ergo-Parallax-FLARE) also describe GPU sparse compaction. Skipping zeros alone is established prior art.

## Experiment 01 · one position, eight experts

[Raw measurements](../results/ergo.json) and [runnable probe](../pagemoe/probe.py). We used BOS and token IDs for “A compiler reads the same file twice. Why?” followed by a newline and “The answer is”. The exact IDs define the test. The public probe reads pinned ranges, evaluates embeddings, the complete dense block and layer 1 attention, then computes the first router. It uses FP32 math over stored weights, with no claim that production BF16 rounding selects identical routes.

For the final position we included **every** selected expert. We exercised both projections and compared the normalized expert output. We did not run the shared branch or the remaining layers in this probe. The successful payload totaled 1,975,028,776 bytes including sample checks. Temporary weight files are discarded. The SHA-256 fields cover the ordered expert-probe range payloads, excluding the prefix, and are fingerprints rather than independent attestations.

1. For each expert, compare the first eight input channels of both unpacked projections with [BF16](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/173c7520f36aca27fd694aeb5835c42b1a182827). The lowest cosine was 0.9844. Reversing nibble order is the negative control. This checks layout on a sample.
2. Compute the entire up projection and square its positive part. Take the union of exact nonzeros over the rows being evaluated. The timings use the last row alone. Union counts over earlier visits are diagnostic.
3. Repack down codes once from output-major to channel-major. Two output codes share a byte. Keep scales transposed by original 32-channel group. Read the full 1 MiB scale table per active expert and only the necessary 4 KiB rows. No values are requantized. Packing took a combined 918 ms in this run.
4. Compare original, exact rows and rows joined over gaps of up to two inactive channels. Rotate order after a warm-up, collect five timings per expert, include file reads and projection, exclude normalization, packing and network. Use absolute tolerance 2e-4 and relative tolerance 2e-5 after RMSNorm. FP32 order differs. See [negative and boundary tests](../tests/test_pagemoe.py).

| Warm down path | Logical MiB | Read calls | Median of expert median times |
| --- | ---: | ---: | ---: |
| Original packed, dense NumPy | 136.00 | 16 | 219.55 ms |
| Active rows | 10.49 | 628 | 9.87 ms |
| Join gaps ≤ 2 | 10.62 | 604 | 9.94 ms |

**Accept for this case** the reduction in requested bytes within the error bound. **Inconclusive** for sustained latency, cold flash, quality and other layers. The gap policy traded extra bytes for 24 fewer calls with no clear timing advantage. Original and paged paths use different matrix shapes and dequantization workloads. Files were warm and this Mac was busy. A NumPy timing ratio cannot predict speed versus optimized kernels. Hardware page size was 16 KiB. Grouping adjacent channels on those boundaries projects 17.59 MiB including scales, before read-ahead. Physical I/O was unmeasured.

A first admission reads 272 MiB for both projections and writes another 136 MiB. Each full warm reuse saves about 125.51 MiB in this sample. At equal cost per byte, the write investment takes two such reuses to repay. A write cap limits damage if experts churn. The probe initially stopped when temporary space ran out. We removed our test download, reused the computed prefix and repeated all eight experts with a journal. Only the completed sweep is reported.

## What would justify a faster engine?

Freeze disjoint prompts and layer samples before tuning. Measure dense and sparse paths on the same CPU with native kernels, including cold reads, write amplification, p50/p95 latency, peak memory and energy. Compare sustained decode and generated IDs with an independent serving engine. Publish losses and misses as well as wins. The current sample is development data. No protected holdout or task-quality evaluation has run.

For [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json), [GLM-4.5](https://huggingface.co/zai-org/GLM-4.5/blob/main/config.json), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) and [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json), the configurations name SiLU. They do not promise comparable exact zeros. Start with Qwen and test grouping independent requests by layer and selected expert so a cold weight read serves multiple tokens. Preserve each sequence's causal state and compare greedy outputs against ungrouped execution. Add model-specific routing, attention, tokenizer and quantization parity before advertising support.
