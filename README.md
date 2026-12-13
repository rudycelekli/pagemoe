# PageMoE

**Read the active channels inside a routed expert.** An experimental CPU runtime for Amazon Ergo with a reproducible test on real MXFP4 weights.

[Experiment](docs/research.md) · [Raw results](results/ergo.json) · [Interactive report](docs/experiment.html) · [Contributing](CONTRIBUTING.md)

Ergo picks eight experts per sparse layer. Inside those experts, its squared ReLU sets many activations to exactly zero. What if the SSD could skip their weights too?

PageMoE transposes the packed 4-bit codes so that each channel becomes one 4 KiB row. It keeps the original power-of-two scales. The CPU computes the up projection, then asks for the down rows with nonzero activations. No trained predictor, additional quantization, or activation threshold is required.

## A real slice of a trillion-parameter model

One 15-token input, last position, first sparse layer, all eight routed experts. **637 / 32,768** channels were nonzero in this run. Lower bars mean fewer bytes requested from files.

```text
Down projections                         Read MiB     Requests
Original     ████████████████████████████   136.00          16
Paged        ██                              10.49         628

Up + down                                Read MiB
Original     ████████████████████████████   272.00
Paged        ███████████████                146.49
```

**92.3% fewer down-projection bytes, 46.1% fewer across both projections** after packing. Maximum absolute difference after expert normalization was 5.73 × 10⁻⁶ or less against our dense NumPy path. Floating-point sums can differ in order.

The first admission costs an extra 136 MiB of writes for this group. Small reads can amplify physical I/O. The figures above exclude attention, shared experts, the output head, OS read-ahead and cache misses. **Full-size Ergo generation and an end-to-end speedup remain unverified.** [See the method, prior art and limitations](docs/research.md).

## Run it in a minute

Use Python 3.12 for the tested reference environment. The runtime needs NumPy. No GPU, model service, or API key is required for the native commands.

```sh
git clone https://github.com/rudycelekli/pagemoe.git
cd pagemoe
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
pagemoe plan --context 4096
pagemoe tiny
```

`plan` runs offline. `tiny` downloads a [pinned random Ergo checkpoint](https://huggingface.co/trl-internal-testing/tiny-ErgoForCausalLM/tree/4d10385596046c3828024ea8a1e79352278f97d5) (~50 MB), checks SHA-256 and generates six token IDs. Expect `[192220, 159733, 157013, 39768, 4986, 160121]`. The random model tests the architecture and produces meaningless text.

### Reproduce the full-size expert experiment

Read the [Amazon model terms](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md) before fetching any Amazon weights. The command makes explicit HTTPS range requests for a fixed public input, about 1.98 GB of successful payloads plus retries. Allow temporary space for at least two 17 MiB files and normal system headroom. No full checkpoint download.

```sh
VECLIB_MAXIMUM_THREADS=4 python -m pagemoe.probe --fetch --journal rows.jsonl > run.json
```

The journal path must be new. For a shorter run add `--experts 1`. The prefix cost stays the same. Download the repository and open [docs/experiment.html](docs/experiment.html) locally to explore the recorded measurements offline.

### Use your own Ergo checkpoint

```sh
pagemoe run /models/Ergo --ids 2 42 123 --tokens 1
python -m pip install '.[text]'
pagemoe run /models/Ergo --prompt 'The first prime number is' --tokens 4 --page-mib 512
```

Experimental raw continuation only. Point at a trusted local Amazon-format directory with config, safetensors, shard index if split, and tokenizer for text. The text path prepends BOS without the chat template. The CPU reference uses FP32 arithmetic and KV state. A complete MXFP4 release needs about 626 GB on disk. Expect slow execution. No auto-download, GPU kernels or optimized serving.

Paging is off by default. `--page-mib` reserves a maximum temporary disk budget. Each down matrix costs 17 MiB. The session writes up to two cache fills, then retains existing entries. The example demonstrates the interface. A 512 MiB cache can hold only 30 such matrices and may see no useful hits. The first miss computes densely. Only subsequent hits can skip rows.

### Try another local model

```sh
pagemoe ollama qwen3:4b-instruct-2507-q4_K_M 'What is 19 times 23? Reply only with the integer.' --tokens 12
```

This separate adapter needs a local Ollama daemon on port 11434 and an installed GGUF tag. It never pulls a model. We [tested Qwen3 4B](results/qwen.json). Ollama handles the computation. Native Qwen, GLM, DeepSeek and Kimi remain future work. Their representative SiLU architectures need a different optimization.

## Verification

| Check | Evidence |
| --- | --- |
| Native tiny Ergo vs Transformers | [18/18 greedy IDs](results/parity.json) across three prompts, maximum logit error below 4.2 × 10⁻⁸ |
| Local sharded MXFP4 | [Synthetic integration test](tests/test_integration.py) compares cached decode with full recomputation |
| Amazon MXFP4 vs BF16 | [Sampled layout check](results/ergo.json) for both matrices of eight experts |
| Full Amazon checkpoint | No end-to-end token or throughput result |

The [MIT license](LICENSE) covers this project's code. No weights are bundled. Model licenses apply separately. Independent research project, unaffiliated with Amazon.
