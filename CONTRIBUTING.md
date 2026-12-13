# Work on PageMoE

Use synthetic weights for automated tests. Do not check in model tensors, hidden states, credentials, private prompts or signed download URLs. A useful benchmark report includes the model revision, input IDs for public examples, hardware, runtime versions, cache state, all trials, and failures.

## Local checks

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
pagemoe plan
```

The tests require no network after installation. To repeat the independent tiny model comparison in a Python 3.12 environment, allow about 50 MB for checkpoint data plus the optional PyTorch and Transformers dependencies.

```sh
python -m pip install '.[reference]'
pagemoe tiny --dir .cache/tiny
python -m pagemoe.parity .cache/tiny
```

The eager Transformers path recomputes the whole prefix with caching disabled. The candidate uses its own incremental state. Compare all final-position logits at every step with absolute tolerance 2e-5, and require matching greedy IDs. Three prompts include a single token and a sequence beyond the tiny local window. These tests cover the random architecture fixture. The large-model test requires a separate explicit fetch, documented in the README.

## Change gates

- Storage changes must cover out-of-bounds rows, invalid offsets and short responses.
- Projection changes must preserve zero, dense and mixed batches, sign, scales, row order and evictions. Include a deliberately broken candidate that fails the comparison.
- Report first-use writes and read counts alongside timing. Compare unoptimized and optimized paths on identical data. Keep the dense fallback available.
- Model support requires an independent reference and at least one generated sequence. Identify external runtimes separately from native support.

For the next experiment, capture a public routed-expert reuse trace across deeper layers. Keep proposed scheduling changes separate from the parity evaluator. Open a GitHub issue with the exact reproduction command and a minimal sanitized example.
