# Try the CPU adapter

Use a fresh checkout of PageMoE and a Python 3.12 environment. The build needs a C++17 compiler, CMake, Ninja, curl, tar and shasum. It downloads the pinned llama.cpp source, verifies its SHA-256 and patches a fresh directory. Linux and macOS are the intended platforms. This is an experimental CPU build for Qwen3 text, greedy decoding, one slot and one request per process.

```sh
python -m pip install -e '.[text]'
sh integrations/llama/build.sh .cache-llama
SERVER="$PWD/.cache-llama/src/out/bin/llama-server"
printf '%s\n' 'Return only the revised text. Replace every blue with green. The blue room has blue walls. The door to the blue room is open.' |
  pagemoe gguf --binary "$SERVER" --directory .cache/gguf --mode guarded --download
```

Only use a trusted local build. The server runs on a private Unix socket with a per-process key. The CLI reads the prompt from stdin or its positional argument. Use stdin to avoid putting your text in shell history. It sends token IDs locally, streams text to stdout, writes counters to stderr and terminates the process. Avoid treating model output as trusted commands. A result may stop at the token limit. No generated text is evaluated as code.

The first run with `--download` stages verified files from Hugging Face. Omit that option for offline use. Keep at least 3 GB free for the 4B target and tokenizer, plus build and OS space. Neural drafting needs another 639 MB. Allow over 21 GB plus system space for 32B. A file fitting on disk does not imply fast generation. Use `--threads 2` (default) to start, `--tokens 512` or less and keep prompt plus output within 1,536 tokens. Use `--size 32B` only with adequate storage. File verification and downloads happen before setup and request timings. The CLI first-text timer runs from request start to the first nonempty text fragment. Use the research runner for comparable client-side first-token timings.

| Mode | Which weights load | When to try it |
| --- | --- | --- |
| `guarded` | Target only | Edits with repeated changes. Protects simulated lookup calls and limits added verification positions under the [fixed-transcript assumptions](../../research/guard.md). |
| `lookup24`, `lookup48` | Target only | Upstream ngram-simple with three-token matches. |
| `align`, `repair` | Target only | Research controls for source alignment and unrestricted substitutions. |
| `adaptive` (default) | Target and draft | Experimental deferred replay and adaptive drafting. Test locally before using for speed. |
| `ngram`, `stock5` | Target and draft | Upstream lookup with draft fallback or up to five neural guesses. |
| `plain` | Target only | Ordinary greedy reference. |

For free-form prose or Python start with `--mode plain`. In this pilot it was faster than adaptive drafting and some greedy token sequences differed.

The guard targets upstream lookup 48 in this adapter. In the native runtime, use `pagemoe ask qwen3-4b --directory .cache/qwen3-4b --adaptive --window-mib 8 --tile 32 --guarded-repair --tokens 512 'Your edit request'` with an existing native checkpoint. Replace `--directory .cache/qwen3-4b` with `--cache .cache` to allow the native checkpoint download. The native reference is PageMoE lookup. Its MLX-format files are separate from GGUF. The weight buffer does not include activations, KV or OS cache.
