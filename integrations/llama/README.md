# Try the CPU adapter

Use a fresh checkout of PageMoE and a Python 3.12 environment. The build needs a C++17 compiler, CMake, Ninja, curl, tar and shasum. It downloads the pinned llama.cpp source, verifies its SHA-256 and patches a fresh directory. Linux and macOS are the intended platforms. This is an experimental CPU build for Qwen3 text, greedy decoding, one slot and one request per process.

```sh
python -m pip install -e '.[text]'
sh integrations/llama/build.sh .cache-llama
SERVER="$PWD/.cache-llama/src/out/bin/llama-server"
printf '%s\n' 'Return only the revised text. Replace every blue with green. The blue room has blue walls. The door to the blue room is open.' |
  pagemoe gguf --binary "$SERVER" --directory .cache/gguf --mode paced --download
```

Only use a trusted local build. The server runs on a private Unix socket with a per-process key. The CLI reads the prompt from stdin or its positional argument. Use stdin to avoid putting your text in shell history. It sends token IDs locally, streams text to stdout, writes counters to stderr and terminates the process. Avoid treating model output as trusted commands. A result may stop at the token limit. No generated text is evaluated as code.

The first run with `--download` stages verified files from Hugging Face. Omit that option for offline use. Keep at least 3 GB free for the 4B target and tokenizer, plus build and OS space. Neural drafting needs another 639 MB. Allow over 21 GB plus system space for 32B. A file fitting on disk does not imply fast generation. Use `--threads 2` (default) to start, `--tokens 512` or less and keep prompt plus output within 1,536 tokens. Use `--size 32B` only with adequate storage. File verification and downloads happen before setup and request timings. The CLI first-text timer runs from request start to the first nonempty text fragment. Use the research runner for comparable client-side first-token timings.

| Mode | Which weights load | When to try it |
| --- | --- | --- |
| `paced` | Target only | Start with one source token and double after complete acceptance, up to 16. Stop before a chat end marker. |
| `paced4` | Target only | Same policy with a four-token limit for shorter pauses. |
| `metered` | Target only | Limit excess work versus greedy on the same transcript. Used by both paced modes. See the [accounting bound](../../research/metered.md). |
| `guarded` | Target only | Edits with repeated changes. Protects simulated lookup calls and limits added verification positions under the [fixed-transcript assumptions](../../research/guard.md). |
| `lookup8`, `lookup24`, `lookup48` | Target only | Upstream ngram-simple with three-token matches. |
| `align`, `repair` | Target only | Research controls for source alignment and unrestricted substitutions. |
| `adaptive` (default) | Target and draft | Experimental deferred replay and adaptive drafting. Test locally before using for speed. |
| `ngram`, `stock5` | Target and draft | Upstream lookup with draft fallback or up to five neural guesses. |
| `plain` | Target only | Ordinary greedy reference. |

For free-form prose or Python start with `--mode plain`. In this pilot it was faster than adaptive drafting and some greedy token sequences differed.

The guard targets upstream lookup 48 in this adapter. In the native runtime, use `pagemoe ask qwen3-4b --directory .cache/qwen3-4b --adaptive --window-mib 8 --tile 32 --guarded-repair --tokens 512 'Your edit request'` with an existing native checkpoint. Replace `--directory .cache/qwen3-4b` with `--cache .cache` to allow the native checkpoint download. The native reference is PageMoE lookup. Its MLX-format files are separate from GGUF. The weight buffer does not include activations, KV or OS cache.

For native decoding replace `--guarded-repair` with `--metered` or `--paced`. The GGUF CLI prints the first text time, maximum gap between nonempty text fragments and total request time in seconds. For complete metered or paced outputs it checks the trace and reports verifier calls, positions, calls saved and the maximum excess work score. A capped response has no work certificate. Neither speed nor output equality is guaranteed.

## Compare on your own computer

From the project root, after installing the text extra, use a **new** directory for a paired build. This makes two separate executables from the same upstream source. The following example reuses the verified 4B files staged above. The comparison needs no network after preparation. It uses a temporary private Unix socket and writes a new local JSON Lines file. It never uploads measurements.

```sh
sh integrations/llama/build.sh .cache-llama-pair --pair
python -m research.replicate .cache/gguf .cache-llama-pair --task river --threads 1 --out river.jsonl
```

Choose `river`, `train`, `fair` or `visit`. Each benchmark runs 12 full replies, so allow several minutes. It compares paced and paced4 with unmodified plain greedy and three lookup widths in forward and reverse order. The terminal shows completion time, first ID, longest inter-ID gap and answer check. A true result requires the exact edit, EOS, 128–512 visible IDs, matching IDs with plain and the fastest lookup and a lower request time than every upstream control in both orders. Paced4 also needs gaps under 500 ms and shorter than paced in both orders.

The file contains machine and binary details, requests as token IDs, response text, token timings, work traces and the final verdict. A partial file without a final RESULT is incomplete. These built-in edits are public. Review any file before sharing it. Use `pagemoe gguf` for personal prompts.
