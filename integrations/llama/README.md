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

## Check your machine first

```sh
pagemoe gguf-fit --directory .cache/gguf
pagemoe gguf-fit --directory .cache/gguf --json
```

The offline check uses available memory, the Linux cgroup quota when present, file sizes in the selected cache and free disk. It estimates a 768 MiB margin for the target plus 256 MiB when adding a draft. These are estimates for a 1,536-position context. They do not reserve memory or predict speed. Plan additional room for applications, the OS and compilation. A cached file still needs memory. A wrong-size cache entry needs inspection. The loader checks every digest before inference.

| `--size` | Weights | Target file | Estimated RAM with draft |
| --- | --- | ---: | ---: |
| `4B` | Qwen Q4_K_M | 2.50 GB | 3.92 GiB |
| `14B` | Qwen Q4_K_M | 9.00 GB | 9.98 GiB |
| `32B-Q2` | Unsloth Q2_K | 12.34 GB | 13.09 GiB |
| `32B` | Qwen Q4_K_M | 19.76 GB | 20.00 GiB |

**Choose precision explicitly.** The Q2 file is more compressed and quality can differ. Auto never changes the selected model or quantization. If the weights do not fit, consider a smaller model or [native windowed reads](../../README.md#check-what-fits-before-downloading).

## Generate code or prose

**Default change** · An omitted mode now selects `auto`. Earlier versions used `adaptive`, which loads a draft even on a fresh cache. Select it explicitly to reproduce older runs. Auto is a resource check. It does not know which method will be fastest on your task.

For an existing cache, omit `--download` for a fully offline run. If you want the neural draft, use `--mode pulse --download` on first use with enough disk and memory for both models. After that `--mode auto` can use the cached draft. It checks memory again after verifying files and defaults to at most four threads respecting the CPU quota. Explicit `--threads` overrides this. It uses plain decoding below 64 requested tokens or without space for a cached draft. Auto never downloads a draft.

```sh
printf '%s\n' 'Write a Python function to merge overlapping intervals. Include two examples.' |
  pagemoe gguf --binary "$SERVER" --directory .cache/gguf --size 14B --mode pulse --download

printf '%s\n' 'Write a friendly customer email explaining a short outage.' |
  pagemoe gguf --binary "$SERVER" --directory .cache/gguf --size 14B --mode auto
```

Substitute `--size 32B-Q2` for the compressed 32B experiment. The first example downloads about 9.65 GB on an empty cache. The second reuses it. The Pulse counters include a histogram of proposed widths. Zero means the target worked alone at that step. The small model remains loaded. [Read the CPU study](../../research/pulse.md).

The first run with `--download` stages verified files from Hugging Face. Omit that option for offline use. Keep at least 3 GB free for the 4B target and tokenizer, plus build and OS space. Neural drafting needs another 639 MB. Allow over 21 GB plus system space for 32B Q4_K_M. A file fitting on disk does not imply fast generation. Use `--threads 2` (default) to start, `--tokens 512` or less and keep prompt plus output within 1,536 tokens. Use `--size 32B` only with adequate storage. File verification and downloads happen before setup and request timings. The CLI first-text timer runs from request start to the first nonempty text fragment. Use the research runner for comparable client-side first-token timings.

| Mode | Which weights load | When to try it |
| --- | --- | --- |
| `auto` (default) | Target, optionally cached draft | Estimate available resources and choose plain or Pulse before the request. |
| `pulse` | Target and draft | Measure verification, agreement and the cost of catching up on deferred inputs. May use zero to four guesses. |
| `screen` | Target and draft | Compute one guess, then use its confidence and measured time to decide whether the target checks it. |
| `paced` | Target only | Start with one source token and double after complete acceptance, up to 16. Stop before a chat end marker. |
| `paced4` | Target only | Same policy with a four-token limit for shorter pauses. |
| `metered` | Target only | Limit excess work versus greedy on the same transcript. Used by both paced modes. See the [accounting bound](../../research/metered.md). |
| `guarded` | Target only | Edits with repeated changes. Protects simulated lookup calls and limits added verification positions under the [fixed-transcript assumptions](../../research/guard.md). |
| `lookup8`, `lookup24`, `lookup48` | Target only | Upstream ngram-simple with three-token matches. |
| `align`, `repair` | Target only | Research controls for source alignment and unrestricted substitutions. |
| `adaptive` | Target and draft | Experimental deferred replay and adaptive drafting. Test locally before using for speed. |
| `ngram`, `stock1`, `stock2`, `stock5` | Target and draft | Upstream lookup with draft fallback or up to five neural guesses. |
| `plain` | Target only | Ordinary greedy reference. |

For free-form prose or Python start with `--mode plain`. In this pilot it was faster than adaptive drafting and some greedy token sequences differed.

The guard targets upstream lookup 48 in this adapter. In the native runtime, use `pagemoe ask qwen3-4b --directory .cache/qwen3-4b --adaptive --window-mib 8 --tile 32 --guarded-repair --tokens 512 'Your edit request'` with an existing native checkpoint. Replace `--directory .cache/qwen3-4b` with `--cache .cache` to allow the native checkpoint download. The native reference is PageMoE lookup. Its MLX-format files are separate from GGUF. The weight buffer does not include activations, KV or OS cache.

For native decoding replace `--guarded-repair` with `--metered` or `--paced`. The GGUF CLI prints the first text time, maximum gap between nonempty text fragments and total request time in seconds. For complete metered or paced outputs it checks the trace and reports verifier calls, positions, calls saved and the maximum excess work score. A capped response has no work certificate. Neither speed nor output equality is guaranteed.

## Repeat the coding and writing experiment

Start with the two verified model files and tokenizer downloaded by the 14B Pulse example above. Use a new build directory or reuse a trusted paired build from this version. Once the binaries and weights are present the measurement and report run offline.

```sh
sh integrations/llama/build.sh .cache-llama-pair --pair
python -m research.replicate_cpu .cache/gguf .cache-llama-pair --size 14B --task writing --out email.jsonl
python -m research.cpu_dashboard email.jsonl --out email.html
```

Open `email.html` in your browser. Choose `--task code` for Python and `--size 32B-Q2` for the 32B experiment after staging its weights. Use a new output name each time. Add `--method screen` to repeat the follow-up, or `--threads 2` to select the worker count. The default uses up to four workers. You can also try 4B or the larger 32B Q4_K_M file. Those variants sit outside the original study.

Each comparison starts ten processes in sequence on a private Unix socket. Budget tens of minutes on a CPU. Progress includes first token, maximum pause, request time and review status. If memory falls below the estimate, the runner stops and keeps previous rows. A complete file ends in RESULT. Results include local hardware information, hashes, fixed public requests, output text, IDs and timestamps. Nothing is sent automatically. Review before sharing.

The report rechecks the IDs, clocks, controller decisions and order, then recomputes the verdict. It recognizes only byte-identical answers with a published review. A new answer stays unreviewed. Code is never executed. Host and binary provenance are self-reported. Local timing uses a Unix socket, whereas the hosted jobs use loopback TCP. Compare methods within your own run.

## Compare on your own computer

From the project root, after installing the text extra, use a **new** directory for a paired build. This makes two separate executables from the same upstream source. The following example reuses the verified 4B files staged above. The comparison needs no network after preparation. It uses a temporary private Unix socket and writes a new local JSON Lines file. It never uploads measurements.

```sh
sh integrations/llama/build.sh .cache-llama-pair --pair
python -m research.replicate .cache/gguf .cache-llama-pair --task river --threads 1 --out river.jsonl
```

Choose `river`, `train`, `fair` or `visit`. Each benchmark runs 12 full replies, so allow several minutes. It compares paced and paced4 with unmodified plain greedy and three lookup widths in forward and reverse order. The terminal shows completion time, first ID, longest inter-ID gap and answer check. A true result requires the exact edit, EOS, 128–512 visible IDs, matching IDs with plain and the fastest lookup and a lower request time than every upstream control in both orders. Paced4 also needs gaps under 500 ms and shorter than paced in both orders.

The file contains machine and binary details, requests as token IDs, response text, token timings, work traces and the final verdict. A partial file without a final RESULT is incomplete. These built-in edits are public. Review any file before sharing it. Use `pagemoe gguf` for personal prompts.
