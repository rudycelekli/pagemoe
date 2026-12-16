# Try the CPU adapter

Use a fresh checkout of PageMoE and a Python 3.12 environment. The build needs a C++17 compiler, CMake, Ninja, curl, tar and shasum. It downloads the pinned llama.cpp source, verifies its SHA-256 and patches a fresh directory. Linux and macOS are the intended platforms. This is an experimental CPU build for Qwen3 text, greedy decoding, one slot and one request per process by default.

```sh
python -m pip install -e '.[text]'
sh integrations/llama/build.sh .cache-llama
SERVER="$PWD/.cache-llama/src/out/bin/llama-server"
printf '%s\n' 'Return only the revised text. Replace every blue with green. The blue room has blue walls. The door to the blue room is open.' |
  pagemoe gguf --binary "$SERVER" --directory .cache/gguf --mode paced --download
```

Only use a trusted local build. The server runs on a private Unix socket with a per-process key. The CLI reads the prompt from stdin or its positional argument. Use stdin to avoid putting your text in shell history. It sends token IDs locally, streams text to stdout, writes counters to stderr and terminates the process after one request or at the end of a session. Avoid treating model output as trusted commands. A result may stop at the token limit. No generated text is evaluated as code.

## Experiment with draft prefill timing

The [Relay instructions](../../research/relay.md#run-locally) cover two opt-in, single-request modes for a fresh paired x86-64 build. With `--mode relay`, three measured target steps inform how much draft work to schedule at a time. With `--mode relay-aligned`, the entire draft prompt runs after the first token. Neither mode supports `--session`. Both can produce different greedy tokens from plain llama.cpp. [Compare the first 16 tokens and inspect the output](https://rudycelekli.github.io/pagemoe/relay.html).

## Keep a model open for multiple requests

Use `--session` to keep one verified process open. Enter one independent prompt per line. A blank line is ignored. Control-D closes the server and releases its memory. There is no conversation history, and the client disables prompt caching and rejects reported cache hits. Standard output streams replies. In the terminal, each reply shows time to first token, first text, completion and decode rate. Redirect standard error to a file or pipe prompts into stdin to get JSON records with those measurements, session index, reuse flag and file time. The first request includes verification and setup. Later requests start when the next input is ready. Per-request completion excludes shutdown.

Session mode accepts `plain`, `stock1`, `stripe` and `stripe-plain`. In a session the default `auto` uses plain target-only inference. Profiles and adaptive modes remain available with one-shot launches. The optional `--pipeline-verify` overlaps reads with SHA-256 on files of at least 16 MiB using two 2 MiB buffers. Serial verification remains the default. Either way, verification must finish before starting the server. Do not edit or replace files while running. The client checks for metadata changes between requests and stops if detected. This is a guard against accidental modification. It does not provide file isolation.

With an existing 14B target and draft in the cache and a [paired build](../../research/start.md#run-locally), try the following. The server continues to occupy memory until exit.

```sh
pagemoe gguf --binary .cache-llama-pair/metered --directory .cache/gguf --size 14B --threads 2 --mode stripe --session
```

### Reuse an existing Ollama Qwen3 model

If you already have [qwen3:4b-instruct-2507-q4_K_M](https://registry.ollama.ai/v2/library/qwen3/manifests/4b-instruct-2507-q4_K_M), the standard build above can read its GGUF in place. Only that exact digest and size are supported. This option uses the [Instruct-2507 chat template](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/tokenizer_config.json) for a single user message. It does not contact the Ollama service or convert, edit or copy its weights. The file must already exist under `$OLLAMA_MODELS/blobs` or `~/.ollama/models/blobs`. Avoid running a second copy in another application when memory is limited.

```sh
pagemoe gguf --binary "$SERVER" --directory .cache/gguf --session --ollama-4b --pipeline-verify --threads 2 --download
```

Here `--download` permits **only the small tokenizer download** if missing. Omit it for a fully offline session with the tokenizer already cached, or specify `--tokenizer PATH`. This is plain CPU inference, including on Apple silicon. The x86-64 Stripe kernels are separate. [Compare startup and session timings](../../research/start.md).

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

**Choose precision explicitly.** The Q2 file is more compressed and quality can differ. Auto never changes the selected model or quantization. [Learn a timing profile](#learn-device-costs) to speculate without separate draft weights. If the weights do not fit, consider a smaller model or [native windowed reads](../../README.md#check-what-fits-before-downloading).

## Learn device costs

The experimental `device` controller learns how much one, two, four and eight guesses cost relative to ordinary generation. It uses the target alone. It can reuse the source and earlier output and learns from the exact predictions the target commits. The target still verifies each guess. Batch shape can change numeric results even in greedy decoding. Use plain for a direct reference.

Start with a new paired build and a verified target. The following example downloads about 9.01 GB for Qwen3 14B Q4_K_M and its tokenizer. Check free memory and disk first. Change both commands to `--size 32B-Q2` to try the more compressed 32B model with enough headroom. Omit `--download` to require a fully local cache.

```sh
pagemoe gguf-fit --directory .cache/gguf
sh integrations/llama/build.sh .cache-llama-pair --pair
SERVER="$PWD/.cache-llama-pair/metered"
pagemoe gguf --binary "$SERVER" --directory .cache/gguf --size 14B --mode device --download 'Write a short introduction to pottery.'
pagemoe gguf --binary "$SERVER" --directory .cache/gguf --size 14B --mode auto 'How do I choose a clay body?'
```

On the first explicit device request, a separate public bookshelf prompt with a 48-token cap measures 25 verification intervals. This can cost tens of seconds and will delay your first reply. The profile is a private file named `.pagemoe-<hash>.json` in the model directory. Use `--profile-dir PATH` on both calls for a read-only model cache. The only fields are version, device fingerprint, creation time and five median prices in microseconds. The profile excludes prompt text, token IDs and outputs. It is written atomically and expires after seven days. To recalibrate now, supply `--mode device --refresh-device`.

For requests of 64 or more tokens, auto uses a matching profile before considering a cached neural draft. Auto never initiates the public probe. The fit table is an admission estimate before executable-specific profiles. Matching depends on the CPU description, OS, memory, CPU allowance, thread count, target and executable. Rerun calibration if power settings or sustained performance change. Credit and guess statistics reset for each request. The CLI reports `profile_reused`, `calibration_s`, time to first text, total request seconds and a width histogram on stderr. Explicit `--mode plain` bypasses the profile and uses no draft.

To try the follow-up with 16 and 32 guesses, use `--mode wide`. It measures 35 intervals in a 96-token probe, saves a separate seven-price profile and reuses it only for explicit Wide requests. Longer blocks can increase pauses between bursts of text. The original Device experiment caps guesses at eight. Build a new pair from this checkout before using these flags.

An additional experimental flag `--reserve-restart` works with explicit `--mode wide` or `--mode device`. It keeps enough estimated credit for another attempt after a weak guess misses. A strong source match can spend that reserve. The rule can also reject a useful guess. We have [simulation evidence](../../research/device.md#keeping-one-more-attempt-available) and separate C++ and Python replay checks. It is off by default.

### Learn a preference for one workload

For a local report with just the target and paired build, run this from the checkout. It uses a separate temporary calibration. This is a long comparison, with fresh processes in both orders. The report never uploads anything. The log and HTML include the built-in prompts, completions, IDs, machine metadata and timings. Use new paths and review before sharing.

```sh
python -m research.device_trial 14B revision --directory .cache/gguf --pair .cache-llama-pair --target-only --report .cache/comparison.html --learn-dir .cache/preferences > .cache/comparison.log
pagemoe gguf --directory .cache/gguf --binary .cache-llama-pair/metered --size 14B --threads 4 --profile-dir .cache/preferences --workload revision 'Change April to May in the following notice. Keep everything else unchanged. We are moving the April meeting to the main hall.'
```

Choose `revision`, `refactor`, `code` or `writing` for the original comparison. Select `letter` or `rename` for the longer-block follow-up. Use the same task name, number of threads, binary and target for both commands. Omit `--learn-dir` for report only. Remove `--target-only` for the two additional upstream neural controls with a verified draft. Local results without those controls are a narrower comparison. The full run needs the optional 0.6B file. Use the earlier Pulse download example to stage it. Select `--threads 2` to compare on a two-thread machine. The published study used four. Unknown free-form answers remain unreviewed. A short run or early exit is incomplete.

For these six tasks, the optional workload flag uses the [paired selection rule](../../pagemoe/routes.py). It does not infer a task from private prompts. On the chosen public example, a method must match the correct, eligible plain output token for token twice and save at least 5% in **each** order, including server startup. Among qualifying target-only methods it picks the one with the largest smaller percentage saving. Neural and generic-price arms are research controls only. Plain is the fallback with no qualifying result, no matching profile, an expired entry or a requested cap under 128. Fallback addresses timing uncertainty and does not fix a wrong answer. This comparison alone cannot establish a speedup on your next request.

The separate workload record keeps a hashed configuration key with the task name, mode, margin, prices, creation time and version. It expires in a week. These files stay local. The final `ROUTE` log line estimates how many similar requests would repay the **whole comparison** from checkpoint verification through report creation, at the smaller absolute saving over plain including server startup. That can be many more replies than it takes to cover calibration alone. The estimate assumes equal ongoing file verification cost. It excludes building and downloading.

For an existing **native** MLX-format checkpoint, a separate implementation calibrates in memory per decoder and tile. Startup is part of the first native invocation. Chat can reuse these prices while the decoder stays open. Native and GGUF profiles are incompatible.

```sh
pagemoe ask qwen3-4b --directory .cache/qwen3-4b --adaptive --window-mib 8 --tile 32 --device-draft --tokens 256 'Write a paragraph about clay.'
```

[Inspect recorded replies](https://rudycelekli.github.io/pagemoe/device.html) · [Read the bound and its limitations](../../research/device.md)

## Compare two-column verification

Pair targets one specific case. When llama.cpp checks a one-token neural draft, several dense projections can share the weight unpack between the two positions. The [kernel](pair.h) needs x86-64 with AVX2, FMA and F16C. Use a new static paired build on the device you plan to test. The published tests ran on Linux. This path has no ARM implementation. On Apple silicon use the earlier plain or Device instructions.

First check available RAM and storage with `pagemoe gguf-fit`. The estimated combined runtime budgets are about 10 GiB for 14B Q4_K_M and 13.1 GiB for 32B Q2_K, before other applications. Check the exact bytes and leave additional headroom. For 14B, download about 9.65 GB including the 0.6B Q8_0 draft and tokenizer. For 32B-Q2, allow about 13.0 GB. Also leave space for the build.

```sh
sh integrations/llama/build.sh .cache-llama-pair --pair
SERVER="$PWD/.cache-llama-pair/metered"
pagemoe gguf --binary "$SERVER" --directory .cache/gguf --size 14B --threads 2 --mode pair --download 'Write a short guide to tracking receipts.'
python -m research.pair_trial 14B receipt --directory .cache/gguf --pair .cache-llama-pair --threads 2 --report .cache/receipt.html --learn-dir .cache/preferences
pagemoe gguf --binary "$SERVER" --directory .cache/gguf --size 14B --threads 2 --profile-dir .cache/preferences --workload receipt 'Draft a help article about saving invoices.'
```

Use the checkout root. Replace `14B` with `32B-Q2` in all three commands for the larger model. Choose `unique` or `streak` for Python, `clinic` for email or `receipt` for help articles. Use a different path for each new HTML file. The comparison runs 12 complete requests on the same public prompt, with a fresh process for every request. Budget tens of minutes or more. The local report contains timings and generated text. Open it offline. No measurements or prompts are uploaded. The initial build and optional model download require internet access.

The [optional preference](../../pagemoe/pair_route.py) compares Pair to plain. It requires the same reviewed, correct, complete answer across both orders, with at least 5% less time at every measured content token from 128 onward and at the end, including server startup. The initial replay excludes file verification. For a new local preference the harness also times target and draft file checks. It keeps plain if these checks would erase the 5% margin anywhere on those traces. This additional guard came after the pilot. The report separately compares against all five unmodified controls. A preference gives no guarantee on another prompt. Omit `--learn-dir` to skip saving. The local record expires after seven days and contains no prompt, reply or per-token trace. Repeat with the same model, device, threads and binary. A missing or expired profile, unknown answer, short cap, missing draft or insufficient draft headroom favors plain. If the target itself cannot fit the estimate, the CLI stops. Auto mode never requests the extra file.

The GGUF command now reports `files_s` for checks and any downloads, `before_server_s` for all preparation after input validation, `elapsed_to_text_s` for first visible text from that same starting point, and `elapsed_s` through server shutdown. These overlap. Use `request_s` for the narrower comparison in the hosted study.

## Test deferred replay on two CPU threads

With a fresh paired build and the cached files above, use `--mode always` to submit each one-token draft or `--mode ledger` to learn from every guess. Both modes defer draft replay. The [laptop protocol](../../research/ledger.md#laptop-protocol) adds an offline hardware check and an optional workload preference. It uses the complete clock, including file checks and shutdown. [Compare timings and answers](https://rudycelekli.github.io/pagemoe/ledger.html?policy=always). These modes require explicit selection or a matching opt-in workload profile.

## Measure the first token

A new x86-64 paired build supports `--mode stripe` and `--mode stripe-plain`. Both report `elapsed_to_id_s` and `elapsed_to_text_s` separately. The first streamed token can arrive before any visible text. These clocks include file checks, setup and any requested download. [Replay the public trials](https://rudycelekli.github.io/pagemoe/stripe.html?study=panel) or [measure both orders offline](../../research/stripe.md#run-on-your-cpu). The 16-bit panel kernel runs on AVX2 builds. Native AVX-512 VNNI builds use a separate kernel.

## Generate code or prose

**Default change** · An omitted mode now selects `auto`. Earlier versions used `adaptive`, which loads a draft even on a fresh cache. Select it explicitly to reproduce older runs. Auto is a resource check. It does not know which method will be fastest on your task.

For an existing cache, omit `--download` for a fully offline run. If you want the neural draft, use `--mode pulse --download` on first use with enough disk and memory for both models. After that `--mode auto` can use the cached draft. It checks memory again after verifying files and defaults to at most four threads respecting the CPU quota. Explicit `--threads` overrides this. With no matching profile or workload selection, it uses plain decoding below 64 requested tokens or without space for a cached draft. Auto never downloads a draft.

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
| `auto` (default) | Target, optionally cached draft | Check headroom and choose plain, a calibrated device profile or Pulse. |
| `device` | Target only | Measure a local price curve and learn which guesses to verify. |
| `wide` | Target only | Extend Device to 16 and 32 guesses on edits. |
| `stripe` | Target and draft | Process dense prompts in tiles and use one-token paired verification with deferred replay. |
| `stripe-plain` | Target only | Test the prompt kernel without a draft. |
| `always` | Target and draft | Submit each one-token guess with paired verification and deferred replay. |
| `ledger` | Target and draft | Learn when to verify a guess using measured costs and skipped outcomes. |
| `pair` | Target and draft | Test two-column CPU verification with one draft token. Requires the metered static x86-64 build. |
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
