# The wait for an answer

[Inspect 48 replies](https://rudycelekli.github.io/pagemoe/start.html?view=warm&pair=second) · [Raw records](../docs/start.json) · [Fresh plan](start-plan.md) · [Session plan](session-plan.md) · [Run locally](#run-locally)

**On one Qwen3 32B Python prompt, Stripe delivered the same 289 tokens about a minute sooner.** Both servers were already running. The first token arrived 1.31 seconds sooner. Most of the difference accumulated during generation.

We asked two separate questions. How much does keeping the server open help each engine? Once both servers get that advantage, does PageMoE still save time? We also measured a fresh launch with a full file check. These are two public development prompts on Linux VMs. They give us a useful engineering test and limited evidence about other tasks or devices.

## When both servers have already answered once

Each cell shows **unmodified llama.cpp Draft 1 → PageMoE Stripe**, in seconds from the start of the second request. Each server had already processed the *other* prompt. The responses include fresh prompt processing, with zero reported cache hits.

| Target and prompt | First token | Completion | Content tokens | Review |
| --- | ---: | ---: | ---: | --- |
| 14B Python | 13.95 → 12.62 | 143.11 → 111.24 | 271 | Pass |
| 14B notice | 18.97 → 17.00 | 114.94 → 89.44 | 172 | Pass |
| 32B Python | 19.90 → 18.59 | 254.65 → 193.87 | 289 | Pass |
| 32B notice | 27.42 → 25.06 | 148.44 → 110.34 | 126 | Too short |

Across those four pairs, median savings were **9.1% to first token and 23.1% to completion**. The four first requests saved 7.2% and 21.8% respectively, including verification and startup. Stripe led on first token, first visible text and completion in all eight comparisons. All paired token IDs, stop reasons and proposed and accepted draft counts matched. All four two-prompt sessions finished sooner including shutdown, with a median saving of 22.5%. Only 14B passed the full model-level test. The 32B notice failed both length requirements.

[Compare each engine to itself](https://rudycelekli.github.io/pagemoe/start.html?view=reuse&pair=stripe). With Stripe, the same prompt in second position took 30.4% less time to first token at the median. Unmodified Draft 1 saved 29.4% from reuse too. These are comparisons across processes with reversed prompt order. The reuse benefit and the advantage over an equally warm baseline answer different questions. Do not add them.

The [session jobs](https://github.com/rudycelekli/pagemoe/actions/runs/49653759644) ran on AMD EPYC 9V74 and 9V45 VMs. Before timing any session we checked the weights once per job (5.83 and 6.75 seconds). Each new server verified them again on the first request. The second request began at entry to the client with the new prompt. Per-request completion ends on return from streaming and session bookkeeping. Session totals also include shutdown. The [trial](session_trial.py) reversed prompt order and method order. The session-wide kernel markers show which paths ran in each process. They cannot attribute every kernel invocation to an individual request.

## When the server starts from scratch

[Inspect the four jobs](https://github.com/rudycelekli/pagemoe/actions/runs/49653065782) or [choose the fastest control](https://rudycelekli.github.io/pagemoe/start.html?view=fresh&pair=fastest). The four configurations ran in rotated order and then in reverse. A row below includes all eight pairs, including the two short notices. A strict win needs all three clocks faster in both orders plus identity, draft counts, natural EOS, length and review. Each prompt and size contributes one job.

| Candidate vs control | First ID faster | Median first ID savings | Finish faster | Median finish savings | Strict jobs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stripe vs Draft 1, same loader | 7/8 | 4.0% | 8/8 | 15.1% | 2/4 |
| Stripe vs fastest control per clock | 4/8 | 0.2% | 8/8 | 13.2% | 0/4 |
| Stripe vs serial Draft 1 | 7/8 | 2.0% | 8/8 | 14.3% | 2/4 |
| Draft 1 with overlapping reads vs serial | 3/8 | −0.5% | 2/8 | −0.7% | 0/4 |

First visible text had the same counts and savings rounded to one decimal place as the first ID. Both 14B jobs passed against the matched draft. No job cleared a 5% minimum on all clocks in both orders. The strongest control for each clock is the minimum of unmodified target-only, unmodified Draft 1 with overlapping verification and unmodified Draft 1 with serial verification. It can change between clocks. Across all 48 responses, the twelve runs for each model and prompt had identical IDs and stop reasons. Draft counts matched across drafting methods within each comparison.

**What happened on the 32B Python loss?** [Open the slower launch](https://rudycelekli.github.io/pagemoe/start.html?view=fresh&pair=engine&case=32B-Q2-runs&order=0). Stripe needed 56.76 seconds for the first ID against Draft 1 at 48.14. Server setup took 14.30 seconds against 2.53. Once the request was sent, Stripe took 15.71 seconds against 18.99. Reversing order reduced Stripe setup to 2.34 seconds. The trace locates the delay before the request. It cannot distinguish storage stalls, scheduling and other host effects.

### When did Stripe stay in front?

For each content position, compare the elapsed time to that token against the fastest of the three controls **at that position**. The table gives the earliest position from which Stripe remained strictly ahead through the last content token. A tie breaks the streak. Require matching IDs and stops. The dashboard chart itself compares two methods at a time. This additional analysis came after inspecting the traces and does not change the planned verdicts.

| Task | First order | Reversed | Total content tokens |
| --- | ---: | ---: | ---: |
| [14B Python](https://rudycelekli.github.io/pagemoe/start.html?view=fresh&pair=fastest&case=14B-runs) | 9 | 9 | 271 |
| 14B notice | 1 | 16 | 172 |
| [32B Python](https://rudycelekli.github.io/pagemoe/start.html?view=fresh&pair=fastest&case=32B-Q2-runs) | 53 | 1 | 289 |
| 32B notice | 1 | 1 | 126 |

The 14B Python reply started about 1.8 seconds behind Plain in both orders. By token 128 it led every control by at least 9.36 seconds in each order. The 32B Python launch needed as many as 53 tokens to recover. These are positions within completed streams. Stopping generation early could change the final verification round. They are not measured speedups for shorter requests or a rule for choosing an engine in advance.

### Reading and verifying weights

We requested file eviction before each new process. All 32 launches reached the 95% threshold for Linux process storage-read bytes during verification. This indicates substantial reads at the kernel level. Underlying caches remain uncontrolled. The timer begins before file verification and ends after shutdown and log parsing. It excludes the eviction request.

The [loader comparison](https://rudycelekli.github.io/pagemoe/start.html?view=fresh&pair=loader) changes only how reads and SHA-256 overlap. One reader alternates two 2 MiB buffers while the main thread updates a single hash in file order. Both paths check the entire digest before model loading. Verification alone was faster in 2/8 trials. Its median duration increased 0.35%. The overlap option stays experimental and serial verification remains the default.

The six comparison jobs together used about 183.3 elapsed runner-minutes including preparation. This is the sum of job durations. It excludes separate regression and deployment workflows. We did not measure billing or energy.

## How we compared the engines

* Qwen3 14B Q4_K_M and 32B Q2_K have different precision. Compare within a target. We used a Qwen3 0.6B Q8_0 draft and the same pinned tokenizer. All responses were greedy with a 512-token ceiling and no prompt caching. The [build](../integrations/llama/build.sh) produces an unmodified llama.cpp b13171 server and a patched one. Both run native CPU builds with two threads, one slot, a 1,536-token context, no warm-up and no weight repacking.
* [Stripe](stripe.md) combines tiled quantized prompt processing, shared unpacking during two-position verification and deferred replay of the draft. We test that combination against the same draft depth. These runs cannot isolate the effect of any single kernel. The [workflow](../.github/workflows/start.yml) required bitwise synthetic kernel parity before model loading. End-to-end identity is checked separately. We did not compare every setting llama.cpp offers.
* Each job used a separate Linux x86-64 VM. Containers had no network during inference, two logical CPUs, no swap and a 10 GiB or 14 GiB limit. **Container charges are an incomplete memory measure.** The session jobs peaked at 0.74 and 1.22 GiB charged to their containers, while server process high-water RSS reached 9.55 and 12.83 GiB. File pages can be charged outside the measured group. These are two different views of memory and cannot be summed. Do not size a laptop from the smaller figures.
* Time savings are the median of individual values of `1 − candidate time / control time`. Every timing counts. The first token is the first streamed ID. First text is the first nonempty piece from the server. The client clock includes the offset to sending the request, including file and tokenizer work when applicable. A session starts timing before verification. Both studies exclude dependency setup, building, downloads and initial admission. The dashboard separates timing success from correct matching answers.
* The [prompts](start_trial.py) ask for Python run-length grouping and a public bicycle repair notice. The assistant reviewed each distinct output by SHA-256, unblinded. The [checker](start_report.py) parses code and verifies all three literal examples against an independent grouping implementation. It never executes generated programs. Review covers the actual function, complexity and comments. Both Python answers used one grouping loop over `values[1:]`. The slice copies the tail. We counted one grouping pass. Requiring a strictly streaming scan with no copy would disqualify both.
* The 14B notice has 138 words. Review interpreted the tips line as encouragement and the possible short wait as a warning. A reader treating those as additional promises could reject it. The 32B notice has 94 words against a minimum of 120 and 126 content tokens against a minimum of 128. Its failures count even when both engines produce identical text. Reviews and notes are included in the data. Repeated identical outputs do not count as independent evidence of answer quality.

## Run locally

Use [the CPU setup instructions](../integrations/llama/README.md) and a new build directory. For the two x86-64 models, check available memory and storage before requesting downloads. Both Stripe modes require AVX2, FMA and F16C. These examples assume 14B Q4_K_M and the 0.6B draft already exist in the cache. Use `--size 32B-Q2` instead for the larger target. Omit `--pipeline-verify` for the serial verifier.

```sh
python -m pip install -e '.[text]'
pagemoe gguf-fit --directory .cache/gguf
sh integrations/llama/build.sh .cache-llama-pair --pair
pagemoe gguf --binary .cache-llama-pair/metered --directory .cache/gguf --size 14B --mode stripe --threads 2 --pipeline-verify --session
```

Use one prompt per line and press Control-D to release the model. Each line is independent. Compare against `--binary .cache-llama-pair/upstream --mode stock1` on the same machine. The session default uses the target alone. Check memory headroom first. Reuse holds onto memory during idle time. The OS can reclaim mapped pages under pressure. Never modify weights, the executable or tokenizer during a session.

The offline local test runs all four configurations twice with one public prompt. Use a fresh output filename. Replace `runs` with `repair` for the notice. It checks admission but leaves your filesystem cache alone. It records neither an eviction nor Linux read counters in a local trial. Local results never upload automatically.

```sh
python -m research.start_trial 14B runs --directory .cache/gguf --pair .cache-llama-pair --threads 2 --out .cache/start.jsonl
python -m research.start_report --local .cache/start.jsonl --report .cache/start.html
```

### Repeat the two-request comparison on a laptop

The first command only checks the machine, build and file sizes. With enough headroom, the second verifies all digests, runs both orders on two threads and writes a private JSONL file and a self-contained HTML report. The prompts are fixed. Plan for eight replies. Keep power settings and other workloads constant. Use a new filename for every trial. Each session records available memory, swap use and any available battery and temperature readings before and after. Those readings cannot establish total energy consumption. No report is produced for a stopped run. A new reply digest stays unreviewed.

```sh
python -m research.session_laptop 14B
python -m research.session_laptop 14B --out .cache/session-14b.jsonl
```

Replace `14B` with `32B-Q2` and choose another output name for the larger target. Both trials work offline with the paired build, pinned tokenizer, target and draft already present. These are development replications. Protect unseen prompts for a separate study.

### Check the evidence

To verify the public report, use the pinned Qwen3 tokenizer. Add `--tokenizer PATH` if it lives outside `.cache/gguf`. The first command checks the published traces and rebuilds derived fields offline. The second fetches job metadata, source revisions, parity checks and logs via the GitHub CLI while retained. The review notes are stored with the report. These commands never execute generated Python.

```sh
python -m research.start_report
python -m research.start_report --verify-jobs
```

### What remains open

Two development prompts cannot establish general performance. The order reversal helps detect startup effects but does not make these independent samples. A fresh server can still encounter a warm host cache. A second request can still incur page faults. A processor quota does not reproduce a laptop's memory bandwidth, thermal throttling, storage, battery or background load. Repeat with unseen prompts, independent reviewers and matched power settings on physical x86-64 machines. Keep the same bitwise tests and compare more tuned draft depths, prompt lookup and upstream weight repacking where applicable.
