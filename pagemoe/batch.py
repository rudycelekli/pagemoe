"""One KV allocation for an offline batch. No persistent prompt or response cache."""

import time

from .bench import process_usage, timing


def schedule(prompts, reuse=True):
    """Sort by token ID, never by string. Keep final input position for prediction."""
    order = range(len(prompts))
    if reuse:
        order = sorted(order, key=prompts.__getitem__)
    previous = []
    for index in order:
        ids = prompts[index]
        start = 0
        if reuse:
            for left, right in zip(previous, ids[:-1]):
                if left != right:
                    break
                start += 1
        yield index, start
        previous = ids


def batch(model, prompts, count, reuse=True):
    """Greedy results in input order. KV is bounded by the longest single request."""
    t0 = time.perf_counter()
    sequences = [model.ids(p) for p in prompts]
    if not sequences or count < 1 or any(not s or len(s) + count > 1024 for s in sequences):
        raise ValueError("need at least one prompt and 1–1024 tokens per request including output")
    length = max(map(len, sequences)) + count
    kv = model.allocate(length)
    rows = [None] * len(sequences)
    for rank, (i, start) in enumerate(schedule(sequences, reuse)):
        tokens, stamps = [], []
        begin = time.perf_counter()
        for tok in model.continue_ids(sequences[i], count, kv, start):
            stamps.append(1000 * (time.perf_counter() - begin))
            tokens.append(tok)
        elapsed = 1000 * (time.perf_counter() - begin)
        rows[i] = dict(
            order=rank, prompt_tokens=len(sequences[i]), reused=start,
            generated=tokens, text=model.tokenizer.decode(tokens),
            **timing(stamps, elapsed),
        )
        if getattr(model, "spec_stats", None):
            rows[i]["speculation"] = model.spec_stats
        if getattr(model, "lookup_stats", None):
            rows[i]["lookup"] = model.lookup_stats
    return dict(
        elapsed_ms=1000 * (time.perf_counter() - t0), kv_bytes=kv.nbytes,
        prompt_tokens=sum(map(len, sequences)), reused=sum(r["reused"] for r in rows),
        responses=rows,
    )


def verify(expected, actual):
    a, b = expected["responses"], actual["responses"]
    if len(a) != len(b) or any(x["generated"] != y["generated"] for x, y in zip(a, b)):
        raise ValueError("batch changed generated tokens")


def run(args):
    from .adapters import MODELS
    from .qwen import Decoder, prepare

    prompts = getattr(args, "prompts", [])
    if getattr(args, "document", None):
        document = args.document.read_text(encoding="utf-8")
        prompts = [f"{document}\n\nQuestion: {q}" for q in prompts]
    spec = MODELS[args.model]
    start = time.perf_counter()
    root = args.directory
    progress = None
    if getattr(args, "stats", False):
        import sys

        def progress(message):
            print(message, file=sys.stderr, flush=True)

    if args.draft:
        for name, (size, _) in MODELS["qwen3"].files.items():
            path = args.draft/name
            if not path.is_file() or path.stat().st_size != size:
                raise ValueError("expected a local Qwen3 0.6B snapshot at --draft")
    if args.cache:
        root = args.cache / args.model
        if args.spill:
            from .resources import SplitCache

            root = SplitCache(root, args.spill / args.model, spec)
        prepare(root, spec, progress=progress)
    if progress:
        status = "Verifying local files" if root else "Downloading into RAM and verifying"
        progress(f"{status} · {spec.weight_bytes/1e9:.2f} GB of weights")
    model = Decoder(root, spec, tile=args.tile, window_mib=args.window_mib,
                    lookup=args.lookup, readers=args.readers, adaptive=args.adaptive, auto=args.auto)
    draft = None
    try:
        if args.draft:
            from .resources import memory_available, MIB

            if memory_available() < MODELS["qwen3"].weight_bytes + 1024*MIB:
                raise ValueError("not enough estimated draft headroom")
            draft = Decoder(args.draft, MODELS["qwen3"], tile=32)
        model.accelerate(resident_mib=args.resident_mib, draft=draft,
                         draft_tokens=args.draft_tokens, fixed=args.fixed_draft, prefill=args.draft_prefill)
        return _run(args, model, prompts, start)
    finally:
        if draft:
            draft.close()
        model.close()


def _run(args, model, prompts, start):
    spec = model.spec
    if args.cmd == "chat":
        from .qwen import session

        return session(model, args.tokens, stats=args.stats, reuse_mib=args.reuse_mib)
    load = time.perf_counter() - start
    result = (batch(model, prompts, args.tokens) if args.lanes == 1
              else parallel_batch(model, prompts, args.tokens, args.lanes))
    if model.window:
        result["window"] = model.window.stats()
    actual_tile = model.tile
    if model.resources:
        result["resources"] = model.resources.stats()
    if model.adaptive:
        result["adaptive"] = model.adaptive.stats()
    result.update(process_usage())
    if args.verify:
        model.accelerate()
        model.resources = None
        model.adaptive = None
        model.readers = 0
        model.lookup = False
        model.tile = 0
        baseline = batch(model, prompts, args.tokens, reuse=False)
        verify(baseline, result)
        result.update(identical=True, independent_ms=baseline["elapsed_ms"])
    return dict(model=spec.name, revision=spec.revision, tile=actual_tile, readers=args.readers,
                load_seconds=load, **result)


def parallel_batch(model, prompts, count, lanes):
    """Share each decode projection across independent requests. Bound live KV by lane count."""
    t0 = time.perf_counter()
    sequences = [model.ids(p) for p in prompts]
    if not sequences or count < 1 or any(not s or len(s) + count > 1024 for s in sequences):
        raise ValueError("need at least one prompt and 1–1024 tokens per request including output")
    if not 2 <= lanes <= model.tile:
        raise ValueError("need 2 to tile width lanes")
    order = [i for i, _ in schedule(sequences)]
    rows = [None] * len(order)
    peak = scans = 0
    for offset in range(0, len(order), lanes):
        group = order[offset:offset+lanes]
        caches = [model.allocate(len(sequences[i]) + count) for i in group]
        peak = max(peak, sum(c.nbytes for c in caches))
        stamps = [[] for _ in group]
        tokens = [[] for _ in group]
        begin = time.perf_counter()
        reused = []
        for j, (_, start) in enumerate(schedule([sequences[i] for i in group])):
            ids = sequences[group[j]]
            # The last prompt position is deferred until all lanes are ready.
            # A shorter previous prompt can only donate its computed prefix.
            if j:
                start = min(start, len(sequences[group[j-1]]) - 1)
                caches[j][:, :, :start] = caches[j-1][:, :, :start]
            reused.append(start)
            for pos in range(start, len(ids)-1, model.tile):
                model._chunk(ids[pos:min(pos+model.tile, len(ids)-1)], pos, caches[j], False)
                scans += 1
        active = list(range(len(group)))
        for step in range(count):
            inputs = [tokens[j][-1] if step else sequences[group[j]][-1] for j in active]
            pos = [len(sequences[group[j]])-1+step for j in active]
            logits = model.step_many(inputs, pos, [caches[j] for j in active])
            scans += 1
            following = []
            for j, token in zip(active, logits.argmax(axis=1).tolist()):
                elapsed = 1000 * (time.perf_counter()-begin)
                if token not in model.spec.eos:
                    tokens[j].append(token)
                    stamps[j].append(elapsed)
                    if step+1 < count:
                        following.append(j)
                        continue
                i = group[j]
                rows[i] = dict(order=offset+j, prompt_tokens=len(sequences[i]), reused=reused[j],
                               generated=tokens[j], text=model.tokenizer.decode(tokens[j]),
                               **timing(stamps[j], elapsed))
            active = following
            if not active:
                break
        del caches
    return dict(elapsed_ms=1000*(time.perf_counter()-t0), kv_bytes=peak, lanes=lanes,
                scans=scans, prompt_tokens=sum(map(len, sequences)), reused=sum(r["reused"] for r in rows),
                responses=rows)
