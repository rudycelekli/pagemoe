"""One KV allocation for an offline batch. No persistent prompt or response cache."""

import time

from .bench import timing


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
    return dict(
        elapsed_ms=1000 * (time.perf_counter() - t0), kv_bytes=kv.nbytes,
        prompt_tokens=sum(map(len, sequences)), reused=sum(r["reused"] for r in rows),
        responses=rows,
    )


def verify(expected, actual):
    a, b = expected["responses"], actual["responses"]
    if len(a) != len(b) or any(x["generated"] != y["generated"] for x, y in zip(a, b)):
        raise ValueError("prefix reuse changed generated tokens")


def run(args):
    from .adapters import MODELS
    from .qwen import Decoder, prepare, session

    prompts = getattr(args, "prompts", [])
    if getattr(args, "document", None):
        document = args.document.read_text(encoding="utf-8")
        prompts = [f"{document}\n\nQuestion: {q}" for q in prompts]
    spec = MODELS[args.model]
    start = time.perf_counter()
    root = args.directory
    if args.cache:
        root = args.cache / args.model
        prepare(root, spec)
    model = Decoder(root, spec, tile=args.tile)
    if args.cmd == "chat":
        return session(model, args.tokens)
    load = time.perf_counter() - start
    result = batch(model, prompts, args.tokens)
    if args.verify:
        model.tile = 0
        baseline = batch(model, prompts, args.tokens, reuse=False)
        verify(baseline, result)
        result.update(identical=True, independent_ms=baseline["elapsed_ms"])
    return dict(model=spec.name, revision=spec.revision, tile=args.tile, load_seconds=load, **result)
