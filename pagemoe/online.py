"""Streaming, single-prefix Ergo blocks. No routes, masks or expected outputs at input."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import time

import numpy as np

from .core import attend, norm, relu2, residual, route
from .demand import DemandPool
from .pages import direct
from .storage import REV, Shard


def fingerprint(x):
    return sha256(np.ascontiguousarray(x, "<f4").tobytes()).hexdigest()


def shared_tile(raw, x, selective):
    """Expand only BF16 rows with at least one live caller, keeping BLAS shape."""
    words = np.frombuffer(raw, "<u2").reshape(x.shape[1], -1)
    if selective:
        mask = np.any(x != 0, axis=0)
        if mask.sum() * 2 < len(mask):
            out = np.zeros(words.shape, "<u4")
            out[mask] = words[mask].astype("<u4") << 16
            return out.view("<f4"), int((~mask).sum()) * words.shape[1] * 2
    return (words.astype("<u4") << 16).view("<f4"), 0


class Online:
    """Stream a local MXFP4 Ergo checkpoint or a bounded range reader."""

    def __init__(self, *, weights=None, reader=None, budget=64 << 20):
        if (weights is None) == (reader is None):
            raise ValueError("choose one checkpoint source")
        self.weights, self.reader = weights, reader
        self.cache = DemandPool(budget)

    def shard(self, i):
        if self.weights is not None:
            key = "tok_embeddings.weight" if not i else f"layers.{i - 1}.attention_norm.weight"
            return self.weights.shard(key)
        return Shard(
            f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/"
            f"model-{i + 1:05}-of-00065.safetensors",
            remote=True,
            reader=self.reader,
        )

    def forward(self, ids, depth, *, verify=False, progress=None):
        if (
            not ids
            or len(ids) > 512
            or any(type(i) is not int or not 0 <= i < 262144 for i in ids)
            or type(depth) is not int
            or not 1 <= depth <= 32
        ):
            raise ValueError("expected 1–512 token IDs and 1–32 blocks")
        start = time.monotonic()
        emb = self.shard(0)
        steps = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            x = np.stack(list(pool.map(lambda i: emb.get("tok_embeddings.weight", i), ids)))
            xs = {"live": x}
            if verify:
                xs["ordered"] = x.copy()
            for layer in range(depth):
                tick = time.monotonic()
                shard = self.shard(layer + 1)
                start_bytes = shard.bytes
                base = f"layers.{layer}."
                ff = "feed_forward."
                before = self.cache.builds, self.cache.hits, self.cache.bypasses
                step = dict(
                    layer=layer,
                    inputs={k: fingerprint(v) for k, v in xs.items()},
                    sharedSkipped=0,
                    sharedBytes=0,
                    routes={},
                    experts=0,
                    active=0,
                    available=0,
                    sharedMs=dict.fromkeys(xs, 0.0),
                    expertMs=dict.fromkeys(xs, 0.0),
                )
                order = list(xs) if layer % 2 == 0 else list(reversed(xs))

                def get(name, row=None):
                    return shard.get(base + name, row)

                names = [
                    "attention_norm.weight",
                    "attention.q_norm.weight",
                    "attention.k_norm.weight",
                    "post_attention_norm.weight",
                    "post_attention_residual.scale",
                    "ffn_norm.weight",
                    "post_ffn_norm.weight",
                    "post_ffn_residual.scale",
                ]
                if layer:
                    names += [ff + "router_bias", ff + "shared_expert_output_norm.scale"]
                vectors = {name: pool.submit(get, name) for name in names}

                def vec(name):
                    return vectors[name].result()

                def project(inputs, name, transposed=True, selective=False):
                    info = shard.info[base + name]
                    if info["dtype"] != "BF16":
                        raise ValueError("expected BF16 matrix")
                    rows, cols = info["shape"]
                    width = cols if transposed else rows
                    if any(v.shape != (len(ids), width) for v in inputs.values()):
                        raise ValueError("unexpected matrix dimensions")
                    a, b = info["data_offsets"]
                    stride = (32 << 20) // (2 * cols)

                    def read(i):
                        pos = a + 2 * i * cols
                        return shard.read(shard.base + pos, min(2 * stride * cols, b - pos))

                    offsets = range(0, rows, stride)
                    # At most three source tiles pending, no full FP32 matrix.
                    jobs = [pool.submit(read, i) for i in offsets[:3]]
                    out = {k: np.zeros((len(ids), rows if transposed else cols), "f") for k in inputs}
                    for j, i in enumerate(offsets):
                        raw = jobs.pop(0).result()
                        if j + 3 < len(offsets):
                            jobs.append(pool.submit(read, offsets[j + 3]))
                        stop = min(i + stride, rows)
                        if selective:
                            step["sharedBytes"] += len(raw)
                        else:
                            tile = (
                                np.frombuffer(raw, "<u2").reshape(-1, cols).astype("<u4") << 16
                            ).view("<f4")
                        for k in order:
                            if transposed:
                                out[k][:, i:stop] = inputs[k] @ tile.T
                            else:
                                v = inputs[k][:, i:stop]
                                if selective:
                                    t = time.perf_counter()
                                    tile, skipped = shared_tile(raw, v, k == "live")
                                    step["sharedSkipped"] += skipped
                                out[k] += v @ tile
                                if selective:
                                    step["sharedMs"][k] += (time.perf_counter() - t) * 1000
                    return out

                def normalized(rows, name):
                    return {k: norm(v, vec(name)) for k, v in rows.items()}

                def combine(rows, branch, name):
                    y = normalized(branch, "post_" + name + "_norm.weight")
                    return {
                        k: residual(v, y[k], vec("post_" + name + "_residual.scale"))
                        for k, v in rows.items()
                    }

                h = normalized(xs, "attention_norm.weight")
                qkv = project(h, "attention.wqkv.weight")
                att = {
                    k: attend(
                        v,
                        vec("attention.q_norm.weight"),
                        vec("attention.k_norm.weight"),
                        64,
                        8,
                        1e-12,
                        None if layer % 4 == 3 else 512,
                        1e6,
                    )[0]
                    for k, v in qkv.items()
                }
                xs = combine(xs, project(att, "attention.wo.weight"), "attention")
                h = normalized(xs, "ffn_norm.weight")
                if not layer:
                    up = project(h, ff + "up.weight")
                    y = project({k: relu2(v) for k, v in up.items()}, ff + "down.weight")
                else:
                    gate = get(ff + "gate_kernel")
                    gates = {
                        k: route(v, gate, vec(ff + "router_bias"), 8, np.sqrt(8)) for k, v in h.items()
                    }
                    step["routes"] = {k: a.tolist() for k, (a, _) in gates.items()}
                    if any(v != step["routes"]["live"] for v in step["routes"].values()):
                        raise ValueError(f"route mismatch at block {layer}")
                    experts = np.unique(gates["live"][0]).tolist()
                    step["experts"] = len(experts)

                    def fetch(e):
                        return tuple(
                            get(ff + name, e)
                            for name in (
                                "up_proj",
                                "up_proj_scale",
                                "down_proj",
                                "down_proj_scale",
                                "expert_output_norm.scale",
                            )
                        )

                    pending = [pool.submit(fetch, e) for e in experts[:3]]
                    up = project(h, ff + "shared_up_proj", False)
                    y = project(
                        {k: relu2(v) for k, v in up.items()}, ff + "shared_down_proj", False, True
                    )
                    y = normalized(y, ff + "shared_expert_output_norm.scale")
                    for j, e in enumerate(experts):
                        u, s, d, t, scale = pending.pop(0).result()
                        if j + 3 < len(experts):
                            pending.append(pool.submit(fetch, experts[j + 3]))
                        for k in order if j % 2 == 0 else reversed(order):
                            idx, prob = gates[k]
                            pos, slots = np.nonzero(idx == e)
                            v = relu2(direct(h[k][pos], u, s, skip=False, parallel=False))
                            if k == "live":
                                step["active"] += int(np.any(v != 0, axis=0).sum())
                                step["available"] += v.shape[1]
                            begin = time.perf_counter()
                            if k == "ordered":
                                from . import _cpu

                                z = np.frombuffer(_cpu.ordered_down(v, d, t, v.shape[1]), "f").reshape(
                                    len(v), -1
                                )
                            else:
                                z = self.cache.down((layer, e), v, (d, t), immediate=len(v) > 1)
                            step["expertMs"][k] += (time.perf_counter() - begin) * 1000
                            y[k][pos] += norm(z, scale) * prob[pos, slots, None]
                xs = combine(xs, y, "ffn")
                if not all(np.isfinite(v).all() for v in xs.values()):
                    raise ValueError("nonfinite output")
                step["hashes"] = {k: [fingerprint(row) for row in v] for k, v in xs.items()}
                if any(v != step["hashes"]["live"] for v in step["hashes"].values()):
                    raise ValueError(f"output mismatch at block {layer}")
                step.update(
                    builds=self.cache.builds - before[0],
                    hits=self.cache.hits - before[1],
                    bypasses=self.cache.bypasses - before[2],
                    tensorBytes=shard.bytes - start_bytes,
                    elapsed=time.monotonic() - tick,
                )
                steps.append(step)
                if progress:
                    progress(step)
        return xs["live"], dict(
            depth=depth,
            positions=len(ids),
            seconds=time.monotonic() - start,
            peak=self.cache.peak,
            steps=steps,
        )


TOKENIZER_SHA = "c93b11a3d64e1cd925d2264178fce1741f31bf44d20ee1f2259ea2bdd01f8282"


def encode(text, root=None, budget=None):
    from tokenizers import Tokenizer

    if root is not None:
        with (root / "tokenizer.json").open("rb") as f:
            raw = f.read(64 << 20)
    elif budget is not None:
        from urllib.request import urlopen

        budget.reserve(64 << 20)
        url = f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/tokenizer.json"
        with urlopen(url, timeout=90) as f:
            raw = f.read(64 << 20)
    else:
        raise ValueError("choose local tokenizer or explicit fetch budget")
    if sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("expected the pinned Ergo tokenizer")
    return [2] + Tokenizer.from_str(raw.decode()).encode(text, add_special_tokens=False).ids


def bounded_reader(budget):
    from threading import Lock
    from .storage import fetch

    lock = Lock()

    def reserve(size):
        with lock:
            budget.reserve(size)

    def read(url, start, size):
        return fetch(url, start, size, reserve)

    return read


def main(argv=None):
    import argparse
    import json
    import sys
    from pathlib import Path
    from .storage import Weights
    from .stream import Budget

    parser = argparse.ArgumentParser(
        description="Measure Ergo prefill only. Remote ranges can reveal token IDs and expert choices."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="local canonical MXFP4 Ergo snapshot")
    source.add_argument("--fetch", action="store_true", help="allow public Hugging Face range reads")
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--stdin", action="store_true", help="read one UTF-8 prompt, prepend BOS")
    data.add_argument("--ids", nargs="+", type=int, help="exact token IDs including any BOS")
    parser.add_argument("--limit-gib", type=int, help="remote payload allowance including retries")
    parser.add_argument("--depth", type=int, choices=range(1, 33), default=2, metavar="1..32")
    parser.add_argument("--cache-mib", type=int, default=0, help="retained transformed expert weights, zero uses ordered experts")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="also compute the ordered reference and compare every position",
    )
    args = parser.parse_args(argv)
    if (
        args.fetch != (args.limit_gib is not None)
        or args.cache_mib < 0
        or (args.fetch and args.limit_gib <= 0)
    ):
        parser.error("set a positive --limit-gib only with --fetch and use nonnegative --cache-mib")
    try:
        budget = Budget(args.limit_gib << 30, 0) if args.fetch else None
        ids = args.ids
        if args.stdin:
            text = sys.stdin.buffer.read(1 << 20)
            if len(text) == 1 << 20:
                parser.error("expected a prompt below 1 MiB")
            ids = encode(text.decode(), args.root, budget)
        engine = Online(
            weights=Weights(args.root) if args.root else None,
            reader=bounded_reader(budget) if budget else None,
            budget=args.cache_mib << 20,
        )

        def status(step):
            print(
                f"Block {step['layer'] + 1}/{args.depth} · {step['experts']} routed experts",
                file=sys.stderr,
            )

        x, report = engine.forward(ids, args.depth, verify=args.verify, progress=status)
        print(
            json.dumps(
                dict(
                    positions=len(ids),
                    blocks=args.depth,
                    verified=args.verify,
                    retainedPeak=report["peak"],
                    seconds=report["seconds"],
                    sha256=fingerprint(x),
                    reservedBytes=budget.charged if budget else 0,
                )
            )
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
